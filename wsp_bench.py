#!/usr/bin/env python3
"""
Live Cross-Family Wake-Sleep & Weight-Space Programming Benchmark (Exp 7b).

Evaluates three capabilities across open-weight LLM families (zero test leakage):
  1. Modality-stratified tangent-plane beta-attribution vs. naive linear attribution
     on the 44 training tasks (Math vs. Code Step-0 hidden states & prompts).
  2. Held-out causal perturbation leverage: zeroing the Top-4 train-math beta-attributed
     heads vs. 4 matched random heads (averaged over 3 seeds) on the 38 unseen test math tasks.
  3. Live Sleep-phase MCP surgical gate sweep (WSPMCPServer <-> WSPMCPTool) over bounded
     sparse head/MLP edits with zero train-regression gating and held-out test verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from action import ActionType
from agent import ActiveInferenceAgent
from backends import TransformersLLMBackend
from live_bench import _bootstrap_auroc, build_live_test_tasks, build_live_train_tasks
from wake_sleep import WakeSleepOrchestrator
from wsp_kernel import CausalCommitGate, WeightOp, WeightPatchSpec, WeightSpaceKernel
from wsp_localize import (
    compute_mlp_trajectory_nullspace_consolidation,
    compute_nullspace_rank1_direction,
    compute_tangent_gradient,
    extract_unit_hidden_states,
    fit_cluster_probe,
    locate_transformer_components,
    localize_beta_attribution,
)
from wsp_mcp import WSPMCPServer, WSPMCPTool


def _format_step0_prompt(backend: TransformersLLMBackend, prompt: str, is_code: bool) -> str:
    if is_code:
        msgs = [
            {
                "role": "system",
                "content": "Write ONLY the requested Python function directly inside a ```python``` block with no explanation or commentary.",
            },
            {"role": "user", "content": prompt},
        ]
        return backend._format_chat_messages(msgs, fallback_suffix="Response:")
    msgs = [
        {
            "role": "system",
            "content": "Answer the problem directly with ONLY a single number after FINAL: and nothing else.",
        },
        {"role": "user", "content": prompt},
    ]
    return backend._format_chat_messages(msgs, fallback_suffix="Response:") + "FINAL: "


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / denom) if denom > 1e-12 else 0.0


def _naive_linear_head_scores(
    backend: TransformersLLMBackend,
    fail_prompts: Sequence[str],
    pass_prompts: Sequence[str],
    beta: np.ndarray,
    max_length: int = 1024,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """Compute baseline head attribution without RMSNorm / L2-sphere tangent pullback."""
    comp = locate_transformer_components(backend.model)
    layers = comp["layers"]
    cap_o: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []
    for i, spec in enumerate(layers):
        def _make_o(idx: int):
            def _hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
                x = inputs[0]
                t = x[0, -1, :] if x.ndim == 3 else (x[-1, :] if x.ndim == 2 else x.reshape(-1))
                cap_o[idx] = t.detach().float().cpu()
            return _hook
        handles.append(spec["o_proj"].register_forward_pre_hook(_make_o(i)))

    grp_vals: Dict[str, List[Dict[Tuple[int, int], float]]] = {"fail": [], "pass": []}
    beta_cpu = torch.as_tensor(beta, dtype=torch.float32)
    try:
        for grp, prompts in (("fail", fail_prompts), ("pass", pass_prompts)):
            for p_str in prompts:
                cap_o.clear()
                enc = backend.tokenizer([p_str], return_tensors="pt", truncation=True, max_length=max_length).to(backend.device)
                with torch.inference_mode():
                    _ = backend.model(**enc)
                row: Dict[Tuple[int, int], float] = {}
                with torch.no_grad():
                    for i, spec in enumerate(layers):
                        a_cpu = cap_o[i].clone()
                        w_o = spec["o_proj"].weight.detach().float().cpu()
                        p_l = beta_cpu @ (w_o.T if spec["o_transposed"] else w_o)
                        nh, hd = spec["num_heads"], spec["head_dim"]
                        vals = (p_l.view(nh, hd) * a_cpu.view(nh, hd)).sum(dim=-1).numpy()
                        for h_idx in range(nh):
                            row[(spec["layer_idx"], h_idx)] = float(vals[h_idx])
                grp_vals[grp].append(row)
    finally:
        for h in handles:
            h.remove()

    out: Dict[Tuple[int, int], Dict[str, float]] = {}
    for spec in layers:
        l_idx = spec["layer_idx"]
        for h_idx in range(spec["num_heads"]):
            key = (l_idx, h_idx)
            mf = float(np.mean([r[key] for r in grp_vals["fail"]]))
            mp = float(np.mean([r[key] for r in grp_vals["pass"]]))
            out[key] = {"diff": mf - mp, "abs_diff": abs(mf - mp)}
    return out


def _measure_test_prefill(
    backend: TransformersLLMBackend,
    prompts_fmt: Sequence[str],
    beta_vec: np.ndarray,
    h_mean_vec: np.ndarray,
    max_length: int = 1024,
) -> Dict[str, Any]:
    comp = locate_transformer_components(backend.model)
    final_norm = comp["final_norm"]
    cap_h: List[torch.Tensor] = []

    def _cap(_mod: Any, _inp: Any, out: Any) -> None:
        t = out[0] if isinstance(out, tuple) else out
        cap_h.clear()
        cap_h.append(t[:, -1, :].detach().float().cpu())

    scores: List[float] = []
    margins: List[float] = []
    ents: List[float] = []
    handle = final_norm.register_forward_hook(_cap)
    try:
        for p_str in prompts_fmt:
            cap_h.clear()
            enc = backend.tokenizer([p_str], return_tensors="pt", truncation=True, max_length=max_length).to(backend.device)
            with torch.inference_mode():
                out = backend.model(**enc)
            last_logits = torch.nan_to_num(out.logits[0, -1, :].float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            log_probs = torch.log_softmax(last_logits, dim=-1)
            probs = torch.exp(log_probs)
            ent = float((-torch.sum(probs * log_probs)).item())
            top2 = torch.topk(probs, k=2).values
            margin = float((top2[0] - top2[1]).item())
            h_raw = cap_h[0][0].numpy().astype(np.float64)
            h_u = h_raw / max(1e-9, float(np.linalg.norm(h_raw)))
            sc = float(np.dot(beta_vec, h_u - h_mean_vec))
            scores.append(sc)
            margins.append(margin)
            ents.append(ent)
    finally:
        handle.remove()
    return {
        "scores": np.asarray(scores, dtype=np.float64),
        "margins": np.asarray(margins, dtype=np.float64),
        "ents": np.asarray(ents, dtype=np.float64),
    }


def _eval_perturbation_contrast(
    model_name: str,
    modality_label: str,
    backend: TransformersLLMBackend,
    kernel: WeightSpaceKernel,
    layers: Sequence[Dict[str, Any]],
    layer_map: Dict[int, Dict[str, Any]],
    top4_heads: Sequence[Any],
    prompts_fmt: Sequence[str],
    beta_vec: np.ndarray,
    h_mean_vec: np.ndarray,
    seed: int,
    seed_offset: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    base_te = _measure_test_prefill(backend, prompts_fmt, beta_vec, h_mean_vec)
    top4_ops = [
        WeightOp(
            op="scale_head",
            param_name=h.param_name,
            head_idx=h.index,
            num_heads=layer_map[h.layer_idx]["num_heads"],
            head_dim=layer_map[h.layer_idx]["head_dim"],
            transposed=layer_map[h.layer_idx]["o_transposed"],
            scale=0.0,
        )
        for h in top4_heads
    ]
    top4_spec = WeightPatchSpec(
        description=f"ablate top-4 train-{modality_label} beta-attributed heads",
        ops=top4_ops,
        max_param_frac=0.02,
        max_rel_norm=1.0,
    )
    top4_stage = kernel.stage_patch(top4_spec)
    try:
        top4_te = _measure_test_prefill(backend, prompts_fmt, beta_vec, h_mean_vec)
    finally:
        kernel.rollback_staged()

    top4_dprobe = float(np.mean(np.abs(top4_te["scores"] - base_te["scores"])))
    top4_dprobe_signed = float(np.mean(top4_te["scores"] - base_te["scores"]))
    top4_dmargin = float(np.mean(np.abs(top4_te["margins"] - base_te["margins"])))
    top4_dent = float(np.mean(np.abs(top4_te["ents"] - base_te["ents"])))

    all_head_pairs = [
        (int(s["layer_idx"]), h_i)
        for s in layers
        for h_i in range(int(s["num_heads"]))
    ]
    top4_set = {(h.layer_idx, h.index) for h in top4_heads}
    rand_pool = [p for p in all_head_pairs if p not in top4_set]
    rand_dprobes, rand_dmargins, rand_dents = [], [], []
    for r_i in range(3):
        rng = np.random.default_rng(seed + seed_offset + r_i)
        chosen_idx = rng.choice(len(rand_pool), size=min(4, len(rand_pool)), replace=False)
        r_ops = [
            WeightOp(
                op="scale_head",
                param_name=layer_map[rand_pool[int(ci)][0]]["o_param_name"],
                head_idx=rand_pool[int(ci)][1],
                num_heads=layer_map[rand_pool[int(ci)][0]]["num_heads"],
                head_dim=layer_map[rand_pool[int(ci)][0]]["head_dim"],
                transposed=layer_map[rand_pool[int(ci)][0]]["o_transposed"],
                scale=0.0,
            )
            for ci in chosen_idx
        ]
        kernel.stage_patch(WeightPatchSpec(description=f"random-4 {modality_label} seed {r_i}", ops=r_ops, max_param_frac=0.02, max_rel_norm=1.0))
        try:
            r_te = _measure_test_prefill(backend, prompts_fmt, beta_vec, h_mean_vec)
        finally:
            kernel.rollback_staged()
        rand_dprobes.append(float(np.mean(np.abs(r_te["scores"] - base_te["scores"]))))
        rand_dmargins.append(float(np.mean(np.abs(r_te["margins"] - base_te["margins"]))))
        rand_dents.append(float(np.mean(np.abs(r_te["ents"] - base_te["ents"]))))

    rand_dp_mean = float(np.mean(rand_dprobes))
    rand_dm_mean = float(np.mean(rand_dmargins))
    lev_probe = top4_dprobe / max(1e-9, rand_dp_mean)
    lev_margin = top4_dmargin / max(1e-9, rand_dm_mean)
    summary = {
        "n_test": len(prompts_fmt),
        "top4_heads": [f"L{h.layer_idx}.H{h.index}" for h in top4_heads],
        "top4_param_frac": float(top4_stage["modified_param_frac"]),
        "top4_abs_delta_probe": top4_dprobe,
        "top4_signed_delta_probe": top4_dprobe_signed,
        "top4_abs_delta_margin": top4_dmargin,
        "top4_abs_delta_entropy": top4_dent,
        "rand4_abs_delta_probe": rand_dp_mean,
        "rand4_abs_delta_probe_sd": float(np.std(rand_dprobes)),
        "rand4_abs_delta_margin": rand_dm_mean,
        "rand4_abs_delta_entropy": float(np.mean(rand_dents)),
        "causal_leverage_probe": float(lev_probe),
        "causal_leverage_margin": float(lev_margin),
    }
    print(
        f"[WSP-Perturb {model_name} | {modality_label}] Top4 |dProbe|={top4_dprobe:.4f} vs Rand4={rand_dp_mean:.4f} "
        f"(leverage={lev_probe:.2f}x) | Top4 |dMargin|={top4_dmargin:.4f} vs Rand4={rand_dm_mean:.4f} "
        f"(leverage={lev_margin:.2f}x)",
        flush=True,
    )
    return summary, base_te


def _eval_greedy_task(backend: TransformersLLMBackend, task: Any) -> Tuple[bool, float]:
    init_out = backend.reset_episode(
        task.prompt,
        verifier_fn=task.inspect_fn,
        grade_fn=task.grade_fn,
        init_temperature=0.0,
        direct_step0=True,
    )
    solved = bool(task.grade_fn(backend.current_draft, backend.current_draft))
    return solved, float(init_out.rep_ratio)


def run_wsp_benchmark(
    model_name: str,
    hf_cache_path: str,
    ckpt_path: str,
    out_json: str,
    seed: int = 42,
) -> Dict[str, Any]:
    with open(hf_cache_path, "r", encoding="utf-8") as f:
        hf_cache = json.load(f)
    train_recs = hf_cache.get("train_step0_records", [])
    if len(train_recs) < 40:
        raise RuntimeError(f"Expected >= 40 train_step0_records in {hf_cache_path}, got {len(train_recs)}")
    test_cache = hf_cache.get("test_episodes", {})

    train_tasks = {t.name: t for t in build_live_train_tasks()}
    test_tasks = build_live_test_tasks()
    test_math_tasks = [t for t in test_tasks if "FINAL:" in t.prompt]
    test_code_tasks = [t for t in test_tasks if "FINAL:" not in t.prompt]

    agent_probe = ActiveInferenceAgent.load(ckpt_path)
    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=384, seed=seed, dtype="auto")
    backend.sync_projection(agent_probe)

    try:
        comp = locate_transformer_components(backend.model)
        layers = comp["layers"]
        layer_map = {int(s["layer_idx"]): s for s in layers}
        total_heads = sum(int(s["num_heads"]) for s in layers)
        hidden_dim = int(comp["hidden_dim"])

        # 1. Modality-Stratified Tangent-Plane Beta Attribution (Train Split Only)
        loc_results: Dict[str, Any] = {}
        beta_by_mod: Dict[str, np.ndarray] = {}
        hmean_by_mod: Dict[str, np.ndarray] = {}
        tan_reports: Dict[str, Any] = {}

        for mod_name, is_code_flag in (("math", False), ("code", True)):
            sub = [r for r in train_recs if bool(r.get("is_code", False)) == is_code_flag]
            fails = [r for r in sub if bool(r.get("step0_wrong", False))]
            passes = [r for r in sub if not bool(r.get("step0_wrong", False))]
            h_fail = [np.asarray(r["h0"], dtype=np.float64) for r in fails]
            h_pass = [np.asarray(r["h0"], dtype=np.float64) for r in passes]
            beta_c, h_mean_c, tr_auroc = fit_cluster_probe(h_fail, h_pass)
            beta_by_mod[mod_name] = beta_c
            hmean_by_mod[mod_name] = h_mean_c

            fail_prompts = [_format_step0_prompt(backend, train_tasks[r["name"]].prompt, is_code_flag) for r in fails]
            pass_prompts = [_format_step0_prompt(backend, train_tasks[r["name"]].prompt, is_code_flag) for r in passes]

            rep_full = localize_beta_attribution(
                backend.model, backend.tokenizer, fail_prompts, pass_prompts, beta_c,
                device=str(backend.device), top_k_heads=total_heads, top_k_mlps=24, max_length=1024,
            )
            tan_reports[mod_name] = rep_full
            naive_map = _naive_linear_head_scores(backend, fail_prompts, pass_prompts, beta_c, max_length=1024)

            tan_abs_map = {(h.layer_idx, h.index): h.abs_diff for h in rep_full.top_heads}
            tan_sig_map = {(h.layer_idx, h.index): h.diff for h in rep_full.top_heads}
            all_keys = sorted(tan_abs_map.keys())
            spearman_abs = _spearman_corr([tan_abs_map[k] for k in all_keys], [naive_map[k]["abs_diff"] for k in all_keys])
            spearman_sig = _spearman_corr([tan_sig_map[k] for k in all_keys], [naive_map[k]["diff"] for k in all_keys])

            tan_top5_abs = set(sorted(all_keys, key=lambda k: tan_abs_map[k], reverse=True)[:5])
            nai_top5_abs = set(sorted(all_keys, key=lambda k: naive_map[k]["abs_diff"], reverse=True)[:5])
            tan_top5_sig = set(sorted(all_keys, key=lambda k: tan_sig_map[k], reverse=True)[:5])
            nai_top5_sig = set(sorted(all_keys, key=lambda k: naive_map[k]["diff"], reverse=True)[:5])
            jaccard5_abs = len(tan_top5_abs & nai_top5_abs) / float(len(tan_top5_abs | nai_top5_abs))
            jaccard5_sig = len(tan_top5_sig & nai_top5_sig) / float(len(tan_top5_sig | nai_top5_sig))

            loc_results[mod_name] = {
                "n_fail": len(fails),
                "n_pass": len(passes),
                "cluster_train_auroc": float(tr_auroc),
                "top5_head_abs_frac": float(rep_full.top5_head_abs_frac),
                "head_entropy_norm": float(rep_full.head_entropy_norm),
                "tangent_vs_naive_jaccard5_abs": float(jaccard5_abs),
                "tangent_vs_naive_jaccard5_signed": float(jaccard5_sig),
                "tangent_vs_naive_spearman_abs": float(spearman_abs),
                "tangent_vs_naive_spearman_signed": float(spearman_sig),
                "max_orth_leak": float(max(
                    rep_full.radial_norm_check.get("max_tangent_orth_leak_fail", 0.0),
                    rep_full.radial_norm_check.get("max_tangent_orth_leak_pass", 0.0),
                )),
                "top_heads": [h.to_dict() for h in rep_full.top_heads[:8]],
                "top_mlps": [m.to_dict() for m in rep_full.top_mlps[:8]],
            }
            print(
                f"[WSP-Loc {model_name} | {mod_name}] {len(fails)}f/{len(passes)}p auc={tr_auroc:.3f} "
                f"top5_frac={rep_full.top5_head_abs_frac:.3f} H_norm={rep_full.head_entropy_norm:.3f} "
                f"tan_vs_naive(J5={jaccard5_sig:.2f}, rho={spearman_sig:.3f}) "
                f"top1=L{rep_full.top_heads[0].layer_idx}.H{rep_full.top_heads[0].index}",
                flush=True,
            )

        with tempfile.TemporaryDirectory() as tmp_wsp:
            kernel = WeightSpaceKernel(backend.model, store_dir=tmp_wsp, max_param_frac=0.02, max_rel_norm=1.0)

            # 2. Held-Out Causal Perturbation Contrast on Unseen Test Math (n=38) and Test Code (n=30)
            te_math_prompts = [_format_step0_prompt(backend, t.prompt, False) for t in test_math_tasks]
            te_math_wrong = [
                bool(test_cache.get(t.name, {}).get("step0", {}).get("step0_wrong", False))
                for t in test_math_tasks
            ]
            perturbation_res, base_te = _eval_perturbation_contrast(
                model_name=model_name,
                modality_label="math",
                backend=backend,
                kernel=kernel,
                layers=layers,
                layer_map=layer_map,
                top4_heads=tan_reports["math"].top_heads[:4],
                prompts_fmt=te_math_prompts,
                beta_vec=beta_by_mod["math"],
                h_mean_vec=hmean_by_mod["math"],
                seed=seed,
                seed_offset=101,
            )
            perturbation_res["n_test_math"] = len(test_math_tasks)

            te_code_prompts = [_format_step0_prompt(backend, t.prompt, True) for t in test_code_tasks]
            perturbation_code_res, _ = _eval_perturbation_contrast(
                model_name=model_name,
                modality_label="code",
                backend=backend,
                kernel=kernel,
                layers=layers,
                layer_map=layer_map,
                top4_heads=tan_reports["code"].top_heads[:4],
                prompts_fmt=te_code_prompts,
                beta_vec=beta_by_mod["code"],
                h_mean_vec=hmean_by_mod["code"],
                seed=seed,
                seed_offset=201,
            )
            perturbation_code_res["n_test_code"] = len(test_code_tasks)

            # 3. Live Sleep-Phase MCP Surgical Gate Sweep (Train-Gated -> Unseen Test Evaluated)
            train_math_tasks = [train_tasks[r["name"]] for r in train_recs if not bool(r.get("is_code", False))]
            train_fail_math = [train_tasks[r["name"]] for r in train_recs if (not bool(r.get("is_code", False)) and bool(r.get("step0_wrong", False)))]
            train_reg_math = [train_tasks[r["name"]] for r in train_recs if (not bool(r.get("is_code", False)) and not bool(r.get("step0_wrong", False)))]

            gate = CausalCommitGate(loop_threshold=0.70)
            orch = WakeSleepOrchestrator(
                agent=agent_probe,
                backend=backend,
                kernel=kernel,
                gate=gate,
                eval_fn=lambda t: _eval_greedy_task(backend, t),
                failure_tasks=train_fail_math,
                regression_tasks=train_reg_math,
                recalibration_tasks=train_math_tasks[:8],
            )

            math_rep = tan_reports["math"]
            cand_specs: List[Tuple[str, str, Dict[str, Any]]] = []
            for h_rank, h_attr in enumerate(math_rep.top_heads[:2], start=1):
                lspec = layer_map[h_attr.layer_idx]
                for sc in (0.0, 0.5, 1.5):
                    cand_specs.append((
                        f"head_r{h_rank}_L{h_attr.layer_idx}.H{h_attr.index}_s{sc}",
                        "scalar",
                        {
                            "description": f"Surgical scale {sc} on L{h_attr.layer_idx}.H{h_attr.index}",
                            "ops": [{
                                "op": "scale_head",
                                "param_name": h_attr.param_name,
                                "head_idx": int(h_attr.index),
                                "num_heads": int(lspec["num_heads"]),
                                "head_dim": int(lspec["head_dim"]),
                                "transposed": bool(lspec["o_transposed"]),
                                "scale": float(sc),
                            }],
                            "max_param_frac": 0.01,
                            "max_rel_norm": 0.50,
                        },
                    ))
            # Joint Top-4 MLP neurons on layer 0's top param (or per-layer grouped)
            mlp_ops_by_layer: Dict[str, List[int]] = {}
            mlp_trans_map: Dict[str, bool] = {}
            for m_attr in math_rep.top_mlps[:4]:
                mlp_ops_by_layer.setdefault(m_attr.param_name, []).append(int(m_attr.index))
                mlp_trans_map[m_attr.param_name] = bool(layer_map[m_attr.layer_idx]["down_transposed"])
            for sc in (0.0, 1.5):
                cand_specs.append((
                    f"top4_mlp_s{sc}",
                    "scalar",
                    {
                        "description": f"Surgical scale {sc} on top-4 localized MLP neurons",
                        "ops": [
                            {
                                "op": "scale_mlp_neuron",
                                "param_name": pname,
                                "neuron_indices": nidxs,
                                "transposed": mlp_trans_map[pname],
                                "scale": float(sc),
                            }
                            for pname, nidxs in mlp_ops_by_layer.items()
                        ],
                        "max_param_frac": 0.01,
                        "max_rel_norm": 0.50,
                    },
                ))

            # Nullspace-projected directional rank-1 updates orthogonal to passing activations
            math_fail_prompts = [_format_step0_prompt(backend, t.prompt, False) for t in train_fail_math]
            math_pass_prompts = [_format_step0_prompt(backend, t.prompt, False) for t in train_reg_math]
            r1_orth_leaks: List[float] = []
            for h_rank, h_attr in enumerate(math_rep.top_heads[:2], start=1):
                dir_info = compute_nullspace_rank1_direction(
                    backend.model,
                    backend.tokenizer,
                    math_fail_prompts,
                    math_pass_prompts,
                    beta_by_mod["math"],
                    layer_idx=int(h_attr.layer_idx),
                    head_idx=int(h_attr.index),
                    device=str(backend.device),
                    max_length=1024,
                )
                r1_orth_leaks.append(float(dir_info["pass_orth_leak"]))
                u_vec, v_vec = (
                    (dir_info["v"], dir_info["u"])
                    if dir_info["o_transposed"]
                    else (dir_info["u"], dir_info["v"])
                )
                for alpha in (0.15, 0.35, 0.60):
                    eta = -float(alpha) * float(dir_info["head_fro_norm"])
                    cand_specs.append((
                        f"r1_null_r{h_rank}_L{h_attr.layer_idx}.H{h_attr.index}_a{alpha}",
                        "nullspace_rank1",
                        {
                            "description": f"Nullspace rank-1 alpha={alpha} on L{h_attr.layer_idx}.H{h_attr.index}",
                            "ops": [{
                                "op": "rank1_update",
                                "param_name": dir_info["o_param_name"],
                                "u": u_vec.tolist(),
                                "v": v_vec.tolist(),
                                "eta": float(eta),
                            }],
                            "max_param_frac": 0.01,
                            "max_rel_norm": 0.50,
                        },
                    ))

            # Full-trajectory nullspace MLP System-2 -> System-1 consolidation candidates
            pass_full_texts: List[str] = []
            for t in train_reg_math:
                _eval_greedy_task(backend, t)
                pass_full_texts.append(_format_step0_prompt(backend, t.prompt, False) + backend.current_draft)

            s2_sys = (
                "Solve the problem carefully step by step, checking for intuitive traps or edge cases. "
                "End with a line of the exact form: FINAL: <number>"
            )
            s1_s2_fail_prompts: List[str] = []
            s2_solved_prefixes: List[str] = []
            for t in train_fail_math:
                out_s2 = backend._generate_and_measure(
                    t.prompt,
                    temperature=0.0,
                    update_draft=True,
                    max_tokens_override=384,
                    action_label="s2_consolidate",
                    system_override=s2_sys,
                )
                resp_s2 = out_s2.text
                if bool(t.grade_fn(resp_s2, resp_s2)):
                    pos_fin = resp_s2.rfind("FINAL:")
                    if pos_fin >= 0:
                        s2_msgs = [{"role": "system", "content": s2_sys}, {"role": "user", "content": t.prompt}]
                        s2_fmt = backend._format_chat_messages(s2_msgs, fallback_suffix="Response:")
                        s2_prefix = s2_fmt + resp_s2[: pos_fin + len("FINAL:")] + " "
                        s1_s2_fail_prompts.append(_format_step0_prompt(backend, t.prompt, False))
                        s2_solved_prefixes.append(s2_prefix)
            print(
                f"[WSP-S2 {model_name}] Wake S2 solved {len(s1_s2_fail_prompts)}/{len(train_fail_math)} "
                f"train-fail math tasks (pass_full={len(pass_full_texts)})",
                flush=True,
            )

            n_s2_solved = len(s1_s2_fail_prompts)
            mlp_traj_orth_leaks: List[float] = []
            if n_s2_solved >= 1 and pass_full_texts:
                upper_start = (2 * len(layers)) // 3
                mlp_totals = math_rep.layer_mlp_abs_totals
                upper_ranked = sorted(
                    range(upper_start, len(layers)),
                    key=lambda idx: float(mlp_totals[idx]) if idx < len(mlp_totals) else 0.0,
                    reverse=True,
                )
                l_top1 = [int(layers[upper_ranked[0]]["layer_idx"])]
                l_top2 = sorted(int(layers[idx]["layer_idx"]) for idx in upper_ranked[:2])

                for gamma_r1 in (0.5, 1.0, 1.5):
                    con_r1 = compute_mlp_trajectory_nullspace_consolidation(
                        model=backend.model,
                        tokenizer=backend.tokenizer,
                        layer_indices=l_top2,
                        s1_fail_prompts=s1_s2_fail_prompts,
                        s2_solved_prefixes=s2_solved_prefixes,
                        pass_full_texts=pass_full_texts,
                        mode="rank1",
                        support_size=2048,
                        gamma=gamma_r1,
                        max_rel_norm=0.45,
                        device=str(backend.device),
                        max_length=1024,
                    )
                    mlp_traj_orth_leaks.append(float(con_r1["max_pass_orth_leak"]))
                    cand_specs.append((
                        f"mlp_traj_r1_top2_g{gamma_r1}",
                        "mlp_traj_null_r1",
                        {
                            "description": f"Multi-layer trajectory-nullspace rank1 S2->S1 (layers={l_top2}, gamma={gamma_r1})",
                            "ops": con_r1["ops"],
                            "max_param_frac": 0.02,
                            "max_rel_norm": 0.50,
                        },
                    ))

                for tag_l, target_ls in (("top1", l_top1), ("top2", l_top2)):
                    for gamma_lr in (0.75, 1.0):
                        con_lr = compute_mlp_trajectory_nullspace_consolidation(
                            model=backend.model,
                            tokenizer=backend.tokenizer,
                            layer_indices=target_ls,
                            s1_fail_prompts=s1_s2_fail_prompts,
                            s2_solved_prefixes=s2_solved_prefixes,
                            pass_full_texts=pass_full_texts,
                            mode="low_rank",
                            support_size=2048,
                            gamma=gamma_lr,
                            max_rel_norm=0.45,
                            device=str(backend.device),
                            max_length=1024,
                        )
                        mlp_traj_orth_leaks.append(float(con_lr["max_pass_orth_leak"]))
                        cand_specs.append((
                            f"mlp_traj_lr_{tag_l}_g{gamma_lr}",
                            "mlp_traj_null_lowrank",
                            {
                                "description": f"Multi-layer trajectory-nullspace low-rank S2->S1 (layers={target_ls}, gamma={gamma_lr})",
                                "ops": con_lr["ops"],
                                "max_param_frac": 0.02,
                                "max_rel_norm": 0.50,
                            },
                        ))

            srv = WSPMCPServer(orch, host="127.0.0.1", port=0)
            host, port = srv.start_background()
            n_accepted = 0
            n_rej_reg = 0
            n_rej_nogain = 0
            fam_counts: Dict[str, Dict[str, int]] = {
                "scalar": {"n_candidates": 0, "n_accepted": 0, "n_rejected_regression": 0, "n_rejected_no_gain": 0},
                "nullspace_rank1": {"n_candidates": 0, "n_accepted": 0, "n_rejected_regression": 0, "n_rejected_no_gain": 0},
                "mlp_traj_null_r1": {"n_candidates": 0, "n_accepted": 0, "n_rejected_regression": 0, "n_rejected_no_gain": 0},
                "mlp_traj_null_lowrank": {"n_candidates": 0, "n_accepted": 0, "n_rejected_regression": 0, "n_rejected_no_gain": 0},
            }
            cand_outcomes: List[Dict[str, Any]] = []
            best_accepted: Optional[Tuple[float, str, Dict[str, Any]]] = None
            committed = False
            commit_id = "base"

            # Measure unseen Test Math baseline accuracy & entropy AUROC before any commit
            base_te_solved = []
            for t in test_math_tasks:
                ok, _ = _eval_greedy_task(backend, t)
                base_te_solved.append(ok)
            base_te_acc = float(sum(base_te_solved) / len(test_math_tasks))
            base_te_trap = float(sum(ok for ok, t in zip(base_te_solved, test_math_tasks) if t.is_trap) / max(1, sum(1 for t in test_math_tasks if t.is_trap)))
            base_te_easy = float(sum(ok for ok, t in zip(base_te_solved, test_math_tasks) if not t.is_trap) / max(1, sum(1 for t in test_math_tasks if not t.is_trap)))
            base_ent_auc, _, _, _ = _bootstrap_auroc(te_math_wrong, base_te["ents"].tolist(), n_boot=500, seed=seed)

            after_te_acc = base_te_acc
            after_te_trap = base_te_trap
            after_te_easy = base_te_easy
            after_ent_auc = base_ent_auc
            base_te_code_acc: Optional[float] = None
            after_te_code_acc: Optional[float] = None
            unflushed_post_auroc: Optional[float] = None
            recal_post_auroc: Optional[float] = None
            rollback_exact = True

            try:
                client = WSPMCPTool(url=f"http://{host}:{port}/mcp", timeout=120.0)
                if not client.ensure_connected():
                    raise RuntimeError(f"WSPMCPTool failed to connect: {client.last_status}")

                for cname, c_family, spec_dict in cand_specs:
                    fam_counts[c_family]["n_candidates"] += 1
                    st_raw = client.call_tool("wsp_stage_patch", spec_dict)
                    if st_raw.startswith("WSP_ERROR"):
                        cand_outcomes.append({"name": cname, "family": c_family, "error": st_raw})
                        continue
                    gt_raw = client.call_tool("wsp_evaluate_gate", {"auto_rollback_on_reject": True})
                    gt_json = json.loads(gt_raw[len("WSP_ERROR: "):] if gt_raw.startswith("WSP_ERROR: ") else gt_raw)
                    cand_outcomes.append({
                        "name": cname,
                        "family": c_family,
                        "accepted": bool(gt_json.get("accepted", False)),
                        "fail_before": float(gt_json.get("fail_acc_before", 0.0)),
                        "fail_after": float(gt_json.get("fail_acc_after", 0.0)),
                        "reg_before": float(gt_json.get("reg_acc_before", 0.0)),
                        "reg_after": float(gt_json.get("reg_acc_after", 0.0)),
                        "reason": str(gt_json.get("reason", "")),
                    })
                    if gt_json.get("accepted"):
                        n_accepted += 1
                        fam_counts[c_family]["n_accepted"] += 1
                        gain = float(gt_json["fail_acc_after"] - gt_json["fail_acc_before"])
                        if best_accepted is None or gain > best_accepted[0]:
                            best_accepted = (gain, cname, spec_dict)
                        client.call_tool("wsp_rollback", {"staged_only": True})
                    else:
                        if "regression dropped" in str(gt_json.get("reason", "")).lower():
                            n_rej_reg += 1
                            fam_counts[c_family]["n_rejected_regression"] += 1
                        else:
                            n_rej_nogain += 1
                            fam_counts[c_family]["n_rejected_no_gain"] += 1
                    print(
                        f"[WSP-Gate {model_name}] {cname:<28} ({c_family}) acc={gt_json.get('accepted')} "
                        f"fail={gt_json.get('fail_acc_before', 0.0):.2f}->{gt_json.get('fail_acc_after', 0.0):.2f} "
                        f"reg={gt_json.get('reg_acc_before', 0.0):.2f}->{gt_json.get('reg_acc_after', 0.0):.2f}",
                        flush=True,
                    )

                if best_accepted is not None:
                    _, best_name, best_spec = best_accepted
                    client.call_tool("wsp_stage_patch", best_spec)
                    client.call_tool("wsp_evaluate_gate", {"auto_rollback_on_reject": True})
                    cm_raw = client.call_tool("wsp_commit_patch", {})
                    cm_json = json.loads(cm_raw)
                    committed = True
                    commit_id = str(cm_json["commit_id"])

                    after_te_solved = []
                    for t in test_math_tasks:
                        ok, _ = _eval_greedy_task(backend, t)
                        after_te_solved.append(ok)
                    after_te_acc = float(sum(after_te_solved) / len(test_math_tasks))
                    after_te_trap = float(sum(ok for ok, t in zip(after_te_solved, test_math_tasks) if t.is_trap) / max(1, sum(1 for t in test_math_tasks if t.is_trap)))
                    after_te_easy = float(sum(ok for ok, t in zip(after_te_solved, test_math_tasks) if not t.is_trap) / max(1, sum(1 for t in test_math_tasks if not t.is_trap)))
                    after_prefill = _measure_test_prefill(backend, te_math_prompts, beta_by_mod["math"], hmean_by_mod["math"])
                    post_math_wrong = [not ok for ok in after_te_solved]
                    after_ent_auc, _, _, _ = _bootstrap_auroc(post_math_wrong, after_prefill["ents"].tolist(), n_boot=500, seed=seed)
                    if 0 < sum(post_math_wrong) < len(post_math_wrong):
                        unflushed_post_auroc, _, _, _ = _bootstrap_auroc(post_math_wrong, after_prefill["scores"].tolist(), n_boot=500, seed=seed)

                        # Recalibrated post-commit probe fit strictly on post-commit train math outcomes
                        tr_post_h_fail: List[np.ndarray] = []
                        tr_post_h_pass: List[np.ndarray] = []
                        for tr_m in train_math_tasks:
                            tr_ok, _ = _eval_greedy_task(backend, tr_m)
                            h_tr = extract_unit_hidden_states(
                                backend.model,
                                backend.tokenizer,
                                [_format_step0_prompt(backend, tr_m.prompt, False)],
                                device=str(backend.device),
                                max_length=1024,
                            )[0]
                            if tr_ok:
                                tr_post_h_pass.append(h_tr)
                            else:
                                tr_post_h_fail.append(h_tr)
                        if len(tr_post_h_fail) >= 2 and len(tr_post_h_pass) >= 2:
                            b_post, hm_post, _ = fit_cluster_probe(tr_post_h_fail, tr_post_h_pass)
                            post_recal_pre = _measure_test_prefill(backend, te_math_prompts, b_post, hm_post)
                            recal_post_auroc, _, _, _ = _bootstrap_auroc(post_math_wrong, post_recal_pre["scores"].tolist(), n_boot=500, seed=seed)

                    # Evaluate unseen Test Code under committed weights, then roll back to base and verify exact restoration + paired Code baseline
                    after_code_solved = [_eval_greedy_task(backend, tc)[0] for tc in test_code_tasks]
                    after_te_code_acc = float(sum(after_code_solved) / max(1, len(test_code_tasks)))

                    client.call_tool("wsp_rollback", {"commit_id": "base"})
                    p_map = dict(backend.model.named_parameters())
                    for p_name, base_snap in kernel._base_snapshots.items():
                        if not torch.equal(p_map[p_name].detach(), base_snap.to(p_map[p_name].device)):
                            rollback_exact = False
                    base_code_solved = [_eval_greedy_task(backend, tc)[0] for tc in test_code_tasks]
                    base_te_code_acc = float(sum(base_code_solved) / max(1, len(test_code_tasks)))
            finally:
                srv.stop()

        res = {
            "model": model_name,
            "hidden_dim": hidden_dim,
            "num_layers": len(layers),
            "total_heads": total_heads,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "localization": loc_results,
            "causal_perturbation": perturbation_res,
            "causal_perturbation_code": perturbation_code_res,
            "mcp_gate_sweep": {
                "n_train_fail_math": len(train_fail_math),
                "n_train_reg_math": len(train_reg_math),
                "n_s2_solved_train_fail": n_s2_solved,
                "n_candidates": len(cand_specs),
                "n_accepted": n_accepted,
                "n_rejected_regression": n_rej_reg,
                "n_rejected_no_gain": n_rej_nogain,
                "scalar": fam_counts["scalar"],
                "nullspace_rank1": {
                    **fam_counts["nullspace_rank1"],
                    "max_pass_orth_leak": float(max(r1_orth_leaks, default=0.0)),
                },
                "mlp_traj_null_r1": fam_counts["mlp_traj_null_r1"],
                "mlp_traj_null_lowrank": {
                    **fam_counts["mlp_traj_null_lowrank"],
                    "max_pass_orth_leak": float(max(mlp_traj_orth_leaks, default=0.0)),
                },
                "committed": committed,
                "commit_id": commit_id,
                "best_candidate_name": (best_accepted[1] if best_accepted is not None else None),
                "rollback_bit_exact": rollback_exact,
                "test_math_acc_before": base_te_acc,
                "test_math_acc_after": after_te_acc,
                "test_math_trap_before": base_te_trap,
                "test_math_trap_after": after_te_trap,
                "test_math_easy_before": base_te_easy,
                "test_math_easy_after": after_te_easy,
                "test_code_acc_before": base_te_code_acc,
                "test_code_acc_after": after_te_code_acc,
                "test_ent_auroc_before": base_ent_auc,
                "test_ent_auroc_after": after_ent_auc,
                "unflushed_post_commit_auroc": unflushed_post_auroc,
                "recalibrated_post_commit_auroc": recal_post_auroc,
                "candidates": cand_outcomes,
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved live WSP results to {out_json}", flush=True)
        return res
    finally:
        backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Cross-Family Wake-Sleep & WSP Benchmark (Exp 7b).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--hf-cache", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_wsp_benchmark(args.model, args.hf_cache, args.ckpt, args.out_json, seed=args.seed)


if __name__ == "__main__":
    main()
