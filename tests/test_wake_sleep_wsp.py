import json
import math
import os
import tempfile
import threading
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from action import ActionType, ALL_ACTIONS, encode_action_vec
from agent import ActiveInferenceAgent, FailureDossierEntry, PendingEpisode, StepTrace
from causal import CounterfactualEstimator, PearlCausalEngine
from rls import ActionRLS, DualHiddenErrorRLS, RLS
from wake_sleep import WakeSleepOrchestrator
from wsp_kernel import CausalCommitGate, WeightOp, WeightPatchSpec, WeightSpaceKernel
from wsp_localize import (
    compute_mlp_trajectory_nullspace_consolidation,
    compute_nullspace_rank1_direction,
    compute_tangent_gradient,
    fit_cluster_probe,
    locate_transformer_components,
    localize_beta_attribution,
)
from wsp_mcp import DEFAULT_WSP_TOOLS, WSPMCPServer, WSPMCPTool


class TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class TinyAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int, layer_idx: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.layer_idx = layer_idx
        self.o_proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.o_proj.weight.zero_()
            if layer_idx == 0:
                # Head 0 projects onto radial direction e_0 (distractor under L2 normalization)
                self.o_proj.weight[0, 0] = 1.0
            elif layer_idx == 1:
                # Head 2 projects onto error direction e_1
                c0 = 2 * self.head_dim
                self.o_proj.weight[1, c0] = 1.0

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        a = torch.zeros_like(x)
        last_tok = tokens[:, -1]
        is_fail = (last_tok == 1).float().unsqueeze(-1)
        is_pass = (last_tok == 2).float().unsqueeze(-1)
        is_reg = (last_tok == 3).float().unsqueeze(-1)
        if self.layer_idx == 0:
            # Pure radial norm spike on fail prompts (along base direction e_0)
            a[:, -1, 0:self.head_dim] = (4.0 * is_fail + 0.2 * is_pass).expand(-1, self.head_dim)
        elif self.layer_idx == 1:
            # True directional defect on Head 2 (along orthogonal direction e_1)
            c0 = 2 * self.head_dim
            a[:, -1, c0:c0 + self.head_dim] = (3.0 * is_fail + 0.0 * (is_pass + is_reg)).expand(-1, self.head_dim)
        return self.o_proj(a)


class TinyMLP(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.down_proj = nn.Linear(mlp_dim, dim, bias=False)
        with torch.no_grad():
            self.down_proj.weight.zero_()
            if layer_idx == 1:
                # Neuron 7 drives error direction e_2
                self.down_proj.weight[2, 7] = 1.0
                # Neuron 0 protects held-out regression task (token 3 -> direction e_3)
                self.down_proj.weight[3, 0] = 1.0

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        m = torch.zeros(b, s, self.down_proj.in_features, device=x.device, dtype=x.dtype)
        last_tok = tokens[:, -1]
        is_fail = (last_tok == 1).float()
        is_reg = (last_tok == 3).float()
        if self.layer_idx == 1:
            m[:, -1, 7] = 3.5 * is_fail
            m[:, -1, 0] = 4.0 * is_reg
        return self.down_proj(m)


class TinyBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = TinyAttn(dim, num_heads, layer_idx)
        self.mlp = TinyMLP(dim, mlp_dim, layer_idx)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(x, tokens)
        x = x + self.mlp(x, tokens)
        return x


class TinyModelConfig:
    hidden_size = 32
    num_attention_heads = 4
    head_dim = 8


class TinyInnerModel(nn.Module):
    def __init__(self, dim: int = 32, num_heads: int = 4, mlp_dim: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock(dim, num_heads, mlp_dim, i) for i in range(2)])
        self.norm = TinyRMSNorm(dim)


class TinyCausalLM(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.config = TinyModelConfig()
        self.model = TinyInnerModel(dim=dim)
        self.lm_head = nn.Linear(dim, 8, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            # Class logits: token 1=fail -> err if e_1+e_2 dominate e_0; reg uses e_3
            self.lm_head.weight[4, 0] = 1.0  # solved logit from base component e_0
            self.lm_head.weight[5, 1] = 2.0  # error logit from L1.H2
            self.lm_head.weight[5, 2] = 2.0  # error logit from L1.N7
            self.lm_head.weight[6, 3] = 2.5  # regression correctness logit from L1.N0

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        b, s = input_ids.shape
        x = torch.zeros(b, s, self.config.hidden_size, device=input_ids.device, dtype=torch.float32)
        # Every prompt has strong base component e_0 (so e_0 is the radial norm direction!)
        x[:, -1, 0] = 2.0
        for layer in self.model.layers:
            x = layer(x, input_ids)
        h = self.model.norm(x)
        logits = self.lm_head(h)

        class Out:
            def __init__(self, lg: torch.Tensor) -> None:
                self.logits = lg

        return Out(logits)


class DummyTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 0
        self.pad_token_id = 0

    def __call__(self, texts: List[str], return_tensors: str = "pt", truncation: bool = True, max_length: int = 512) -> Dict[str, torch.Tensor]:
        ids = []
        for t in texts:
            low = t.lower()
            if "fail" in low:
                ids.append([0, 1])
            elif "reg" in low:
                ids.append([0, 3])
            else:
                ids.append([0, 2])
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


@dataclass
class MiniTask:
    name: str
    prompt: str
    kind: str  # "fail" | "pass" | "reg"

    def inspect_fn(self, draft: str) -> Tuple[float, str]:
        return (1.0, "ok") if draft == "SOLVED" else (-1.0, "err")

    def grade_fn(self, cand: str, raw: str) -> bool:
        return cand == "SOLVED"


class TinyBackend:
    def __init__(self, model: TinyCausalLM, tok: DummyTokenizer, seed: int = 42) -> None:
        self.model = model
        self.tokenizer = tok
        self.device = torch.device("cpu")
        self.weight_commit_id = "base"
        self._h_mean: Optional[np.ndarray] = None
        self._h_count: int = 0
        self._h_prev: Optional[np.ndarray] = None
        self._h_prompt: Optional[np.ndarray] = None
        self.proj = np.random.default_rng(seed).normal(0.0, 1.0 / math.sqrt(32), size=(8, 32)).astype(np.float64)
        self.current_draft = ""

    def reset_hidden_centering(self, new_commit_id: Optional[str] = None) -> None:
        self._h_mean = None
        self._h_count = 0
        self._h_prev = None
        self._h_prompt = None
        if new_commit_id is not None:
            self.weight_commit_id = new_commit_id

    def sync_to_agent(self, agent: ActiveInferenceAgent) -> None:
        agent.proj_matrix = self.proj.copy()
        agent.proj_hidden_size = 32
        agent.h_mean = None if self._h_mean is None else self._h_mean.copy()
        agent.h_count = int(self._h_count)
        agent.weight_commit_id = self.weight_commit_id

    def reset_episode(
        self,
        prompt: str,
        verifier_fn: Any = None,
        grade_fn: Any = None,
        init_temperature: float = 0.0,
        direct_step0: bool = True,
    ) -> Any:
        enc = self.tokenizer([prompt])
        cap: List[torch.Tensor] = []

        def _hook(_m: Any, _i: Any, out: torch.Tensor) -> None:
            cap.append(out[:, -1, :].detach().float())

        h = self.model.model.norm.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                out = self.model(**enc)
        finally:
            h.remove()
        h_vec = cap[0][0].numpy().astype(np.float64)
        h_unit = h_vec / max(1e-9, float(np.linalg.norm(h_vec)))
        if self._h_mean is None:
            self._h_mean = h_unit.copy()
            self._h_count = 1
        else:
            self._h_count += 1
            self._h_mean += (h_unit - self._h_mean) / float(self._h_count)
        logits = out.logits[0, -1]
        is_err = float(logits[5].item()) > float(logits[4].item())
        if enc["input_ids"][0, -1].item() == 3:
            solved = float(logits[6].item()) > 0.5 and float(logits[4].item()) > 0.1
        else:
            solved = not is_err
        self.current_draft = "SOLVED" if solved else "FAILED_DRAFT"
        from backends import StepOutcome
        return StepOutcome(
            observation=np.zeros(23, dtype=np.float64),
            llm_entropy=0.1,
            llm_surprisal=0.1,
            logit_margin=0.9,
            verifier_signal=0.0,
            draft_status=0.0,
            rep_ratio=0.0,
            is_external_obs=False,
            has_candidate=True,
            text=self.current_draft,
            meta={"hidden_state": h_unit},
        )


def _eval_tiny_task(model: TinyCausalLM, tok: DummyTokenizer, task: MiniTask) -> Tuple[bool, float]:
    enc = tok([task.prompt])
    with torch.no_grad():
        logits = model(**enc).logits[0, -1]
    if task.kind == "reg":
        solved = float(logits[6].item()) > 0.5 and float(logits[4].item()) > 0.1
        return solved, 0.0
    solved = float(logits[5].item()) <= float(logits[4].item())
    rep = 0.85 if not solved else 0.05
    return solved, rep


class TestWakeSleepWSP(unittest.TestCase):
    def test_1_shock_isolation_and_weighted_dual_rls(self) -> None:
        # Check exact Potter covariance inflation under apply_weight_shift
        rls = RLS(dimension=4, initial_variance=2.0, forgetting_factor=0.995)
        rng = np.random.default_rng(11)
        for _ in range(25):
            rls.observe(rng.normal(size=4), float(rng.normal()))
        cov_pre = rls.root @ rls.root.T
        prec_pre = np.linalg.inv(cov_pre)
        noise_s_pre = rls.noise_shape
        rls.apply_weight_shift(discount=0.20)
        cov_post = rls.root @ rls.root.T
        prec_post = np.linalg.inv(cov_post)
        prec_expected = 0.20 * prec_pre + 0.80 * (1.0 / 2.0) * np.eye(5)
        self.assertLess(float(np.max(np.abs(prec_post - prec_expected))), 1e-11)
        self.assertAlmostEqual(rls.noise_shape, 0.20 * noise_s_pre, places=12)

        arls = ActionRLS(num_actions=len(ALL_ACTIONS), dimension=4, initial_variance=1.5)
        arls.observe(0, rng.normal(size=4), 1.0)
        self.assertEqual(arls.count(0), 1)
        arls.apply_weight_shift(0.20)
        self.assertEqual(arls.count(0), 0)

        # DualHiddenErrorRLS flush=False exact weighted primal-dual match
        d = 24
        probe = DualHiddenErrorRLS(prior_variance=2.0, forgetting_factor=0.98, max_window=64, min_samples=4, min_per_class=2, class_balance=True)
        for i in range(16):
            y = 1.0 if i < 6 else -1.0
            h = rng.normal(size=d)
            h[0] += 0.8 * y
            h /= np.linalg.norm(h)
            probe.observe(h, y, update_mean=True, commit_id="base")
        probe.on_weight_commit("wsp-0001", flush=False, gamma_shock=0.20)
        self.assertEqual(probe.active_commit_id, "wsp-0001")
        for i in range(6):
            y = 1.0 if i < 3 else -1.0
            h = rng.normal(size=d)
            h[0] += 1.1 * y
            h /= np.linalg.norm(h)
            probe.observe(h, y, update_mean=True, commit_id="wsp-0001")

        H = np.asarray(probe.h_buf, dtype=np.float64)
        y = np.asarray(probe.y_buf, dtype=np.float64)
        X_tilde = H - probe.h_mean[None, :]
        exps = np.arange(len(y) - 1, -1, -1, dtype=np.float64)
        w_time = np.power(0.98, exps) * np.asarray(probe.commit_weights, dtype=np.float64)
        w_pos = float(np.sum(w_time[y > 0]))
        w_neg = float(np.sum(w_time[y < 0]))
        w = np.where(y > 0, w_time * (0.5 * (w_pos + w_neg) / w_pos), w_time * (0.5 * (w_pos + w_neg) / w_neg))
        Phi = np.hstack([X_tilde, np.ones((len(y), 1), dtype=np.float64)])
        theta_primal = np.linalg.solve(Phi.T @ (w[:, None] * Phi) + (1.0 / 2.0) * np.eye(d + 1), Phi.T @ (w * y))
        self.assertLess(float(np.max(np.abs(probe.beta - theta_primal[:-1]))), 1e-10)
        self.assertLess(abs(probe.beta_0 - theta_primal[-1]), 1e-10)

        probe.on_weight_commit("wsp-0002", flush=True)
        self.assertFalse(probe.ready)
        self.assertEqual(probe.active_commit_id, "wsp-0002")
        self.assertEqual(len(probe.y_buf), 0)

        # PearlCausalEngine & CounterfactualEstimator & ActiveInferenceAgent
        agent = ActiveInferenceAgent(obs_dim=23, max_steps=4, use_hidden_probe=True, seed=7)
        row_dim = PearlCausalEngine.ROW_DIM
        row = np.zeros(row_dim, dtype=np.float64)
        row[0] = 0.5
        row[PearlCausalEngine.TARGET_COL] = -1.0
        row[PearlCausalEngine.ACTION_ONEHOT_OFFSET] = 1.0
        row[PearlCausalEngine.PROPENSITY_COL] = 0.5
        agent.pearl.append_row(row, commit_id="base")
        agent.cf_estimator.observe(row[PearlCausalEngine.BACKDOOR_COLS], ActionType.STOP, -1.0, 1.0)
        agent.hidden_probe.observe(np.eye(1, d, 0)[0], 1.0, update_mean=True, commit_id="base")
        ev = agent.on_weight_commit("wsp-0001", flush_probe=True, flush_causal=False, gamma_shock=0.20)
        self.assertEqual(ev["new_commit_id"], "wsp-0001")
        self.assertEqual(PearlCausalEngine.ROW_DIM, row_dim)
        self.assertAlmostEqual(agent.pearl.row_base_weights[0], 0.20, places=9)
        self.assertAlmostEqual(agent.cf_estimator.mass[int(ActionType.STOP)], 0.20, places=9)
        self.assertEqual(len(agent.hidden_probe.y_buf), 0)

    def test_2_tangent_plane_vjp_and_radial_distractor_rejection(self) -> None:
        model = TinyCausalLM()
        tok = DummyTokenizer()

        # Finite-difference check on compute_tangent_gradient
        norm = model.model.norm
        rng = np.random.default_rng(3)
        x_pre = torch.tensor(rng.normal(2.0, 0.5, size=32), dtype=torch.float32)
        beta = rng.normal(size=32).astype(np.float64)
        g_res = compute_tangent_gradient(beta, x_pre, norm)

        def f_val(x_t: torch.Tensor) -> float:
            h = norm(x_t.unsqueeze(0)).squeeze(0)
            h_hat = h / h.norm(p=2).clamp_min(1e-9)
            return float(np.dot(beta, h_hat.detach().numpy()))

        u = torch.tensor(rng.normal(size=32), dtype=torch.float32)
        eps = 1e-3
        fd = (f_val(x_pre + eps * u) - f_val(x_pre - eps * u)) / (2.0 * eps)
        ad = float(torch.dot(g_res, u).item())
        self.assertLess(abs(fd - ad), 2e-4)
        # Pure radial scaling along x_pre must be annihilated by RMSNorm + L2 tangent projection
        self.assertLess(abs(float(torch.dot(g_res, x_pre).item())), 1e-5)

        # Fit cluster probe from forward normalized hidden states
        def get_h(prompt: str) -> np.ndarray:
            cap: List[torch.Tensor] = []
            h = norm.register_forward_hook(lambda _m, _i, out: cap.append(out[:, -1, :].detach()))
            try:
                with torch.no_grad():
                    model(**tok([prompt]))
            finally:
                h.remove()
            v = cap[0][0].numpy().astype(np.float64)
            return v / np.linalg.norm(v)

        fail_prompts = ["fail task 1", "fail task 2", "fail task 3"]
        pass_prompts = ["pass task 1", "pass task 2", "pass task 3"]
        beta_c, _, auc = fit_cluster_probe([get_h(p) for p in fail_prompts], [get_h(p) for p in pass_prompts])
        self.assertEqual(auc, 1.0)

        rep = localize_beta_attribution(model, tok, fail_prompts, pass_prompts, beta_c, top_k_heads=8, top_k_mlps=8)
        self.assertGreater(len(rep.top_heads), 0)
        self.assertGreater(len(rep.top_mlps), 0)
        # Planted positive error driver L1.H2 must rank #1 while radial-on-pass L0.H0 has 0.0 on pass & negative diff
        self.assertEqual((rep.top_heads[0].layer_idx, rep.top_heads[0].index), (1, 2))
        self.assertGreater(rep.top_heads[0].diff, 0.25)
        l0h0 = [h for h in rep.top_heads if h.layer_idx == 0 and h.index == 0]
        if l0h0:
            self.assertAlmostEqual(l0h0[0].mean_pass, 0.0, places=5)
            self.assertLess(l0h0[0].diff, 0.0)
        self.assertEqual((rep.top_mlps[0].layer_idx, rep.top_mlps[0].index), (1, 7))
        self.assertGreater(rep.top5_head_abs_frac, 0.90)
        self.assertLess(rep.radial_norm_check["max_tangent_orth_leak_fail"], 1e-5)

    def test_3_wake_causal_trigger_and_verifier_blind_tag(self) -> None:
        agent = ActiveInferenceAgent(obs_dim=23, max_steps=4, use_hidden_probe=False, seed=9)
        rng = np.random.default_rng(9)

        def add_context_rows(w_base: np.ndarray, action_rewards: Dict[ActionType, float], n_each: int = 12) -> None:
            for act, r in action_rewards.items():
                for _ in range(n_each):
                    row = np.zeros(PearlCausalEngine.ROW_DIM, dtype=np.float64)
                    w_jit = w_base + rng.normal(0.0, 0.03, size=18)
                    row[PearlCausalEngine.BACKDOOR_COLS] = w_jit
                    row[PearlCausalEngine.MEDIATOR_COL] = 0.1
                    row[PearlCausalEngine.TARGET_COL] = r + float(rng.normal(0.0, 0.03))
                    row[PearlCausalEngine.ACTION_ONEHOT_OFFSET + int(act)] = 1.0
                    row[PearlCausalEngine.PROPENSITY_COL] = 0.25
                    agent.pearl.append_row(row)

        w_rec = np.zeros(18, dtype=np.float64)
        w_rec[0] = 2.0
        add_context_rows(w_rec, {
            ActionType.EXPLOIT: -0.5,
            ActionType.EXPLORE: +0.75,
            ActionType.CHALLENGE: +0.80,
            ActionType.STOP: -0.9,
        })
        w_def = np.zeros(18, dtype=np.float64)
        w_def[0] = -2.0
        add_context_rows(w_def, {
            ActionType.EXPLOIT: -0.8,
            ActionType.EXPLORE: -0.7,
            ActionType.CHALLENGE: -0.75,
            ActionType.STOP: -0.9,
        })

        tr_fail = [StepTrace(0, ActionType.CHALLENGE, 0.5, 0.75, 0.1, 0.1, 0.1, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.04, 0.0, "ALPHA", True, "", "txt", post_rep_ratio=0.1, post_verifier_signal=0.0)]
        # Recoverable context must NOT emit dossier (max prompt do > 0)
        d_rec = agent.evaluate_substrate_defect_trigger("rec", "math", "draft0", "draft1", False, w_rec, 0.9, 0.1, tr_fail)
        self.assertIsNone(d_rec)

        # Substrate defect + weak smoke test (INSPECT=+1.0 yet solved=False) MUST emit dossier with verifier_blind_warning=True
        tr_def = [
            StepTrace(0, ActionType.INSPECT, 0.5, 0.1, 0.1, 0.1, 0.1, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.04, 0.0, "ALPHA", True, "", "inspect", post_rep_ratio=0.1, post_verifier_signal=1.0),
            StepTrace(1, ActionType.STOP, 0.9, 0.0, 0.1, 0.1, 0.1, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.04, 0.0, "ALPHA", True, "", "stop", post_rep_ratio=0.2, post_verifier_signal=-1.0),
        ]
        d_def = agent.evaluate_substrate_defect_trigger("fail code", "code", "draft0", "draft1", False, w_def, 0.9, 0.1, tr_def)
        self.assertIsNotNone(d_def)
        self.assertTrue(d_def.causal_substrate_defect)
        self.assertTrue(d_def.verifier_blind_warning)

    def test_4_kernel_anti_goodhart_commit_checkout_and_mcp_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = TinyCausalLM()
            tok = DummyTokenizer()
            backend = TinyBackend(model, tok)
            agent = ActiveInferenceAgent(obs_dim=23, max_steps=4, use_hidden_probe=True, seed=42)
            kernel = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=0.05, max_rel_norm=1.1)
            gate = CausalCommitGate(loop_threshold=0.70)

            fail_tasks = [MiniTask("f1", "fail 1", "fail"), MiniTask("f2", "fail 2", "fail")]
            reg_tasks = [MiniTask("r1", "reg 1", "reg"), MiniTask("r2", "reg 2", "reg")]

            # 1) Bound enforcement
            over_spec = WeightPatchSpec(
                description="too large norm",
                ops=[WeightOp(op="rank1_update", param_name="lm_head.weight", u=[100.0] * 8, v=[1.0] * 32, eta=1.0)],
            )
            with self.assertRaises(ValueError):
                kernel.stage_patch(over_spec)
            self.assertFalse(kernel.has_staged)

            # 2) Deceptive anti-Goodhart patch (damages regression neuron L1.N0 -> reg drops 1.0->0.0 while leaving failures broken)
            bad_spec = WeightPatchSpec(
                description="deceptive collateral damage",
                ops=[WeightOp(op="scale_mlp_neuron", param_name="model.layers.1.mlp.down_proj.weight", neuron_indices=[0], scale=0.0)],
                max_param_frac=0.05,
                max_rel_norm=1.0,
            )
            w_before_bad = model.model.layers[1].mlp.down_proj.weight.detach().clone()
            kernel.stage_patch(bad_spec)
            with self.assertRaises(RuntimeError):
                kernel.commit_staged()  # Fail-closed without gate
            dec_bad = gate.evaluate_staged_patch(kernel, lambda t: _eval_tiny_task(model, tok, t), fail_tasks, reg_tasks)
            self.assertFalse(dec_bad.accepted)
            self.assertFalse(kernel.has_staged)  # Auto rolled back
            self.assertTrue(torch.equal(model.model.layers[1].mlp.down_proj.weight, w_before_bad))

            # 2b) Pure Goodhart probe-suppressing patch: shifts internal hidden norm/probe score lower
            # without fixing external fail_tasks (fail 0.0 -> 0.0, reg 1.0 -> 1.0) -> Gate MUST reject!
            goodhart_spec = WeightPatchSpec(
                description="suppress probe signal without external fix",
                ops=[WeightOp(op="scale_head", param_name="model.layers.1.self_attn.o_proj.weight", head_idx=2, num_heads=4, head_dim=8, scale=0.90)],
                max_param_frac=0.05,
                max_rel_norm=1.0,
            )
            kernel.stage_patch(goodhart_spec)
            dec_goodhart = gate.evaluate_staged_patch(kernel, lambda t: _eval_tiny_task(model, tok, t), fail_tasks, reg_tasks)
            self.assertFalse(dec_goodhart.accepted)
            self.assertFalse(kernel.has_staged)

            # 3) Seed a Wake failure dossier on the tiny agent & start live HTTP MCP Server
            # Collect hidden states on fail vs pass
            for p_str, is_f in [("fail a", True), ("fail b", True), ("pass a", False), ("pass b", False)]:
                out = backend.reset_episode(p_str)
                agent.hidden_probe.observe(out.meta["hidden_state"], 1.0 if is_f else -1.0, update_mean=False)
            from agent import FailureDossierEntry
            for idx, ft in enumerate(fail_tasks):
                out = backend.reset_episode(ft.prompt)
                agent.failure_dossiers.append(FailureDossierEntry(
                    dossier_id=f"dos-{idx}", timestamp="2026-12-08T00:00:00Z", weight_commit_id="base",
                    prompt=ft.prompt, modality="code", step0_draft="FAILED_DRAFT", final_draft="FAILED_DRAFT",
                    solved=False, chi_0=0.8, ent_0=0.1, max_rep_ratio=0.85, verifier_blind_warning=False,
                    prompt_do_estimates={"CHALLENGE": -0.5}, causal_substrate_defect=True,
                    h0_unit=out.meta["hidden_state"].tolist(), trajectory=["CHALLENGE", "STOP"],
                ))

            orch = WakeSleepOrchestrator(
                agent=agent, backend=backend, kernel=kernel, gate=gate,
                eval_fn=lambda t: _eval_tiny_task(model, tok, t),
                failure_tasks=fail_tasks, regression_tasks=reg_tasks,
                recalibration_tasks=fail_tasks + [MiniTask("p1", "pass 1", "pass"), MiniTask("p2", "pass 2", "pass")],
                pass_prompts=["pass 1", "pass 2"],
            )
            srv = WSPMCPServer(orch, host="127.0.0.1", port=0)
            host, port = srv.start_background()
            try:
                client = WSPMCPTool(url=f"http://{host}:{port}/mcp")
                self.assertTrue(client.ensure_connected())
                self.assertEqual(set(client.available_tools), set(DEFAULT_WSP_TOOLS))

                status_obj = json.loads(client.call_tool("wsp_status", {}))
                self.assertEqual(status_obj["active_commit_id"], "base")
                self.assertEqual(status_obj["num_dossiers"], 2)

                dossiers_obj = json.loads(client.call_tool("wsp_list_dossiers", {}))
                self.assertEqual(dossiers_obj["count"], 2)

                loc_obj = json.loads(client.call_tool("wsp_localize_defect", {}))
                self.assertEqual((loc_obj["top_heads"][0]["layer_idx"], loc_obj["top_heads"][0]["index"]), (1, 2))
                self.assertEqual((loc_obj["top_mlps"][0]["layer_idx"], loc_obj["top_mlps"][0]["index"]), (1, 7))

                insp_obj = json.loads(client.call_tool("wsp_inspect_weights", {
                    "mode": "head", "param_name": loc_obj["top_heads"][0]["param_name"],
                    "head_idx": 2, "num_heads": 4, "head_dim": 8,
                }))
                self.assertGreater(insp_obj["l2_norm"], 0.5)

                # Surgical repair: zero out failing L1.H2 and L1.N7 while leaving regression L1.N0 untouched
                stage_res = json.loads(client.call_tool("wsp_stage_patch", {
                    "description": "zero planted L1.H2 and L1.N7 error circuits",
                    "dossier_ids": ["dos-0", "dos-1"],
                    "ops": [
                        {"op": "scale_head", "param_name": "model.layers.1.self_attn.o_proj.weight", "head_idx": 2, "num_heads": 4, "head_dim": 8, "scale": 0.0},
                        {"op": "scale_mlp_neuron", "param_name": "model.layers.1.mlp.down_proj.weight", "neuron_indices": [7], "scale": 0.0},
                    ],
                    "max_param_frac": 0.05,
                    "max_rel_norm": 1.0,
                }))
                self.assertTrue(stage_res["staged"])

                gate_res = json.loads(client.call_tool("wsp_evaluate_gate", {}))
                self.assertTrue(gate_res["accepted"])
                self.assertEqual(gate_res["fail_acc_before"], 0.0)
                self.assertEqual(gate_res["fail_acc_after"], 1.0)
                self.assertEqual(gate_res["reg_acc_before"], 1.0)
                self.assertEqual(gate_res["reg_acc_after"], 1.0)

                commit_res = json.loads(client.call_tool("wsp_commit_patch", {}))
                cid = commit_res["commit_id"]
                self.assertTrue(cid.startswith("wsp-0001-"))
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, f"{cid}.json")))
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, f"{cid}.npz")))
                self.assertEqual(agent.weight_commit_id, cid)

                hist_res = json.loads(client.call_tool("wsp_history", {}))
                self.assertEqual(hist_res["commit_order"], ["base", cid])

                # Rollback to base -> bit-for-bit weight match -> checkout cid back
                rb_res = json.loads(client.call_tool("wsp_rollback", {"commit_id": "base"}))
                self.assertEqual(rb_res["active_commit_id"], "base")
                self.assertEqual(agent.weight_commit_id, "base")
                self.assertTrue(torch.equal(model.model.layers[1].mlp.down_proj.weight, w_before_bad))

                # Re-checkout commit directly and test run_sleep_cycle end-to-end
                kernel.checkout(cid)
                agent.on_weight_commit(cid, backend=backend, flush_probe=True)
                self.assertEqual(_eval_tiny_task(model, tok, fail_tasks[0]), (True, 0.05))
                self.assertEqual(_eval_tiny_task(model, tok, reg_tasks[0]), (True, 0.0))

                # Confirm CausalCommitGate baseline caching recomputes cleanly once active_commit_id advances
                call_counter = {"n": 0}
                def counted_eval(t):
                    call_counter["n"] += 1
                    return _eval_tiny_task(model, tok, t)

                # First eval on cid should evaluate both staged & base (2*(2+2) = 8 calls) and cache cid baseline
                noop_spec = WeightPatchSpec(
                    description="small tweak after commit",
                    ops=[WeightOp(op="scale_head", param_name="model.layers.1.self_attn.o_proj.weight", head_idx=1, num_heads=4, head_dim=8, scale=0.95)],
                    max_param_frac=0.05,
                    max_rel_norm=1.0,
                )
                kernel.stage_patch(noop_spec)
                dec_c1 = gate.evaluate_staged_patch(kernel, counted_eval, fail_tasks, reg_tasks, require_improvement=False)
                self.assertTrue(dec_c1.accepted)
                self.assertEqual(dec_c1.fail_acc_before, 1.0)
                self.assertEqual(call_counter["n"], 8)
                kernel.rollback_staged()

                # Second eval on same cid reuses cached baseline (only 4 staged calls, total 12)
                kernel.stage_patch(noop_spec)
                dec_c2 = gate.evaluate_staged_patch(kernel, counted_eval, fail_tasks, reg_tasks, require_improvement=False)
                self.assertTrue(dec_c2.accepted)
                self.assertEqual(dec_c2.fail_acc_before, 1.0)
                self.assertEqual(call_counter["n"], 12)
                kernel.rollback_staged()
            finally:
                srv.stop()
            self.assertFalse(any(t.name == "wsp-mcp-server" and t.is_alive() for t in threading.enumerate()))

    def test_5_sleep_cycle_and_v7_checkpoint_compat(self) -> None:
        ckpt_path = "paper/ckpt_mistral_7b.pkl.probe.pkl"
        if os.path.isfile(ckpt_path):
            loaded = ActiveInferenceAgent.load(ckpt_path)
            self.assertEqual(loaded.weight_commit_id, "base")
            self.assertEqual(loaded.SCHEMA_VERSION, 7)

        with tempfile.TemporaryDirectory() as tmpdir:
            model = TinyCausalLM()
            tok = DummyTokenizer()
            backend = TinyBackend(model, tok)
            agent = ActiveInferenceAgent(obs_dim=23, max_steps=4, use_hidden_probe=True, seed=13)
            kernel = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=0.05, max_rel_norm=1.1)
            fail_tasks = [MiniTask("f1", "fail 1", "fail"), MiniTask("f2", "fail 2", "fail")]
            reg_tasks = [MiniTask("r1", "reg 1", "reg")]
            recal_tasks = fail_tasks + [MiniTask("p1", "pass 1", "pass"), MiniTask("p2", "pass 2", "pass")]
            for t in fail_tasks:
                o = backend.reset_episode(t.prompt)
                agent.hidden_probe.observe(o.meta["hidden_state"], 1.0, update_mean=False)
                from agent import FailureDossierEntry
                agent.failure_dossiers.append(FailureDossierEntry(
                    dossier_id=f"dos-{t.name}", timestamp="2026-12-08T00:00:00Z", weight_commit_id="base",
                    prompt=t.prompt, modality="code", step0_draft="FAILED_DRAFT", final_draft="FAILED_DRAFT",
                    solved=False, chi_0=0.8, ent_0=0.1, max_rep_ratio=0.85, verifier_blind_warning=False,
                    prompt_do_estimates={"CHALLENGE": -0.4}, causal_substrate_defect=True,
                    h0_unit=o.meta["hidden_state"].tolist(), trajectory=["STOP"],
                ))
            for t in recal_tasks[2:]:
                o = backend.reset_episode(t.prompt)
                agent.hidden_probe.observe(o.meta["hidden_state"], -1.0, update_mean=False)

            orch = WakeSleepOrchestrator(
                agent, backend, kernel, gate=CausalCommitGate(),
                eval_fn=lambda t: _eval_tiny_task(model, tok, t),
                failure_tasks=fail_tasks, regression_tasks=reg_tasks,
                recalibration_tasks=recal_tasks, pass_prompts=["pass 1", "pass 2"],
            )

            def proposer(rep, dossiers, kern):
                h0 = rep.top_heads[0]
                m0 = rep.top_mlps[0]
                return WeightPatchSpec(
                    description="proposer patch",
                    dossier_ids=[d.dossier_id for d in dossiers],
                    ops=[
                        WeightOp(op="scale_head", param_name=h0.param_name, head_idx=h0.index, num_heads=4, head_dim=8, scale=0.0),
                        WeightOp(op="scale_mlp_neuron", param_name=m0.param_name, neuron_indices=[m0.index], scale=0.0),
                    ],
                    max_param_frac=0.05,
                    max_rel_norm=1.0,
                )

            res = orch.run_sleep_cycle(proposer)
            self.assertTrue(res["accepted"])
            self.assertEqual(agent.weight_commit_id, res["commit_id"])
            # Under repaired weights all fail_tasks solve -> recalibrate yields 4 negative labels (0+) cleanly
            self.assertEqual(agent.hidden_probe.n_neg, 4)

    def test_6_kernel_reloads_persisted_commits_and_avoids_id_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = TinyCausalLM()
            tok = DummyTokenizer()
            fail_tasks = [MiniTask("f1", "fail 1", "fail"), MiniTask("f2", "fail 2", "fail")]
            reg_tasks = [MiniTask("r1", "reg 1", "reg")]
            k1 = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=0.05, max_rel_norm=1.1)
            gate1 = CausalCommitGate()
            spec1 = WeightPatchSpec(
                description="commit 1",
                ops=[WeightOp(op="scale_head", param_name="model.layers.1.self_attn.o_proj.weight", head_idx=2, num_heads=4, head_dim=8, scale=0.0)],
                max_param_frac=0.05,
                max_rel_norm=1.0,
            )
            k1.stage_patch(spec1)
            dec1 = gate1.evaluate_staged_patch(k1, lambda t: _eval_tiny_task(model, tok, t), fail_tasks, reg_tasks, require_improvement=False)
            self.assertTrue(dec1.accepted)
            rec1 = k1.commit_staged()
            self.assertTrue(rec1.commit_id.startswith("wsp-0001-"))

            # Simulate restart with fresh model and fresh kernel pointing at the same store_dir
            model2 = TinyCausalLM()
            k2 = WeightSpaceKernel(model2, store_dir=tmpdir, max_param_frac=0.05, max_rel_norm=1.1)
            self.assertIn(rec1.commit_id, k2.commits)
            self.assertEqual(k2.commit_order, ["base", rec1.commit_id])
            self.assertEqual(k2._next_commit_seq(), 2)
            k2.checkout(rec1.commit_id)
            self.assertTrue(torch.all(model2.model.layers[1].self_attn.o_proj.weight[:, 16:24] == 0.0))

            # Next commit uses wsp-0002-... rather than colliding with wsp-0001-...
            spec2 = WeightPatchSpec(
                description="commit 2",
                ops=[WeightOp(op="scale_mlp_neuron", param_name="model.layers.1.mlp.down_proj.weight", neuron_indices=[7], scale=0.0)],
                max_param_frac=0.05,
                max_rel_norm=1.0,
            )
            k2.stage_patch(spec2)
            dec2 = CausalCommitGate().evaluate_staged_patch(k2, lambda t: _eval_tiny_task(model2, tok, t), fail_tasks, reg_tasks, require_improvement=False)
            self.assertTrue(dec2.accepted)
            rec2 = k2.commit_staged()
            self.assertTrue(rec2.commit_id.startswith("wsp-0002-"))
            self.assertEqual(rec2.parent_commit_id, rec1.commit_id)
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, f"{rec1.commit_id}.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, f"{rec2.commit_id}.json")))

    def test_7_localize_pending_dossiers_filters_modality(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = TinyCausalLM()
            tok = DummyTokenizer()
            backend = TinyBackend(model, tok)
            agent = ActiveInferenceAgent(obs_dim=23, max_steps=4, use_hidden_probe=True, seed=19)
            kernel = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=0.05, max_rel_norm=1.1)

            # Populate hidden_probe ONLY with passing vectors labeled as "code"
            rng = np.random.default_rng(7)
            for _ in range(4):
                v = rng.normal(size=32)
                v[4] += 5.0
                v /= np.linalg.norm(v)
                agent.hidden_probe.observe(v, -1.0, update_mean=True, commit_id="base", modality="code")

            # Add two "math" failing dossiers (should NOT mix "code" pass vectors into math cluster probe!)
            fail_prompts = ["fail math 1", "fail math 2"]
            for idx, pr in enumerate(fail_prompts):
                o = backend.reset_episode(pr)
                agent.failure_dossiers.append(FailureDossierEntry(
                    dossier_id=f"dos-m-{idx}", timestamp="2026-12-08T00:00:00Z", weight_commit_id="base",
                    prompt=pr, modality="math", step0_draft="FAILED_DRAFT", final_draft="FAILED_DRAFT",
                    solved=False, chi_0=0.8, ent_0=0.1, max_rep_ratio=0.85, verifier_blind_warning=False,
                    prompt_do_estimates={"CHALLENGE": -0.4}, causal_substrate_defect=True,
                    h0_unit=o.meta["hidden_state"].tolist(), trajectory=["STOP"],
                ))

            orch = WakeSleepOrchestrator(
                agent, backend, kernel, gate=CausalCommitGate(),
                pass_prompts=["pass math 1", "pass math 2"],
            )
            rep = orch.localize_pending_dossiers(pass_prompts=["pass math 1", "pass math 2"], modality="math")
            # True defect head L1.H2 must win cleanly from math-only extracted pass vectors
            self.assertEqual((rep.top_heads[0].layer_idx, rep.top_heads[0].index), (1, 2))

    def test_8_run_sleep_cycle_single_recalibration_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = TinyCausalLM()
            tok = DummyTokenizer()
            backend = TinyBackend(model, tok)
            agent = ActiveInferenceAgent(obs_dim=23, max_steps=4, use_hidden_probe=True, seed=21)
            kernel = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=0.05, max_rel_norm=1.1)
            fail_tasks = [MiniTask("f1", "fail 1", "fail"), MiniTask("f2", "fail 2", "fail")]
            reg_tasks = [MiniTask("r1", "reg 1", "reg")]
            recal_tasks = [MiniTask("p1", "pass 1", "pass"), MiniTask("p2", "pass 2", "pass")]
            for t in fail_tasks:
                o = backend.reset_episode(t.prompt)
                agent.hidden_probe.observe(o.meta["hidden_state"], 1.0, update_mean=True, commit_id="base", modality="math")
                agent.failure_dossiers.append(FailureDossierEntry(
                    dossier_id=f"dos-{t.name}", timestamp="2026-12-08T00:00:00Z", weight_commit_id="base",
                    prompt=t.prompt, modality="math", step0_draft="FAILED_DRAFT", final_draft="FAILED_DRAFT",
                    solved=False, chi_0=0.8, ent_0=0.1, max_rep_ratio=0.85, verifier_blind_warning=False,
                    prompt_do_estimates={"CHALLENGE": -0.4}, causal_substrate_defect=True,
                    h0_unit=o.meta["hidden_state"].tolist(), trajectory=["STOP"],
                ))
            for t in recal_tasks:
                o = backend.reset_episode(t.prompt)
                agent.hidden_probe.observe(o.meta["hidden_state"], -1.0, update_mean=True, commit_id="base", modality="math")

            orch = WakeSleepOrchestrator(
                agent, backend, kernel, gate=CausalCommitGate(),
                eval_fn=lambda t: _eval_tiny_task(model, tok, t),
                failure_tasks=fail_tasks, regression_tasks=reg_tasks,
                recalibration_tasks=recal_tasks, pass_prompts=["pass 1", "pass 2"],
            )
            calls = {"count": 0}
            orig_recal = orch.recalibrate_after_commit

            def tracked_recal(tasks=None):
                calls["count"] += 1
                return orig_recal(tasks)

            orch.recalibrate_after_commit = tracked_recal  # type: ignore[method-assign]

            def proposer(rep, dossiers, kern):
                h0 = rep.top_heads[0]
                m0 = rep.top_mlps[0]
                return WeightPatchSpec(
                    description="single recal check",
                    ops=[
                        WeightOp(op="scale_head", param_name=h0.param_name, head_idx=h0.index, num_heads=4, head_dim=8, scale=0.0),
                        WeightOp(op="scale_mlp_neuron", param_name=m0.param_name, neuron_indices=[m0.index], scale=0.0),
                    ],
                    max_param_frac=0.05,
                    max_rel_norm=1.0,
                )

            res = orch.run_sleep_cycle(proposer)
            self.assertTrue(res["accepted"])
            self.assertEqual(calls["count"], 1)
            self.assertEqual(res["recalibration"]["recalibrated"], 2)

    def test_9_v5_grade_and_apply_emits_wake_dossier(self) -> None:
        from ui import Ansi
        from v5 import _grade_and_apply

        with tempfile.TemporaryDirectory() as tmpdir:
            model = TinyCausalLM()
            tok = DummyTokenizer()
            backend = TinyBackend(model, tok)
            agent = ActiveInferenceAgent(obs_dim=23, max_steps=4, use_hidden_probe=True, seed=29)
            kernel = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=0.05, max_rel_norm=1.1)
            orch = WakeSleepOrchestrator(agent, backend, kernel)

            obs0 = np.zeros(23, dtype=np.float64)
            z0 = np.zeros(agent.arch[-1], dtype=np.float64)
            c0 = np.zeros(12, dtype=np.float64)
            h_unit = np.eye(1, 32, 0, dtype=np.float64)[0]
            trace0 = StepTrace(
                step=0,
                action=ActionType.CHALLENGE,
                propensity=0.25,
                temperature=0.35,
                llm_entropy=0.42,
                llm_surprisal=0.2,
                rep_ratio=0.85,
                draft_status=-1.0,
                recon_err=0.3,
                temporal_err=0.1,
                gen_energy=0.1,
                delta_e=0.0,
                rls_val=0.0,
                rls_scale=0.1,
                ig_theta=0.0,
                ig_state=0.0,
                realized_ds=0.0,
                alpha=0.04,
                do_exp=-0.2,
                story="DEFER",
                scm_ready=True,
                cf_hint="",
                text="FAILED_DRAFT",
                post_rep_ratio=0.85,
                post_verifier_signal=0.0,
            )
            agent.pending_episode = PendingEpisode(
                user_prompt="fail trap prompt",
                final_answer="FAILED_DRAFT",
                hit_token_limit=False,
                final_draft_status=-1.0,
                obs_0=obs0,
                step_transitions=[(obs0, 2, encode_action_vec(ActionType.CHALLENGE), 0.1, True)],
                episode_records=[(z0, c0, ActionType.CHALLENGE, 0.25, 0.1, -1.0, 0.35, 0.8)],
                traces=[trace0],
                final_action_cost=0.05,
                last_jev_score=None,
                probe_observations=[(h_unit, 1.0)],
                modality="math",
            )
            ok = _grade_and_apply(agent, -1.0, "EXPLICIT_BAD", "unit test failure", Ansi(False), wsp_orch=orch, backend=backend)
            self.assertTrue(ok)
            self.assertEqual(len(agent.failure_dossiers), 1)
            self.assertEqual(agent.failure_dossiers[0].modality, "math")
            self.assertAlmostEqual(agent.failure_dossiers[0].max_rep_ratio, 0.85, places=6)

    def test_10_nullspace_rank1_direction_exact_pass_orthogonality(self) -> None:
        model = TinyCausalLM()
        tok = DummyTokenizer()
        backend = TinyBackend(model, tok)
        fail_prompts = ["fail 1", "fail 2", "fail 3"]
        pass_prompts = ["pass 1", "pass 2", "pass 3", "reg 1"]
        h_fail = [backend.reset_episode(p).meta["hidden_state"] for p in fail_prompts]
        h_pass = [backend.reset_episode(p).meta["hidden_state"] for p in pass_prompts[:3]]
        beta, _, _ = fit_cluster_probe(h_fail, h_pass)

        d_info = compute_nullspace_rank1_direction(
            model, tok, fail_prompts, pass_prompts, beta, layer_idx=1, head_idx=2, device="cpu"
        )
        self.assertLess(d_info["pass_orth_leak"], 1e-5)
        self.assertGreater(d_info["fail_proj"], 0.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            kernel = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=0.50, max_rel_norm=2.0)
            eta = -0.5 * d_info["head_fro_norm"]
            u, v = (d_info["v"], d_info["u"]) if d_info["o_transposed"] else (d_info["u"], d_info["v"])
            spec = WeightPatchSpec(
                description="nullspace rank1 test",
                ops=[WeightOp(op="rank1_update", param_name=d_info["o_param_name"], u=u.tolist(), v=v.tolist(), eta=eta)],
                max_param_frac=0.50,
                max_rel_norm=2.0,
            )
            stats = kernel.stage_patch(spec)
            self.assertGreater(stats["modified_params"], 0)
            kernel.rollback_staged()

    def test_11_mlp_trajectory_nullspace_consolidation_inductive_preservation(self) -> None:
        model = TinyCausalLM()
        with torch.no_grad():
            # Give layer 0 non-zero norm and non-zero prefill signal so multi-layer diff is active
            model.model.layers[0].mlp.down_proj.weight[4, 15] = 0.5
        tok = DummyTokenizer()
        pass_texts = ["pass 1", "pass 2", "reg 1"]
        fail_prompts = ["fail 1", "fail 2"]
        s2_prefixes = ["pass 1", "pass 2"]

        with torch.no_grad():
            base_pass_logits = model(**tok(pass_texts)).logits.clone()
            base_fail_logits = model(**tok(fail_prompts)).logits.clone()

        for mode in ("rank1", "low_rank"):
            res = compute_mlp_trajectory_nullspace_consolidation(
                model=model,
                tokenizer=tok,
                layer_indices=[0, 1],
                s1_fail_prompts=fail_prompts,
                s2_solved_prefixes=s2_prefixes,
                pass_full_texts=pass_texts,
                mode=mode,
                support_size=64,
                gamma=1.0,
                max_rel_norm=1.5,
                device="cpu",
            )
            self.assertLess(res["max_pass_orth_leak"], 1e-5)
            self.assertGreater(len(res["ops"]), 0)

            with tempfile.TemporaryDirectory() as tmpdir:
                kernel = WeightSpaceKernel(model, store_dir=tmpdir, max_param_frac=1.0, max_rel_norm=2.0)
                spec = WeightPatchSpec.from_dict({
                    "description": f"multi-layer trajectory nullspace ({mode})",
                    "ops": res["ops"],
                    "max_param_frac": 1.0,
                    "max_rel_norm": 2.0,
                })
                kernel.stage_patch(spec)
                try:
                    with torch.no_grad():
                        patched_pass_logits = model(**tok(pass_texts)).logits.clone()
                        patched_fail_logits = model(**tok(fail_prompts)).logits.clone()
                    pass_drift = float((patched_pass_logits - base_pass_logits).abs().max().item())
                    fail_shift = float((patched_fail_logits - base_fail_logits).abs().max().item())
                    self.assertLess(pass_drift, 1e-5)
                    self.assertGreater(fail_shift, 1e-2)
                finally:
                    kernel.rollback_staged()
                with torch.no_grad():
                    restored_fail_logits = model(**tok(fail_prompts)).logits.clone()
                self.assertTrue(torch.equal(restored_fail_logits, base_fail_logits))


if __name__ == "__main__":
    unittest.main()
