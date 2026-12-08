from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from rls import DualHiddenErrorRLS


@dataclass
class ComponentAttribution:
    kind: str  # "head" | "mlp_neuron"
    layer_idx: int
    index: int
    param_name: str
    mean_fail: float
    mean_pass: float
    diff: float
    abs_diff: float
    z_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "layer_idx": self.layer_idx,
            "index": self.index,
            "param_name": self.param_name,
            "mean_fail": float(self.mean_fail),
            "mean_pass": float(self.mean_pass),
            "diff": float(self.diff),
            "abs_diff": float(self.abs_diff),
            "z_score": float(self.z_score),
        }


@dataclass
class LocalizationReport:
    n_fail: int
    n_pass: int
    num_layers: int
    hidden_dim: int
    top5_head_abs_frac: float
    head_entropy_norm: float
    top_heads: List[ComponentAttribution] = field(default_factory=list)
    top_mlps: List[ComponentAttribution] = field(default_factory=list)
    layer_head_abs_totals: List[float] = field(default_factory=list)
    layer_mlp_abs_totals: List[float] = field(default_factory=list)
    radial_norm_check: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_fail": self.n_fail,
            "n_pass": self.n_pass,
            "num_layers": self.num_layers,
            "hidden_dim": self.hidden_dim,
            "top5_head_abs_frac": float(self.top5_head_abs_frac),
            "head_entropy_norm": float(self.head_entropy_norm),
            "top_heads": [h.to_dict() for h in self.top_heads],
            "top_mlps": [m.to_dict() for m in self.top_mlps],
            "layer_head_abs_totals": [float(x) for x in self.layer_head_abs_totals],
            "layer_mlp_abs_totals": [float(x) for x in self.layer_mlp_abs_totals],
            "radial_norm_check": {k: float(v) for k, v in self.radial_norm_check.items()},
        }


def _resolve_attr_chain(root: Any, chain: Sequence[str]) -> Optional[Any]:
    cur = root
    for attr in chain:
        cur = getattr(cur, attr, None)
        if cur is None:
            return None
    return cur


def _infer_num_heads_and_dim(model: Any, layer: Any, attn: Any, o_in_features: int, hidden_dim: int) -> Tuple[int, int]:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    n_heads = (
        getattr(attn, "num_heads", None)
        or getattr(attn, "num_attention_heads", None)
        or getattr(layer, "num_heads", None)
        or getattr(cfg, "num_attention_heads", None)
        or getattr(text_cfg, "num_attention_heads", None)
        or getattr(cfg, "n_head", None)
    )
    h_dim = (
        getattr(attn, "head_dim", None)
        or getattr(cfg, "head_dim", None)
        or getattr(text_cfg, "head_dim", None)
    )
    if n_heads is not None and h_dim is not None and int(n_heads) * int(h_dim) == o_in_features:
        return int(n_heads), int(h_dim)
    if n_heads is not None and int(n_heads) > 0 and o_in_features % int(n_heads) == 0:
        return int(n_heads), o_in_features // int(n_heads)
    if h_dim is not None and int(h_dim) > 0 and o_in_features % int(h_dim) == 0:
        return o_in_features // int(h_dim), int(h_dim)
    fallback_heads = int(n_heads) if (n_heads is not None and int(n_heads) > 0) else 1
    if o_in_features % fallback_heads == 0:
        return fallback_heads, o_in_features // fallback_heads
    return 1, o_in_features


def locate_transformer_components(model: torch.nn.Module) -> Dict[str, Any]:
    """Resolve final_norm and per-layer attention/MLP output projections across HF CausalLM families."""
    mod_names = {id(mod): name for name, mod in model.named_modules()}
    param_names = {id(p): name for name, p in model.named_parameters()}

    norm_chains = [
        ("model", "norm"),
        ("model", "language_model", "norm"),
        ("language_model", "model", "norm"),
        ("language_model", "norm"),
        ("transformer", "ln_f"),
        ("gpt_neox", "final_layer_norm"),
        ("norm",),
    ]
    final_norm = None
    for ch in norm_chains:
        cand = _resolve_attr_chain(model, ch)
        if cand is not None and hasattr(cand, "register_forward_hook"):
            final_norm = cand
            break
    if final_norm is None:
        raise RuntimeError(f"Could not locate final norm module on '{type(model).__name__}'")

    layer_chains = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]
    layers = None
    for ch in layer_chains:
        cand = _resolve_attr_chain(model, ch)
        if cand is not None and hasattr(cand, "__len__") and len(cand) > 0:
            layers = cand
            break
    if layers is None:
        raise RuntimeError(f"Could not locate transformer layer list on '{type(model).__name__}'")

    hidden_dim = None
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    for obj in (cfg, text_cfg):
        if obj is not None:
            for k in ("hidden_size", "d_model", "dim", "n_embd"):
                val = getattr(obj, k, None)
                if val is not None:
                    hidden_dim = int(val)
                    break
        if hidden_dim is not None:
            break

    layer_specs: List[Dict[str, Any]] = []
    for l_idx, layer in enumerate(layers):
        attn = (
            getattr(layer, "self_attn", None)
            or getattr(layer, "attn", None)
            or getattr(layer, "attention", None)
        )
        o_proj = None
        if attn is not None:
            for attr in ("o_proj", "out_proj", "c_proj", "dense"):
                cand = getattr(attn, attr, None)
                if cand is not None and hasattr(cand, "weight"):
                    o_proj = cand
                    break
        mlp = getattr(layer, "mlp", None)
        down_proj = None
        if mlp is not None:
            for attr in ("down_proj", "c_proj", "w2", "dense_4h_to_h"):
                cand = getattr(mlp, attr, None)
                if cand is not None and hasattr(cand, "weight"):
                    down_proj = cand
                    break

        if o_proj is None or down_proj is None:
            continue

        o_w = o_proj.weight
        o_transposed = (type(o_proj).__name__ == "Conv1D")
        o_in = int(o_w.shape[0] if o_transposed else o_w.shape[1])
        o_out = int(o_w.shape[1] if o_transposed else o_w.shape[0])
        if hidden_dim is None:
            hidden_dim = o_out

        d_w = down_proj.weight
        down_transposed = (type(down_proj).__name__ == "Conv1D")
        d_in = int(d_w.shape[0] if down_transposed else d_w.shape[1])

        num_heads, head_dim = _infer_num_heads_and_dim(model, layer, attn, o_in, hidden_dim)
        layer_specs.append(
            {
                "layer_idx": l_idx,
                "layer_module": layer,
                "has_post_ffn_norm": hasattr(layer, "post_feedforward_layernorm"),
                "o_proj": o_proj,
                "o_module_name": mod_names.get(id(o_proj), f"layer_{l_idx}.o_proj"),
                "o_param_name": param_names.get(id(o_w), f"{mod_names.get(id(o_proj), '')}.weight"),
                "o_transposed": o_transposed,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "down_proj": down_proj,
                "down_module_name": mod_names.get(id(down_proj), f"layer_{l_idx}.down_proj"),
                "down_param_name": param_names.get(id(d_w), f"{mod_names.get(id(down_proj), '')}.weight"),
                "down_transposed": down_transposed,
                "mlp_dim": d_in,
            }
        )

    if not layer_specs:
        raise RuntimeError(f"No o_proj / down_proj pairs found on '{type(model).__name__}'")

    return {
        "final_norm": final_norm,
        "final_norm_name": mod_names.get(id(final_norm), "final_norm"),
        "hidden_dim": int(hidden_dim or layer_specs[0]["o_proj"].weight.shape[0]),
        "layers": layer_specs,
    }


def _auroc_simple(labels: Sequence[bool], scores: Sequence[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def fit_cluster_probe(
    h_fail: Sequence[np.ndarray],
    h_pass: Sequence[np.ndarray],
    prior_variance: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit a cluster-local DualHiddenErrorRLS probe strictly on (fail=+1, pass=-1) unit vectors."""
    if len(h_fail) < 2 or len(h_pass) < 2:
        raise ValueError(f"Need >= 2 fail and >= 2 pass hidden vectors, got {len(h_fail)}/{len(h_pass)}")
    probe = DualHiddenErrorRLS(
        prior_variance=prior_variance,
        forgetting_factor=1.0,
        max_window=max(256, len(h_fail) + len(h_pass) + 16),
        min_samples=4,
        min_per_class=2,
        class_balance=True,
    )
    n_max = max(len(h_fail), len(h_pass))
    for i in range(n_max):
        if i < len(h_fail):
            probe.observe(h_fail[i], 1.0, update_mean=True)
        if i < len(h_pass):
            probe.observe(h_pass[i], -1.0, update_mean=True)
    if not probe.ready or probe.beta is None or probe.h_mean is None:
        raise RuntimeError("Cluster probe failed to become ready")
    labels = [True] * len(h_fail) + [False] * len(h_pass)
    scores = [probe.predict(h).value for h in list(h_fail) + list(h_pass)]
    return probe.beta.copy(), probe.h_mean.copy(), _auroc_simple(labels, scores)


def compute_tangent_gradient(
    beta: np.ndarray,
    x_pre_norm: torch.Tensor,
    final_norm_mod: torch.nn.Module,
) -> torch.Tensor:
    """Pull beta back through unit-norm tangent projection and final_norm VJP in a single pass."""
    norm_params = list(final_norm_mod.parameters())
    target_device = norm_params[0].device if norm_params else x_pre_norm.device
    target_dtype = norm_params[0].dtype if norm_params else torch.float32
    with torch.enable_grad():
        x_req = x_pre_norm.detach().clone().to(device=target_device, dtype=target_dtype).requires_grad_(True)
        out = final_norm_mod(x_req.unsqueeze(0))
        h_raw = out[0] if isinstance(out, tuple) else out
        h = h_raw.reshape(-1, h_raw.shape[-1])[-1].float()
        h_norm = h.norm(p=2).clamp_min(1e-9)
        h_hat = h / h_norm
        beta_t = torch.as_tensor(beta, dtype=torch.float32, device=h.device)
        if beta_t.shape != h_hat.shape:
            raise ValueError(f"beta shape {tuple(beta_t.shape)} != norm output shape {tuple(h_hat.shape)}")
        g_norm = (beta_t - torch.dot(beta_t, h_hat) * h_hat) / h_norm
        g_res = torch.autograd.grad(outputs=h, inputs=x_req, grad_outputs=g_norm, retain_graph=False)[0]
    return g_res.detach().float()


def _extract_last_token(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        return x[0, -1, :]
    if x.ndim == 2:
        return x[-1, :]
    return x.reshape(-1)


def localize_beta_attribution(
    model: torch.nn.Module,
    tokenizer: Any,
    fail_prompts: Sequence[str],
    pass_prompts: Sequence[str],
    beta: np.ndarray,
    device: Optional[str] = None,
    top_k_heads: int = 12,
    top_k_mlps: int = 24,
    max_length: int = 512,
) -> LocalizationReport:
    """Rank attention heads and MLP neurons using exact tangent-plane beta attribution (zero transformer backprop)."""
    if not fail_prompts or not pass_prompts:
        raise ValueError("fail_prompts and pass_prompts must both be non-empty")

    comp = locate_transformer_components(model)
    layers = comp["layers"]
    final_norm = comp["final_norm"]
    num_layers = len(layers)

    if device is None:
        try:
            device_obj = next(model.parameters()).device
        except StopIteration:
            device_obj = torch.device("cpu")
    else:
        device_obj = torch.device(device)

    head_scores_by_group: Dict[str, List[np.ndarray]] = {"fail": [], "pass": []}
    mlp_scores_by_group: Dict[str, List[np.ndarray]] = {"fail": [], "pass": []}
    radial_ratios: Dict[str, List[float]] = {"fail": [], "pass": []}

    cap_x: List[torch.Tensor] = []
    cap_o: Dict[int, torch.Tensor] = {}
    cap_m: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []

    def _norm_pre_hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
        cap_x.clear()
        cap_x.append(_extract_last_token(inputs[0]).detach().float().cpu())

    handles.append(final_norm.register_forward_pre_hook(_norm_pre_hook))
    for i, spec in enumerate(layers):
        def _make_o_hook(idx: int):
            def _hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
                cap_o[idx] = _extract_last_token(inputs[0]).detach().float().cpu()
            return _hook

        def _make_m_hook(idx: int):
            def _hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
                cap_m[idx] = _extract_last_token(inputs[0]).detach().float().cpu()
            return _hook

        handles.append(spec["o_proj"].register_forward_pre_hook(_make_o_hook(i)))
        handles.append(spec["down_proj"].register_forward_pre_hook(_make_m_hook(i)))

    was_training = model.training
    model.eval()
    try:
        for grp_name, prompts in (("fail", fail_prompts), ("pass", pass_prompts)):
            for prompt in prompts:
                cap_x.clear()
                cap_o.clear()
                cap_m.clear()
                enc = tokenizer(
                    [prompt],
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                )
                if hasattr(enc, "to"):
                    enc = enc.to(device_obj)
                else:
                    enc = {k: (v.to(device_obj) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}

                with torch.inference_mode():
                    _ = model(**enc)

                if not cap_x:
                    raise RuntimeError("final_norm pre-hook failed to capture pre-norm residual state")
                x_pre = cap_x[0].clone()
                norm_p = list(final_norm.parameters())
                n_dev = norm_p[0].device if norm_p else device_obj
                n_dt = norm_p[0].dtype if norm_p else torch.float32
                g_res = compute_tangent_gradient(beta, x_pre, final_norm)
                with torch.no_grad():
                    h_out = final_norm(x_pre.to(device=n_dev, dtype=n_dt).unsqueeze(0))
                    h_vec = (h_out[0] if isinstance(h_out, tuple) else h_out).reshape(-1, x_pre.shape[-1])[-1].float()
                    h_norm = h_vec.norm(p=2).clamp_min(1e-9)
                    h_hat = h_vec / h_norm
                    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=h_hat.device)
                    g_norm = (beta_t - torch.dot(beta_t, h_hat) * h_hat) / h_norm
                    orth_leak = abs(float(torch.dot(g_norm, h_hat).item()))
                    radial_ratios[grp_name].append(orth_leak)

                max_heads = max(s["num_heads"] for s in layers)
                max_mlp = max(s["mlp_dim"] for s in layers)
                h_mat = np.zeros((num_layers, max_heads), dtype=np.float64)
                m_mat = np.zeros((num_layers, max_mlp), dtype=np.float64)

                with torch.no_grad():
                    for i, spec in enumerate(layers):
                        a_cpu = cap_o[i].clone()
                        m_cpu = cap_m[i].clone()
                        w_o = spec["o_proj"].weight.detach().float()
                        g_o = g_res.to(w_o.device)
                        p_l = g_o @ (w_o.T if spec["o_transposed"] else w_o)
                        nh, hd = spec["num_heads"], spec["head_dim"]
                        a_dev = a_cpu.to(w_o.device).view(nh, hd)
                        p_dev = p_l.view(nh, hd)
                        h_vals = (p_dev * a_dev).sum(dim=-1).cpu().numpy()
                        h_mat[i, :nh] = h_vals

                        w_d = spec["down_proj"].weight.detach().float()
                        g_d = g_res.to(w_d.device)
                        q_l = g_d @ (w_d.T if spec["down_transposed"] else w_d)
                        md = spec["mlp_dim"]
                        m_vals = (q_l * m_cpu.to(w_d.device)).cpu().numpy()
                        m_mat[i, :md] = m_vals

                head_scores_by_group[grp_name].append(h_mat)
                mlp_scores_by_group[grp_name].append(m_mat)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    hf_arr = np.stack(head_scores_by_group["fail"], axis=0)
    hp_arr = np.stack(head_scores_by_group["pass"], axis=0)
    mf_arr = np.stack(mlp_scores_by_group["fail"], axis=0)
    mp_arr = np.stack(mlp_scores_by_group["pass"], axis=0)

    head_attrs: List[ComponentAttribution] = []
    layer_head_totals: List[float] = []
    all_head_abs: List[float] = []
    for i, spec in enumerate(layers):
        l_tot = 0.0
        for h_idx in range(spec["num_heads"]):
            vf = hf_arr[:, i, h_idx]
            vp = hp_arr[:, i, h_idx]
            mf_v = float(np.mean(vf))
            mp_v = float(np.mean(vp))
            diff = mf_v - mp_v
            adiff = abs(diff)
            pooled_sd = math.sqrt(0.5 * (float(np.var(vf)) + float(np.var(vp))) + 1e-12)
            z_sc = diff / pooled_sd
            l_tot += adiff
            all_head_abs.append(adiff)
            head_attrs.append(
                ComponentAttribution(
                    kind="head",
                    layer_idx=spec["layer_idx"],
                    index=h_idx,
                    param_name=spec["o_param_name"],
                    mean_fail=mf_v,
                    mean_pass=mp_v,
                    diff=diff,
                    abs_diff=adiff,
                    z_score=z_sc,
                )
            )
        layer_head_totals.append(l_tot)

    mlp_attrs: List[ComponentAttribution] = []
    layer_mlp_totals: List[float] = []
    for i, spec in enumerate(layers):
        vf_mat = mf_arr[:, i, : spec["mlp_dim"]]
        vp_mat = mp_arr[:, i, : spec["mlp_dim"]]
        mf_vec = np.mean(vf_mat, axis=0)
        mp_vec = np.mean(vp_mat, axis=0)
        diff_vec = mf_vec - mp_vec
        adiff_vec = np.abs(diff_vec)
        layer_mlp_totals.append(float(np.sum(adiff_vec)))
        sd_vec = np.sqrt(0.5 * (np.var(vf_mat, axis=0) + np.var(vp_mat, axis=0)) + 1e-12)
        local_top = np.argsort(-adiff_vec)[: max(top_k_mlps, 8)]
        for j_idx in local_top:
            j = int(j_idx)
            mlp_attrs.append(
                ComponentAttribution(
                    kind="mlp_neuron",
                    layer_idx=spec["layer_idx"],
                    index=j,
                    param_name=spec["down_param_name"],
                    mean_fail=float(mf_vec[j]),
                    mean_pass=float(mp_vec[j]),
                    diff=float(diff_vec[j]),
                    abs_diff=float(adiff_vec[j]),
                    z_score=float(diff_vec[j] / sd_vec[j]),
                )
            )

    # Rank strongest positive +beta error contributors first (mean_fail - mean_pass)
    head_attrs.sort(key=lambda c: (c.diff, c.abs_diff), reverse=True)
    mlp_attrs.sort(key=lambda c: (c.diff, c.abs_diff), reverse=True)

    tot_h_abs = float(sum(all_head_abs))
    sorted_h_abs = sorted(all_head_abs, reverse=True)
    top5_frac = float(sum(sorted_h_abs[:5]) / tot_h_abs) if tot_h_abs > 1e-12 else 0.0
    if tot_h_abs > 1e-12 and len(all_head_abs) > 1:
        probs = np.asarray(all_head_abs, dtype=np.float64) / tot_h_abs
        probs = probs[probs > 1e-15]
        ent_norm = float(-np.sum(probs * np.log(probs)) / math.log(float(len(all_head_abs))))
    else:
        ent_norm = 0.0

    return LocalizationReport(
        n_fail=len(fail_prompts),
        n_pass=len(pass_prompts),
        num_layers=num_layers,
        hidden_dim=int(comp["hidden_dim"]),
        top5_head_abs_frac=top5_frac,
        head_entropy_norm=ent_norm,
        top_heads=head_attrs[:top_k_heads],
        top_mlps=mlp_attrs[:top_k_mlps],
        layer_head_abs_totals=layer_head_totals,
        layer_mlp_abs_totals=layer_mlp_totals,
        radial_norm_check={
            "max_tangent_orth_leak_fail": float(max(radial_ratios["fail"], default=0.0)),
            "max_tangent_orth_leak_pass": float(max(radial_ratios["pass"], default=0.0)),
        },
    )


def extract_unit_hidden_states(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    device: Optional[str] = None,
    max_length: int = 512,
) -> List[np.ndarray]:
    """Extract l2-normalized final_norm last-token hidden states for a prompt list."""
    if not prompts:
        return []
    comp = locate_transformer_components(model)
    final_norm = comp["final_norm"]
    if device is None:
        try:
            device_obj = next(model.parameters()).device
        except StopIteration:
            device_obj = torch.device("cpu")
    else:
        device_obj = torch.device(device)

    cap_h: List[torch.Tensor] = []

    def _norm_post_hook(_mod: Any, _inputs: Tuple[Any, ...], output: Any) -> None:
        h_raw = output[0] if isinstance(output, tuple) else output
        cap_h.clear()
        cap_h.append(_extract_last_token(h_raw).detach().float().cpu())

    handle = final_norm.register_forward_hook(_norm_post_hook)
    was_training = model.training
    model.eval()
    out_vecs: List[np.ndarray] = []
    try:
        for prompt in prompts:
            cap_h.clear()
            enc = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=max_length)
            if hasattr(enc, "to"):
                enc = enc.to(device_obj)
            else:
                enc = {k: (v.to(device_obj) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
            with torch.inference_mode():
                _ = model(**enc)
            if not cap_h:
                raise RuntimeError("final_norm forward hook failed to capture normalized hidden state")
            vec = cap_h[0].numpy().astype(np.float64)
            vec /= max(1e-9, float(np.linalg.norm(vec)))
            out_vecs.append(vec)
    finally:
        handle.remove()
        if was_training:
            model.train()
    return out_vecs


def compute_nullspace_rank1_direction(
    model: torch.nn.Module,
    tokenizer: Any,
    fail_prompts: Sequence[str],
    pass_prompts: Sequence[str],
    beta: np.ndarray,
    layer_idx: int,
    head_idx: int,
    device: Optional[str] = None,
    max_length: int = 512,
) -> Dict[str, Any]:
    """Build a rank-1 W_O update direction projected orthogonal to all passing head activations."""
    if not fail_prompts or not pass_prompts:
        raise ValueError("fail_prompts and pass_prompts must both be non-empty")

    comp = locate_transformer_components(model)
    final_norm = comp["final_norm"]
    spec = next((s for s in comp["layers"] if int(s["layer_idx"]) == int(layer_idx)), None)
    if spec is None:
        raise KeyError(f"Layer index {layer_idx} not found in localized layers")
    num_heads = int(spec["num_heads"])
    head_dim = int(spec["head_dim"])
    if not (0 <= head_idx < num_heads):
        raise ValueError(f"head_idx {head_idx} out of range [0, {num_heads})")

    if device is None:
        try:
            device_obj = next(model.parameters()).device
        except StopIteration:
            device_obj = torch.device("cpu")
    else:
        device_obj = torch.device(device)

    cap_x: List[torch.Tensor] = []
    cap_o: List[torch.Tensor] = []

    def _norm_pre_hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
        cap_x.clear()
        cap_x.append(_extract_last_token(inputs[0]).detach().float().cpu())

    def _o_pre_hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
        cap_o.clear()
        cap_o.append(_extract_last_token(inputs[0]).detach().float().cpu())

    h1 = final_norm.register_forward_pre_hook(_norm_pre_hook)
    h2 = spec["o_proj"].register_forward_pre_hook(_o_pre_hook)
    a_fail: List[np.ndarray] = []
    a_pass: List[np.ndarray] = []
    g_fail: List[np.ndarray] = []
    c0, c1 = head_idx * head_dim, (head_idx + 1) * head_dim

    was_training = model.training
    model.eval()
    try:
        for grp, prompts in (("fail", fail_prompts), ("pass", pass_prompts)):
            for prompt in prompts:
                cap_x.clear()
                cap_o.clear()
                enc = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=max_length)
                if hasattr(enc, "to"):
                    enc = enc.to(device_obj)
                else:
                    enc = {k: (v.to(device_obj) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
                with torch.inference_mode():
                    _ = model(**enc)
                a_slice = cap_o[0][c0:c1].numpy().astype(np.float64)
                if grp == "fail":
                    a_fail.append(a_slice)
                    g_res = compute_tangent_gradient(beta, cap_x[0].clone(), final_norm)
                    g_fail.append(g_res.cpu().numpy().astype(np.float64))
                else:
                    a_pass.append(a_slice)
    finally:
        h1.remove()
        h2.remove()
        if was_training:
            model.train()

    A_fail = np.stack(a_fail, axis=0)
    A_pass = np.stack(a_pass, axis=0)
    d_raw = np.mean(A_fail, axis=0) - np.mean(A_pass, axis=0)

    _, s_vals, vt = np.linalg.svd(A_pass, full_matrices=False)
    rank = int(np.sum(s_vals > (1e-6 * float(s_vals[0])))) if len(s_vals) and s_vals[0] > 0.0 else 0
    if rank >= head_dim:
        # Fallback to residual variance subspace when passing prompts span full head_dim
        rank = max(0, head_dim - 1)
    q_basis = vt[:rank]
    d_orth = d_raw - q_basis.T @ (q_basis @ d_raw) if rank > 0 else d_raw.copy()
    d_norm = float(np.linalg.norm(d_orth))
    if d_norm < 1e-10:
        d_orth = d_raw
        d_norm = max(1e-9, float(np.linalg.norm(d_orth)))
    v_head = d_orth / d_norm
    if float(np.mean(A_fail @ v_head)) < 0.0:
        v_head = -v_head

    v_full = np.zeros(num_heads * head_dim, dtype=np.float32)
    v_full[c0:c1] = v_head.astype(np.float32)

    g_bar = np.mean(np.stack(g_fail, axis=0), axis=0)
    u_hat = (g_bar / max(1e-9, float(np.linalg.norm(g_bar)))).astype(np.float32)

    w_o = spec["o_proj"].weight.detach().float()
    head_w = w_o[c0:c1, :] if spec["o_transposed"] else w_o[:, c0:c1]
    head_fro = float(head_w.norm(p=2).item())

    return {
        "u": u_hat,
        "v": v_full,
        "o_param_name": str(spec["o_param_name"]),
        "o_transposed": bool(spec["o_transposed"]),
        "head_fro_norm": head_fro,
        "pass_orth_leak": float(np.max(np.abs(A_pass @ v_head))),
        "fail_proj": float(np.mean(A_fail @ v_head)),
        "raw_proj_diff": float(np.linalg.norm(d_raw)),
        "orth_ratio": float(d_norm / max(1e-9, float(np.linalg.norm(d_raw)))),
        "pass_rank": int(rank),
        "head_dim": int(head_dim),
    }


def _extract_all_tokens(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        return x[0, :, :]
    if x.ndim == 2:
        return x
    return x.reshape(1, -1)


def compute_mlp_trajectory_nullspace_consolidation(
    model: torch.nn.Module,
    tokenizer: Any,
    layer_indices: Sequence[int],
    s1_fail_prompts: Sequence[str],
    s2_solved_prefixes: Sequence[str],
    pass_full_texts: Sequence[str],
    mode: str = "low_rank",
    support_size: int = 2048,
    ridge: float = 1e-2,
    gamma: float = 1.0,
    max_rel_norm: float = 0.45,
    device: Optional[str] = None,
    max_length: int = 1024,
) -> Dict[str, Any]:
    """Synthesize multi-layer mlp.down_proj rank-1 / low-rank consolidation orthogonal to all passing tokens."""
    if not layer_indices:
        raise ValueError("layer_indices must be non-empty")
    if not s1_fail_prompts or len(s1_fail_prompts) != len(s2_solved_prefixes):
        raise ValueError("s1_fail_prompts and s2_solved_prefixes must be non-empty and equal length")
    if not pass_full_texts:
        raise ValueError("pass_full_texts must be non-empty")
    if mode not in ("rank1", "low_rank"):
        raise ValueError(f"Unsupported consolidation mode '{mode}'")

    comp = locate_transformer_components(model)
    spec_by_layer = {int(s["layer_idx"]): s for s in comp["layers"]}
    target_layers = [int(l_idx) for l_idx in layer_indices]
    for l_idx in target_layers:
        if l_idx not in spec_by_layer:
            raise KeyError(f"Layer index {l_idx} not found in transformer layers")

    if device is None:
        try:
            device_obj = next(model.parameters()).device
        except StopIteration:
            device_obj = torch.device("cpu")
    else:
        device_obj = torch.device(device)

    m_pass_all: Dict[int, List[np.ndarray]] = {l: [] for l in target_layers}
    m_pass_last: Dict[int, List[np.ndarray]] = {l: [] for l in target_layers}
    m_fail_last: Dict[int, List[np.ndarray]] = {l: [] for l in target_layers}
    x_s1: Dict[int, List[np.ndarray]] = {l: [] for l in target_layers}
    x_s2: Dict[int, List[np.ndarray]] = {l: [] for l in target_layers}
    mlp_out_s1: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}

    cur_m_all: Dict[int, np.ndarray] = {}
    cur_m_out: Dict[int, torch.Tensor] = {}
    cur_x_last: Dict[int, np.ndarray] = {}
    handles: List[Any] = []

    for l_idx in target_layers:
        sp = spec_by_layer[l_idx]

        def _make_down_pre(li: int):
            def _hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
                cur_m_all[li] = _extract_all_tokens(inputs[0]).detach().float().cpu().numpy()
            return _hook

        def _make_layer_post(li: int):
            def _hook(_mod: Any, _inputs: Tuple[Any, ...], output: Any) -> None:
                h_raw = output[0] if isinstance(output, tuple) else output
                cur_x_last[li] = _extract_last_token(h_raw).detach().float().cpu().numpy()
            return _hook

        handles.append(sp["down_proj"].register_forward_pre_hook(_make_down_pre(l_idx)))
        handles.append(sp["layer_module"].register_forward_hook(_make_layer_post(l_idx)))
        if sp.get("has_post_ffn_norm", False):
            def _make_down_post(li: int):
                def _hook(_mod: Any, _inputs: Tuple[Any, ...], output: Any) -> None:
                    h_raw = output[0] if isinstance(output, tuple) else output
                    cur_m_out[li] = _extract_last_token(h_raw).detach().float().cpu()
                return _hook
            handles.append(sp["down_proj"].register_forward_hook(_make_down_post(l_idx)))

    was_training = model.training
    model.eval()
    try:
        for grp, texts in (
            ("pass", pass_full_texts),
            ("s1", s1_fail_prompts),
            ("s2", s2_solved_prefixes),
        ):
            for txt in texts:
                cur_m_all.clear()
                cur_m_out.clear()
                cur_x_last.clear()
                enc = tokenizer([txt], return_tensors="pt", truncation=True, max_length=max_length)
                if hasattr(enc, "to"):
                    enc = enc.to(device_obj)
                else:
                    enc = {k: (v.to(device_obj) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
                with torch.inference_mode():
                    _ = model(**enc)
                for l_idx in target_layers:
                    if grp == "pass":
                        arr = cur_m_all[l_idx]
                        m_pass_all[l_idx].append(arr)
                        m_pass_last[l_idx].append(arr[-1])
                    elif grp == "s1":
                        arr = cur_m_all[l_idx]
                        m_fail_last[l_idx].append(arr[-1])
                        x_s1[l_idx].append(cur_x_last[l_idx])
                        if l_idx in cur_m_out:
                            mlp_out_s1[l_idx].append(cur_m_out[l_idx])
                    else:
                        x_s2[l_idx].append(cur_x_last[l_idx])
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    ops: List[Dict[str, Any]] = []
    max_leak = 0.0
    total_pass_tokens = 0
    support_used = 0
    layer_scale = float(gamma) / float(len(target_layers))
    n_s2 = len(s1_fail_prompts)

    for l_idx in target_layers:
        sp = spec_by_layer[l_idx]
        mlp_dim = int(sp["mlp_dim"])
        down_trans = bool(sp["down_transposed"])
        down_pname = str(sp["down_param_name"])
        base_fro = float(sp["down_proj"].weight.detach().float().norm(p=2).item())

        M_pa = np.concatenate(m_pass_all[l_idx], axis=0).astype(np.float64)
        M_pl = np.stack(m_pass_last[l_idx], axis=0).astype(np.float64)
        M_fl = np.stack(m_fail_last[l_idx], axis=0).astype(np.float64)
        X1 = np.stack(x_s1[l_idx], axis=0).astype(np.float64)
        X2 = np.stack(x_s2[l_idx], axis=0).astype(np.float64)

        T_pass = int(M_pa.shape[0])
        total_pass_tokens = max(total_pass_tokens, T_pass)
        M_sup = min(mlp_dim, max(int(support_size), min(mlp_dim, min(4096, T_pass + 256))))
        support_used = max(support_used, M_sup)

        diff_scores = np.abs(np.mean(M_fl, axis=0) - np.mean(M_pl, axis=0))
        if M_sup < mlp_dim:
            S_idx = np.sort(np.argpartition(-diff_scores, M_sup)[:M_sup])
        else:
            S_idx = np.arange(mlp_dim, dtype=np.int64)

        A_sub = M_pa[:, S_idx]
        _, s_vals, vt = np.linalg.svd(A_sub, full_matrices=False)
        rank = int(np.sum(s_vals > (1e-5 * float(s_vals[0])))) if len(s_vals) and s_vals[0] > 0.0 else 0
        rank = min(rank, max(0, M_sup - min(64, max(1, M_sup // 4))))
        Q = vt[:rank]

        delta_h = X2 - X1
        if sp.get("has_post_ffn_norm", False) and mlp_out_s1[l_idx]:
            pnorm_mod = sp["layer_module"].post_feedforward_layernorm
            pnorm_params = list(pnorm_mod.parameters())
            pn_dev = pnorm_params[0].device if pnorm_params else device_obj
            pn_dt = pnorm_params[0].dtype if pnorm_params else torch.float32
            with torch.inference_mode():
                m_stack = torch.stack(mlp_out_s1[l_idx], dim=0).to(device=pn_dev, dtype=pn_dt)
                n_out = pnorm_mod(m_stack)
                n_out_t = n_out[0] if isinstance(n_out, tuple) else n_out
                raw_norm = float(m_stack.float().norm(dim=-1).mean().item())
                post_norm = float(n_out_t.float().norm(dim=-1).mean().item())
                post_ratio = raw_norm / max(1e-6, post_norm)
            delta_h = delta_h * min(10.0, max(0.1, post_ratio))

        if mode == "rank1":
            d_raw = np.mean(M_fl[:, S_idx], axis=0) - np.mean(M_pl[:, S_idx], axis=0)
            d_orth = d_raw - Q.T @ (Q @ d_raw) if rank > 0 else d_raw.copy()
            d_norm = float(np.linalg.norm(d_orth))
            if d_norm < 1e-10:
                d_orth = d_raw
                d_norm = max(1e-9, float(np.linalg.norm(d_orth)))
            v_sub = d_orth / d_norm
            f_proj = float(np.mean(M_fl[:, S_idx] @ v_sub))
            if f_proj < 0.0:
                v_sub = -v_sub
                f_proj = -f_proj

            mean_dh = np.mean(delta_h, axis=0)
            dh_norm = float(np.linalg.norm(mean_dh))
            u_hat = (mean_dh / max(1e-9, dh_norm)).astype(np.float32)
            eta = layer_scale * dh_norm / max(1e-6, f_proj)
            max_eta = float(max_rel_norm) * base_fro
            if abs(eta) > max_eta:
                eta = math.copysign(max_eta, eta)

            leak = float(np.max(np.abs(A_sub @ v_sub))) if T_pass > 0 else 0.0
            max_leak = max(max_leak, leak)

            v_full = np.zeros(mlp_dim, dtype=np.float32)
            v_full[S_idx] = v_sub.astype(np.float32)
            u_op, v_op = (v_full, u_hat) if down_trans else (u_hat, v_full)
            ops.append({
                "op": "rank1_update",
                "param_name": down_pname,
                "u": u_op.tolist(),
                "v": v_op.tolist(),
                "eta": float(eta),
            })
        else:
            M_f_sub = M_fl[:, S_idx]
            K_orth = M_f_sub - (M_f_sub @ Q.T) @ Q if rank > 0 else M_f_sub.copy()
            G = K_orth @ K_orth.T
            lam = float(ridge) * max(1e-6, float(np.trace(G)) / max(1, n_s2))
            W_coeff = np.linalg.solve(G + lam * np.eye(n_s2, dtype=np.float64), layer_scale * delta_h)

            # Exact Frobenius norm ||W_coeff^T @ K_orth||_F = sqrt(trace((W_coeff @ W_coeff^T) (K_orth @ K_orth^T)))
            gram_w = W_coeff @ W_coeff.T
            gram_k = K_orth @ K_orth.T
            frob_sq = max(0.0, float(np.sum(gram_w * gram_k)))
            frob = math.sqrt(frob_sq)
            max_frob = float(max_rel_norm) * base_fro
            if frob > max_frob and frob > 1e-12:
                W_coeff = W_coeff * (max_frob / frob)

            for i_s in range(n_s2):
                k_row = K_orth[i_s]
                kn = float(np.linalg.norm(k_row))
                if kn < 1e-12:
                    continue
                k_unit = k_row / kn
                leak = float(np.max(np.abs(A_sub @ k_unit))) if T_pass > 0 else 0.0
                max_leak = max(max_leak, leak)

                v_full = np.zeros(mlp_dim, dtype=np.float32)
                v_full[S_idx] = k_row.astype(np.float32)
                u_vec = W_coeff[i_s].astype(np.float32)
                u_op, v_op = (v_full, u_vec) if down_trans else (u_vec, v_full)
                ops.append({
                    "op": "rank1_update",
                    "param_name": down_pname,
                    "u": u_op.tolist(),
                    "v": v_op.tolist(),
                    "eta": 1.0,
                })

    return {
        "ops": ops,
        "layer_indices": target_layers,
        "mode": mode,
        "n_s2": n_s2,
        "n_pass_tokens": total_pass_tokens,
        "support_size": support_used,
        "max_pass_orth_leak": float(max_leak),
    }
