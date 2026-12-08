from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class WeightOp:
    op: str  # "scale_head" | "scale_mlp_neuron" | "rank1_update" | "sparse_delta"
    param_name: str
    head_idx: Optional[int] = None
    num_heads: Optional[int] = None
    head_dim: Optional[int] = None
    neuron_indices: Optional[List[int]] = None
    scale: Optional[float] = None
    u: Optional[List[float]] = None
    v: Optional[List[float]] = None
    eta: Optional[float] = None
    indices: Optional[List[Any]] = None
    values: Optional[List[float]] = None
    transposed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"op": self.op, "param_name": self.param_name}
        if self.transposed:
            out["transposed"] = True
        for k in ("head_idx", "num_heads", "head_dim", "neuron_indices", "scale", "u", "v", "eta", "indices", "values"):
            val = getattr(self, k)
            if val is not None:
                out[k] = val
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WeightOp":
        return cls(
            op=str(data["op"]),
            param_name=str(data["param_name"]),
            head_idx=data.get("head_idx"),
            num_heads=data.get("num_heads"),
            head_dim=data.get("head_dim"),
            neuron_indices=(list(data["neuron_indices"]) if data.get("neuron_indices") is not None else None),
            scale=(float(data["scale"]) if data.get("scale") is not None else None),
            u=(list(data["u"]) if data.get("u") is not None else None),
            v=(list(data["v"]) if data.get("v") is not None else None),
            eta=(float(data["eta"]) if data.get("eta") is not None else None),
            indices=(list(data["indices"]) if data.get("indices") is not None else None),
            values=(list(data["values"]) if data.get("values") is not None else None),
            transposed=bool(data.get("transposed", False)),
        )


@dataclass
class WeightPatchSpec:
    description: str
    ops: List[WeightOp]
    dossier_ids: List[str] = field(default_factory=list)
    max_param_frac: float = 0.01
    max_rel_norm: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "description": self.description,
            "dossier_ids": list(self.dossier_ids),
            "ops": [op.to_dict() for op in self.ops],
            "max_param_frac": float(self.max_param_frac),
            "max_rel_norm": float(self.max_rel_norm),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WeightPatchSpec":
        return cls(
            description=str(data.get("description", "")),
            dossier_ids=[str(x) for x in data.get("dossier_ids", [])],
            ops=[WeightOp.from_dict(x) for x in data.get("ops", [])],
            max_param_frac=float(data.get("max_param_frac", 0.01)),
            max_rel_norm=float(data.get("max_rel_norm", 0.25)),
        )

    def patch_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class GateDecision:
    accepted: bool
    reason: str
    patch_hash: str
    fail_acc_before: float
    fail_acc_after: float
    reg_acc_before: float
    reg_acc_after: float
    loop_rate_before: float
    loop_rate_after: float
    modified_param_frac: float
    max_rel_norm: float
    per_task_results: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "reason": self.reason,
            "patch_hash": self.patch_hash,
            "fail_acc_before": float(self.fail_acc_before),
            "fail_acc_after": float(self.fail_acc_after),
            "reg_acc_before": float(self.reg_acc_before),
            "reg_acc_after": float(self.reg_acc_after),
            "loop_rate_before": float(self.loop_rate_before),
            "loop_rate_after": float(self.loop_rate_after),
            "modified_param_frac": float(self.modified_param_frac),
            "max_rel_norm": float(self.max_rel_norm),
            "per_task_results": dict(self.per_task_results),
        }


@dataclass
class WeightCommitRecord:
    commit_id: str
    parent_commit_id: str
    timestamp: str
    patch_hash: str
    description: str
    dossier_ids: List[str]
    modified_param_frac: float
    gate_decision: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "parent_commit_id": self.parent_commit_id,
            "timestamp": self.timestamp,
            "patch_hash": self.patch_hash,
            "description": self.description,
            "dossier_ids": list(self.dossier_ids),
            "modified_param_frac": float(self.modified_param_frac),
            "gate_decision": dict(self.gate_decision),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WeightCommitRecord":
        return cls(
            commit_id=str(data["commit_id"]),
            parent_commit_id=str(data["parent_commit_id"]),
            timestamp=str(data["timestamp"]),
            patch_hash=str(data["patch_hash"]),
            description=str(data.get("description", "")),
            dossier_ids=[str(x) for x in data.get("dossier_ids", [])],
            modified_param_frac=float(data.get("modified_param_frac", 0.0)),
            gate_decision=dict(data.get("gate_decision", {})),
        )


class WeightSpaceKernel:
    """In-memory and on-disk versioned sparse weight editor with fail-closed causal gating."""

    def __init__(
        self,
        model: torch.nn.Module,
        store_dir: str = "./workspace/wsp_commits",
        max_param_frac: float = 0.01,
        max_rel_norm: float = 0.25,
    ) -> None:
        self.model = model
        self.store_dir = os.path.abspath(store_dir)
        os.makedirs(self.store_dir, exist_ok=True)
        self.max_param_frac = float(max_param_frac)
        self.max_rel_norm = float(max_rel_norm)

        self.active_commit_id: str = "base"
        self.commits: Dict[str, WeightCommitRecord] = {}
        self.commit_order: List[str] = ["base"]
        self._commit_deltas: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
        self._base_snapshots: Dict[str, torch.Tensor] = {}

        self._staged_spec: Optional[WeightPatchSpec] = None
        self._staged_backup: Dict[str, torch.Tensor] = {}
        self._staged_deltas: Dict[str, Dict[str, np.ndarray]] = {}
        self._staged_stats: Dict[str, Any] = {}
        self._verified_gate: Optional[GateDecision] = None
        self._load_store_commits()

    @staticmethod
    def _commit_seq(commit_id: str) -> int:
        parts = commit_id.split("-")
        if len(parts) >= 2 and parts[0] == "wsp":
            try:
                return int(parts[1])
            except ValueError:
                return 0
        return 0

    def _load_store_commits(self) -> None:
        loaded: List[WeightCommitRecord] = []
        for fname in sorted(os.listdir(self.store_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(self.store_dir, fname)
            if not os.path.isfile(fpath):
                continue
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            rec = WeightCommitRecord.from_dict(data)
            npz_path = os.path.join(self.store_dir, f"{rec.commit_id}.npz")
            if os.path.isfile(npz_path):
                loaded.append(rec)
        loaded.sort(key=lambda r: (self._commit_seq(r.commit_id), r.timestamp, r.commit_id))
        for rec in loaded:
            self.commits[rec.commit_id] = rec
            if rec.commit_id not in self.commit_order:
                self.commit_order.append(rec.commit_id)

    def _next_commit_seq(self) -> int:
        max_seq = max((self._commit_seq(cid) for cid in self.commits), default=0)
        return max_seq + 1

    @property
    def has_staged(self) -> bool:
        return self._staged_spec is not None

    def total_params(self) -> int:
        return sum(int(p.numel()) for p in self.model.parameters())

    def _param_map(self) -> Dict[str, torch.nn.Parameter]:
        return dict(self.model.named_parameters())

    def list_modules(self, pattern: str = "") -> List[Dict[str, Any]]:
        pat = pattern.lower().strip()
        out: List[Dict[str, Any]] = []
        for name, p in self.model.named_parameters():
            if pat and pat not in name.lower():
                continue
            out.append({"name": name, "shape": list(p.shape), "numel": int(p.numel()), "dtype": str(p.dtype)})
        return out

    def inspect_tensor_stats(self, param_name: str) -> Dict[str, Any]:
        params = self._param_map()
        if param_name not in params:
            raise KeyError(f"Unknown parameter '{param_name}'")
        p = params[param_name].detach().float()
        return {
            "param_name": param_name,
            "shape": list(p.shape),
            "numel": int(p.numel()),
            "l2_norm": float(p.norm(p=2).item()),
            "abs_max": float(p.abs().max().item()),
            "mean": float(p.mean().item()),
            "std": float(p.std(unbiased=False).item()) if p.numel() > 1 else 0.0,
        }

    def inspect_head_slice(self, param_name: str, head_idx: int, num_heads: int, head_dim: int, transposed: bool = False) -> Dict[str, Any]:
        params = self._param_map()
        if param_name not in params:
            raise KeyError(f"Unknown parameter '{param_name}'")
        w = params[param_name].detach().float()
        c0, c1 = head_idx * head_dim, (head_idx + 1) * head_dim
        sl = w[c0:c1, :] if transposed else w[:, c0:c1]
        return {
            "param_name": param_name,
            "head_idx": int(head_idx),
            "slice_shape": list(sl.shape),
            "l2_norm": float(sl.norm(p=2).item()),
            "abs_max": float(sl.abs().max().item()),
        }

    def inspect_mlp_neuron(self, param_name: str, neuron_idx: int, transposed: bool = False) -> Dict[str, Any]:
        params = self._param_map()
        if param_name not in params:
            raise KeyError(f"Unknown parameter '{param_name}'")
        w = params[param_name].detach().float()
        col = w[neuron_idx, :] if transposed else w[:, neuron_idx]
        return {
            "param_name": param_name,
            "neuron_idx": int(neuron_idx),
            "l2_norm": float(col.norm(p=2).item()),
            "abs_max": float(col.abs().max().item()),
        }

    def _op_delta(self, op: WeightOp, param: torch.Tensor) -> torch.Tensor:
        w = param.detach().float().cpu()
        delta = torch.zeros_like(w)
        if op.op == "scale_head":
            if op.head_idx is None or op.num_heads is None or op.head_dim is None or op.scale is None:
                raise ValueError("scale_head requires head_idx, num_heads, head_dim, scale")
            if w.ndim != 2:
                raise ValueError(f"scale_head expects 2D weight, got {tuple(w.shape)}")
            c0, c1 = int(op.head_idx) * int(op.head_dim), (int(op.head_idx) + 1) * int(op.head_dim)
            factor = float(op.scale) - 1.0
            if op.transposed:
                delta[c0:c1, :] = factor * w[c0:c1, :]
            else:
                delta[:, c0:c1] = factor * w[:, c0:c1]
        elif op.op == "scale_mlp_neuron":
            if not op.neuron_indices or op.scale is None:
                raise ValueError("scale_mlp_neuron requires non-empty neuron_indices and scale")
            if w.ndim != 2:
                raise ValueError(f"scale_mlp_neuron expects 2D weight, got {tuple(w.shape)}")
            factor = float(op.scale) - 1.0
            idx = torch.as_tensor(op.neuron_indices, dtype=torch.long)
            if op.transposed:
                delta[idx, :] = factor * w[idx, :]
            else:
                delta[:, idx] = factor * w[:, idx]
        elif op.op == "rank1_update":
            if op.u is None or op.v is None:
                raise ValueError("rank1_update requires u and v")
            if w.ndim != 2:
                raise ValueError(f"rank1_update expects 2D weight, got {tuple(w.shape)}")
            u_t = torch.as_tensor(op.u, dtype=torch.float32)
            v_t = torch.as_tensor(op.v, dtype=torch.float32)
            eta = 1.0 if op.eta is None else float(op.eta)
            outer = eta * torch.outer(u_t, v_t)
            if outer.shape != w.shape:
                raise ValueError(f"rank1_update outer shape {tuple(outer.shape)} != weight shape {tuple(w.shape)}")
            delta = outer
        elif op.op == "sparse_delta":
            if op.indices is None or op.values is None or len(op.indices) != len(op.values):
                raise ValueError("sparse_delta requires matched indices and values")
            flat = delta.reshape(-1)
            vals = torch.as_tensor(op.values, dtype=torch.float32)
            if op.indices and isinstance(op.indices[0], (list, tuple)):
                for coord, val in zip(op.indices, vals):
                    delta[tuple(int(c) for c in coord)] += float(val)
            else:
                idx = torch.as_tensor(op.indices, dtype=torch.long)
                flat[idx] += vals
        else:
            raise ValueError(f"Unsupported WeightOp '{op.op}'")

        if not torch.all(torch.isfinite(delta)):
            raise ValueError(f"Non-finite weight delta produced for '{op.param_name}'")
        return delta

    def stage_patch(self, spec: WeightPatchSpec) -> Dict[str, Any]:
        if self._staged_spec is not None:
            raise RuntimeError("A patch is already staged; rollback_staged() or commit_staged() first.")
        if not spec.ops:
            raise ValueError("WeightPatchSpec must contain at least one WeightOp.")

        params = self._param_map()
        deltas_by_param: Dict[str, torch.Tensor] = {}
        for op in spec.ops:
            if op.param_name not in params:
                raise KeyError(f"Unknown parameter '{op.param_name}'")
            d_t = self._op_delta(op, params[op.param_name])
            deltas_by_param[op.param_name] = deltas_by_param.get(op.param_name, torch.zeros_like(d_t)) + d_t

        total_p = max(1, self.total_params())
        mod_count = 0
        max_rel = 0.0
        for name, d_t in deltas_by_param.items():
            if not torch.all(torch.isfinite(d_t)):
                raise ValueError(f"Non-finite accumulated delta for '{name}'")
            nz = int((d_t != 0).sum().item())
            mod_count += nz
            base_norm = float(params[name].detach().float().norm(p=2).item())
            d_norm = float(d_t.norm(p=2).item())
            rel = d_norm / max(1e-9, base_norm)
            max_rel = max(max_rel, rel)

        mod_frac = float(mod_count) / float(total_p)
        eff_max_frac = min(self.max_param_frac, float(spec.max_param_frac))
        eff_max_rel = min(self.max_rel_norm, float(spec.max_rel_norm))
        if mod_frac > eff_max_frac:
            raise ValueError(f"Patch modifies {mod_frac:.5f} of model params (> max_param_frac={eff_max_frac:.5f})")
        if max_rel > eff_max_rel:
            raise ValueError(f"Patch relative Frobenius norm {max_rel:.5f} > max_rel_norm={eff_max_rel:.5f}")

        backup: Dict[str, torch.Tensor] = {}
        sparse_deltas: Dict[str, Dict[str, np.ndarray]] = {}
        with torch.no_grad():
            for name, d_t in deltas_by_param.items():
                p = params[name]
                if name not in self._base_snapshots:
                    self._base_snapshots[name] = p.detach().clone()
                backup[name] = p.detach().clone()
                flat_d = d_t.reshape(-1)
                nz_idx = torch.nonzero(flat_d != 0, as_tuple=False).reshape(-1)
                sparse_deltas[name] = {
                    "indices": nz_idx.cpu().numpy().astype(np.int64),
                    "values": flat_d[nz_idx].cpu().numpy().astype(np.float32),
                }
                updated = (p.detach().float() + d_t.to(device=p.device)).to(dtype=p.dtype)
                p.copy_(updated)

        self._staged_spec = spec
        self._staged_backup = backup
        self._staged_deltas = sparse_deltas
        self._verified_gate = None
        self._staged_stats = {
            "patch_hash": spec.patch_hash(),
            "modified_params": mod_count,
            "total_params": total_p,
            "modified_param_frac": mod_frac,
            "max_rel_norm": max_rel,
            "modified_tensors": sorted(deltas_by_param.keys()),
        }
        return dict(self._staged_stats)

    def rollback_staged(self) -> bool:
        if self._staged_spec is None:
            return False
        params = self._param_map()
        with torch.no_grad():
            for name, snap in self._staged_backup.items():
                if name in params:
                    params[name].copy_(snap.to(device=params[name].device, dtype=params[name].dtype))
        self._staged_spec = None
        self._staged_backup = {}
        self._staged_deltas = {}
        self._staged_stats = {}
        self._verified_gate = None
        return True

    def _swap_staged_and_backup(self) -> None:
        if self._staged_spec is None:
            raise RuntimeError("No staged patch to swap")
        params = self._param_map()
        with torch.no_grad():
            for name, saved in list(self._staged_backup.items()):
                p = params[name]
                cur = p.detach().clone()
                p.copy_(saved.to(device=p.device, dtype=p.dtype))
                self._staged_backup[name] = cur

    def record_gate_decision(self, decision: GateDecision) -> None:
        if self._staged_spec is None:
            raise RuntimeError("Cannot record gate decision without a staged patch")
        if decision.patch_hash != self._staged_spec.patch_hash():
            raise ValueError("Gate decision patch_hash does not match staged patch")
        self._verified_gate = decision

    def commit_staged(self) -> WeightCommitRecord:
        if self._staged_spec is None:
            raise RuntimeError("Commit refused: no patch is staged.")
        p_hash = self._staged_spec.patch_hash()
        if (
            self._verified_gate is None
            or not self._verified_gate.accepted
            or self._verified_gate.patch_hash != p_hash
        ):
            raise RuntimeError("Fail-closed commit refused: staged patch lacks an accepted CausalCommitGate decision.")

        commit_id = f"wsp-{self._next_commit_seq():04d}-{p_hash[:8]}"
        rec = WeightCommitRecord(
            commit_id=commit_id,
            parent_commit_id=self.active_commit_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            patch_hash=p_hash,
            description=self._staged_spec.description,
            dossier_ids=list(self._staged_spec.dossier_ids),
            modified_param_frac=float(self._staged_stats.get("modified_param_frac", 0.0)),
            gate_decision=self._verified_gate.to_dict(),
        )

        meta_path = os.path.join(self.store_dir, f"{commit_id}.json")
        npz_path = os.path.join(self.store_dir, f"{commit_id}.npz")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(rec.to_dict(), f, indent=2)

        npz_payload: Dict[str, np.ndarray] = {}
        for idx_t, (p_name, d_info) in enumerate(self._staged_deltas.items()):
            npz_payload[f"name__{idx_t}"] = np.asarray(p_name)
            npz_payload[f"indices__{idx_t}"] = d_info["indices"]
            npz_payload[f"values__{idx_t}"] = d_info["values"]
        np.savez_compressed(npz_path, **npz_payload)

        self.commits[commit_id] = rec
        self._commit_deltas[commit_id] = {
            k: {"indices": v["indices"].copy(), "values": v["values"].copy()}
            for k, v in self._staged_deltas.items()
        }
        self.commit_order.append(commit_id)
        self.active_commit_id = commit_id

        self._staged_spec = None
        self._staged_backup = {}
        self._staged_deltas = {}
        self._staged_stats = {}
        self._verified_gate = None
        return rec

    def _lineage(self, commit_id: str) -> List[str]:
        if commit_id == "base":
            return []
        chain: List[str] = []
        cur = commit_id
        seen = set()
        while cur != "base":
            if cur in seen:
                raise RuntimeError(f"Cycle detected in weight commit history at '{cur}'")
            seen.add(cur)
            if cur not in self.commits:
                raise KeyError(f"Unknown commit_id '{cur}'")
            chain.append(cur)
            cur = self.commits[cur].parent_commit_id
        chain.reverse()
        return chain

    def _apply_sparse_delta(self, deltas: Dict[str, Dict[str, np.ndarray]], sign: float = 1.0) -> None:
        params = self._param_map()
        with torch.no_grad():
            for p_name, d_info in deltas.items():
                p = params[p_name]
                w_flat = p.detach().float().reshape(-1).clone()
                idx = torch.as_tensor(d_info["indices"], dtype=torch.long, device=w_flat.device)
                vals = float(sign) * torch.as_tensor(d_info["values"], dtype=torch.float32, device=w_flat.device)
                w_flat[idx] += vals
                p.copy_(w_flat.reshape(p.shape).to(dtype=p.dtype))

    def checkout(self, target_commit_id: str) -> str:
        if target_commit_id != "base" and target_commit_id not in self.commits:
            raise KeyError(f"Unknown commit_id '{target_commit_id}'")
        if self._staged_spec is not None:
            self.rollback_staged()

        # Restore exact native base snapshots for bit-for-bit reversibility, then replay target lineage
        params = self._param_map()
        with torch.no_grad():
            for name, base_t in self._base_snapshots.items():
                if name in params:
                    params[name].copy_(base_t.to(device=params[name].device, dtype=params[name].dtype))

        for cid in self._lineage(target_commit_id):
            deltas = self._commit_deltas.get(cid)
            if deltas is None:
                npz_path = os.path.join(self.store_dir, f"{cid}.npz")
                loaded = np.load(npz_path, allow_pickle=False)
                deltas = {}
                t_idx = 0
                while f"name__{t_idx}" in loaded:
                    p_name = str(loaded[f"name__{t_idx}"].item())
                    deltas[p_name] = {
                        "indices": loaded[f"indices__{t_idx}"],
                        "values": loaded[f"values__{t_idx}"],
                    }
                    t_idx += 1
                self._commit_deltas[cid] = deltas
            for p_name in deltas:
                if p_name not in self._base_snapshots and p_name in params:
                    self._base_snapshots[p_name] = params[p_name].detach().clone()
            self._apply_sparse_delta(deltas, sign=1.0)

        self.active_commit_id = target_commit_id
        return self.active_commit_id


class CausalCommitGate:
    """Anti-Goodhart acceptance gate using strictly external verifiers and zero-regression checks."""

    def __init__(self, loop_threshold: float = 0.70) -> None:
        self.loop_threshold = float(loop_threshold)
        self._baseline_cache: Dict[Tuple[str, Tuple[str, ...], Tuple[str, ...]], Tuple[float, float, Dict[str, Dict[str, Any]], float, Dict[str, Dict[str, Any]]]] = {}

    @staticmethod
    def _task_names(tasks: Sequence[Any]) -> Tuple[str, ...]:
        return tuple(
            str(getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else f"task_{idx}"))
            for idx, t in enumerate(tasks)
        )

    def _run_suite(
        self,
        eval_fn: Callable[[Any], Tuple[bool, float]],
        tasks: Sequence[Any],
    ) -> Tuple[float, float, Dict[str, Dict[str, Any]]]:
        if not tasks:
            return 1.0, 0.0, {}
        per_task: Dict[str, Dict[str, Any]] = {}
        solved_n = 0
        loop_n = 0
        for idx, t in enumerate(tasks):
            t_name = str(getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else f"task_{idx}"))
            solved, rep_ratio = eval_fn(t)
            is_solved = bool(solved)
            rep = float(rep_ratio)
            is_loop = rep >= self.loop_threshold
            solved_n += int(is_solved)
            loop_n += int(is_loop)
            per_task[t_name] = {"solved": is_solved, "rep_ratio": rep, "loop": is_loop}
        n = float(len(tasks))
        return solved_n / n, loop_n / n, per_task

    def evaluate_staged_patch(
        self,
        kernel: WeightSpaceKernel,
        eval_fn: Callable[[Any], Tuple[bool, float]],
        failure_tasks: Sequence[Any],
        regression_tasks: Sequence[Any],
        min_fail_gain: float = 0.0,
        max_regression_drop: float = 0.0,
        require_improvement: bool = True,
        auto_rollback_on_reject: bool = True,
    ) -> GateDecision:
        if not kernel.has_staged or kernel._staged_spec is None:
            raise RuntimeError("CausalCommitGate requires a staged patch in WeightSpaceKernel.")

        p_hash = kernel._staged_spec.patch_hash()
        stats = dict(kernel._staged_stats)

        # Measure staged weights first (currently active on kernel)
        fail_after, loop_after, fail_after_det = self._run_suite(eval_fn, failure_tasks)
        reg_after, _, reg_after_det = self._run_suite(eval_fn, regression_tasks)

        # Reuse cached baseline for (active_commit_id, fail_names, reg_names) when available
        cache_key = (kernel.active_commit_id, self._task_names(failure_tasks), self._task_names(regression_tasks))
        cached_base = self._baseline_cache.get(cache_key)
        if cached_base is not None:
            fail_before, loop_before, fail_before_det, reg_before, reg_before_det = cached_base
        else:
            # Temporarily toggle back to base weights to measure exact matched pre-edit baseline
            kernel._swap_staged_and_backup()
            try:
                fail_before, loop_before, fail_before_det = self._run_suite(eval_fn, failure_tasks)
                reg_before, _, reg_before_det = self._run_suite(eval_fn, regression_tasks)
            finally:
                kernel._swap_staged_and_backup()
            self._baseline_cache[cache_key] = (fail_before, loop_before, fail_before_det, reg_before, reg_before_det)

        reg_ok = (reg_after >= reg_before - float(max_regression_drop) - 1e-12)
        fail_gain = fail_after - fail_before
        loop_drop = loop_before - loop_after
        if not reg_ok:
            accepted = False
            reason = (
                f"Rejected: passing-control regression dropped "
                f"({reg_before:.3f} -> {reg_after:.3f}, max_drop={max_regression_drop:.3f})"
            )
        elif fail_gain < float(min_fail_gain) - 1e-12:
            accepted = False
            reason = (
                f"Rejected: failure recovery gain {fail_gain:+.3f} < min_fail_gain {min_fail_gain:.3f}"
            )
        elif require_improvement and not (fail_gain > 1e-9 or loop_drop > 0.05):
            accepted = False
            reason = (
                f"Rejected: no external recovery or loop reduction "
                f"(fail {fail_before:.3f}->{fail_after:.3f}, loop {loop_before:.3f}->{loop_after:.3f})"
            )
        else:
            accepted = True
            reason = (
                f"Accepted: fail {fail_before:.3f}->{fail_after:.3f}, "
                f"loop {loop_before:.3f}->{loop_after:.3f}, reg {reg_before:.3f}->{reg_after:.3f}"
            )

        decision = GateDecision(
            accepted=accepted,
            reason=reason,
            patch_hash=p_hash,
            fail_acc_before=fail_before,
            fail_acc_after=fail_after,
            reg_acc_before=reg_before,
            reg_acc_after=reg_after,
            loop_rate_before=loop_before,
            loop_rate_after=loop_after,
            modified_param_frac=float(stats.get("modified_param_frac", 0.0)),
            max_rel_norm=float(stats.get("max_rel_norm", 0.0)),
            per_task_results={
                "fail_before": fail_before_det,
                "fail_after": fail_after_det,
                "reg_before": reg_before_det,
                "reg_after": reg_after_det,
            },
        )
        kernel.record_gate_decision(decision)
        if not accepted and auto_rollback_on_reject:
            kernel.rollback_staged()
        return decision
