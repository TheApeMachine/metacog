from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import numpy as np


@dataclass
class ResonanceConfig:
    max_inference_steps: int
    min_inference_steps: int
    lr_state: float
    early_stop_tol: float
    early_stop_patience: int
    monotone_state_steps: bool
    line_search_halvings: int
    lr_generative: float
    lr_temporal: float
    lr_recognition: float
    temporal_weight: float
    top_down_init_mix: float
    temporal_norm_max: float
    use_precision: bool
    precision_beta: float
    precision_min: float
    precision_max: float
    precision_eps: float
    latent_decay: float
    sparsity: float
    weight_decay: float
    grad_clip: float
    state_clip: float

    def adopt_pace(self, pace: "ResonanceConfig") -> None:
        self.lr_state = pace.lr_state
        self.lr_generative = pace.lr_generative
        self.lr_temporal = pace.lr_temporal
        self.lr_recognition = pace.lr_recognition
        self.precision_beta = pace.precision_beta
        self.latent_decay = pace.latent_decay
        self.sparsity = pace.sparsity
        self.weight_decay = pace.weight_decay
        self.grad_clip = pace.grad_clip


def adaptive_resonance_config(alpha: float, arch: List[int]) -> ResonanceConfig:
    depth = len(arch)
    depth_f = float(depth)
    return ResonanceConfig(
        max_inference_steps=depth * 8, min_inference_steps=depth * 2, lr_state=alpha * 10.0,
        early_stop_tol=1e-5, early_stop_patience=max(1, math.ceil(math.sqrt(depth_f))),
        monotone_state_steps=True, line_search_halvings=3,
        lr_generative=alpha * 1.0, lr_temporal=alpha * 2.0, lr_recognition=alpha * 0.6,
        temporal_weight=alpha / (alpha + 1.0 / depth_f), top_down_init_mix=(depth_f - 1.0) / depth_f,
        temporal_norm_max=1.0 - 1.0 / depth_f, use_precision=True, precision_beta=alpha,
        precision_min=0.10, precision_max=5.0, precision_eps=1e-4,
        latent_decay=alpha * 1e-1, sparsity=alpha * 1e-2, weight_decay=alpha * 1e-3,
        grad_clip=alpha * depth_f, state_clip=depth_f,
    )


class ResonanceManifold:
    def __init__(self, arch: List[int], num_actions: int, action_dim: int, alpha: float = 0.03, seed: int = 42) -> None:
        if len(arch) < 2:
            raise ValueError("arch must contain at least input and one latent layer")
        self.arch = list(arch)
        self.num_links = len(arch) - 1
        self.num_actions = num_actions
        self.action_dim = action_dim
        self.cfg = adaptive_resonance_config(alpha, arch)
        rng = np.random.default_rng(seed)
        self.W, self.R, self.error_var, self.precision = [], [], [], []
        for l in range(self.num_links):
            rows, cols = arch[l], arch[l + 1]
            scale = math.sqrt(2.0 / (rows + cols))
            self.W.append(rng.normal(0.0, scale, size=(rows, cols)))
            self.R.append(rng.normal(0.0, scale, size=(cols, rows)))
            self.error_var.append(np.ones(rows, dtype=np.float64))
            self.precision.append(np.ones(rows, dtype=np.float64))
        top_dim = arch[-1]
        scale_a = math.sqrt(1.0 / top_dim) * 0.30
        self.A = np.array([0.35 * np.eye(top_dim) + rng.normal(0.0, scale_a, size=(top_dim, top_dim)) for _ in range(num_actions)])
        self.B = rng.normal(0.0, math.sqrt(1.0 / (top_dim + action_dim)), size=(top_dim, action_dim))
        for a in range(num_actions):
            self._project_temporal_norm(a)
        self.z = [np.zeros(d, dtype=np.float64) for d in arch]
        self.prev_top: Optional[np.ndarray] = None
        self.temporal_prior = np.zeros(top_dim, dtype=np.float64)
        self.temporal_prior_ready = False
        self.temporal_var = np.ones(top_dim, dtype=np.float64)
        self.temporal_precision = np.ones(top_dim, dtype=np.float64)
        self.last_inference_steps = 0

    def reset_state(self, reset_precision: bool = False) -> None:
        for layer in self.z:
            layer.fill(0.0)
        self.prev_top = None
        self.temporal_prior.fill(0.0)
        self.temporal_prior_ready = False
        if reset_precision:
            for l in range(self.num_links):
                self.error_var[l].fill(1.0)
                self.precision[l].fill(1.0)
            self.temporal_var.fill(1.0)
            self.temporal_precision.fill(1.0)

    def set_alpha(self, alpha: float) -> None:
        self.cfg.adopt_pace(adaptive_resonance_config(float(np.clip(alpha, 1e-4, 1.0)), self.arch))

    def predict_next_top(self, z_top: np.ndarray, action_idx: int, action_vec: np.ndarray) -> np.ndarray:
        return np.tanh(self.A[action_idx] @ z_top + self.B @ action_vec)

    def laplace_state_ig(self, z_top_candidate: np.ndarray) -> float:
        acts: List[np.ndarray] = [np.empty(0)] * len(self.arch)
        acts[-1] = z_top_candidate
        for l in range(self.num_links - 1, -1, -1):
            acts[l] = np.tanh(self.W[l] @ acts[l + 1])
        J = np.eye(self.arch[-1], dtype=np.float64)
        for l in range(self.num_links - 1, -1, -1):
            J = ((1.0 - acts[l] ** 2)[:, None] * self.W[l]) @ J
        p_prior = np.maximum(1e-6, self.cfg.temporal_weight * self.temporal_precision + self.cfg.latent_decay)
        obs_info = J.T @ (self.precision[0][:, None] * J)
        sign, logdet = np.linalg.slogdet(np.eye(self.arch[-1]) + (obs_info / p_prior[:, None]))
        return float(max(0.0, 0.5 * logdet)) if (sign > 0 and math.isfinite(logdet)) else 0.0

    def realized_state_kl(self) -> float:
        if not self.temporal_prior_ready:
            return 0.0
        diff = self.z[-1] - self.temporal_prior
        return float(0.5 * np.dot(self.temporal_precision * diff, diff))

    def _predict_adjacent_layers(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        preds, errs = [], []
        for l in range(self.num_links):
            p = np.tanh(self.W[l] @ self.z[l + 1])
            preds.append(p)
            errs.append(self.z[l] - p)
        return preds, errs

    def _initialize_latents(self, x: np.ndarray, prev_action_idx: Optional[int], prev_action_vec: Optional[np.ndarray]) -> None:
        bu: List[np.ndarray] = [x.copy()]
        for l in range(self.num_links):
            bu.append(np.tanh(self.R[l] @ bu[l]))
        self.z[0] = x.copy()
        if self.prev_top is None or prev_action_idx is None or prev_action_vec is None:
            self.temporal_prior_ready = False
            for l in range(1, len(self.z)):
                self.z[l] = bu[l].copy()
            return
        self.temporal_prior = self.predict_next_top(self.prev_top, prev_action_idx, prev_action_vec)
        self.temporal_prior_ready = True
        td: List[Optional[np.ndarray]] = [None] * len(self.z)
        td[-1] = self.temporal_prior.copy()
        for l in range(self.num_links - 1, 0, -1):
            td[l] = np.tanh(self.W[l] @ td[l + 1])  # type: ignore[arg-type]
        mix = self.cfg.top_down_init_mix
        for l in range(1, len(self.z)):
            self.z[l] = np.clip(mix * td[l] + (1.0 - mix) * bu[l], -self.cfg.state_clip, self.cfg.state_clip)  # type: ignore[operator]

    def generative_prediction_energy(self) -> float:
        _, errs = self._predict_adjacent_layers()
        return sum(0.5 * float(np.dot(self.precision[l] * e, e) if self.cfg.use_precision else np.dot(e, e)) for l, e in enumerate(errs))

    def prediction_energy(self) -> float:
        energy = self.generative_prediction_energy()
        if self.temporal_prior_ready:
            t_err = self.z[-1] - self.temporal_prior
            t_val = float(np.dot(self.temporal_precision * t_err, t_err) if self.cfg.use_precision else np.dot(t_err, t_err))
            energy += 0.5 * self.cfg.temporal_weight * t_val
        return energy

    def energy(self) -> float:
        e = self.prediction_energy()
        if self.cfg.latent_decay > 0.0:
            e += sum(0.5 * self.cfg.latent_decay * float(np.dot(self.z[l], self.z[l])) for l in range(1, len(self.z)))
        if self.cfg.sparsity > 0.0:
            e += sum(self.cfg.sparsity * float(np.sum(np.abs(self.z[l]))) for l in range(1, len(self.z)))
        return e

    def reconstruction_error(self) -> float:
        return float(np.linalg.norm(self.z[0] - np.tanh(self.W[0] @ self.z[1])) / math.sqrt(self.arch[0]))

    def temporal_error(self) -> Tuple[float, bool]:
        if not self.temporal_prior_ready:
            return 0.0, False
        return float(np.linalg.norm(self.z[-1] - self.temporal_prior) / math.sqrt(self.arch[-1])), True

    def _state_gradients(self, preds: List[np.ndarray], errs: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        top_idx = len(self.z) - 1
        grads: List[Optional[np.ndarray]] = [None] * len(self.z)
        for l in range(1, top_idx + 1):
            g = np.zeros_like(self.z[l])
            if l < top_idx:
                g += (self.precision[l] * errs[l]) if self.cfg.use_precision else errs[l]
            below_sig = (1.0 - preds[l - 1] ** 2) * errs[l - 1]
            if self.cfg.use_precision:
                below_sig *= self.precision[l - 1]
            g -= self.W[l - 1].T @ below_sig
            if l == top_idx and self.temporal_prior_ready:
                t_err = self.z[top_idx] - self.temporal_prior
                g += self.cfg.temporal_weight * (t_err * self.temporal_precision if self.cfg.use_precision else t_err)
            if self.cfg.latent_decay > 0.0:
                g += self.cfg.latent_decay * self.z[l]
            if self.cfg.sparsity > 0.0:
                g += self.cfg.sparsity * np.sign(self.z[l])
            norm = float(np.linalg.norm(g))
            if norm > self.cfg.grad_clip:
                g *= self.cfg.grad_clip / (norm + 1e-12)
            grads[l] = g
        return grads

    def settle(self, observation: np.ndarray, prev_action_idx: Optional[int] = None, prev_action_vec: Optional[np.ndarray] = None, advance_temporal: bool = False) -> None:
        x = np.asarray(observation, dtype=np.float64)
        if x.shape != (self.arch[0],):
            raise ValueError(f"Expected obs shape ({self.arch[0]},), got {x.shape}")
        self._initialize_latents(x, prev_action_idx, prev_action_vec)
        settled_energy, stable_steps, self.last_inference_steps = self.energy(), 0, 0
        for step in range(self.cfg.max_inference_steps):
            self.last_inference_steps = step + 1
            preds, errs = self._predict_adjacent_layers()
            grads = self._state_gradients(preds, errs)
            saved = [layer.copy() for layer in self.z]
            accepted, candidate_energy, step_size = False, settled_energy, self.cfg.lr_state
            halvings = self.cfg.line_search_halvings if self.cfg.monotone_state_steps else 0
            for _ in range(halvings + 1):
                for l in range(1, len(self.z)):
                    self.z[l] = np.clip(saved[l] - step_size * grads[l], -self.cfg.state_clip, self.cfg.state_clip)  # type: ignore[operator]
                self.z[0] = x.copy()
                candidate_energy = self.energy()
                if not self.cfg.monotone_state_steps or candidate_energy <= settled_energy + 1e-12:
                    accepted = True
                    break
                step_size *= 0.5
            if not accepted:
                self.z, stable_steps = saved, 0
                continue
            rel_delta = abs(settled_energy - candidate_energy) / max(abs(settled_energy), self.cfg.precision_eps)
            settled_energy = candidate_energy
            if step + 1 < self.cfg.min_inference_steps or rel_delta >= self.cfg.early_stop_tol:
                stable_steps = 0
                continue
            stable_steps += 1
            if stable_steps >= self.cfg.early_stop_patience:
                break
        if advance_temporal:
            self.advance_temporal_state()

    def advance_temporal_state(self) -> None:
        self.prev_top = self.z[-1].copy()

    def learn(self, prev_action_idx: Optional[int] = None, prev_action_vec: Optional[np.ndarray] = None, plasticity_scale: float = 1.0) -> None:
        preds, errs = self._predict_adjacent_layers()
        if plasticity_scale > 0.0:
            lr_g, lr_r = self.cfg.lr_generative * plasticity_scale, self.cfg.lr_recognition * plasticity_scale
            for l in range(self.num_links):
                upd_w = np.outer((1.0 - preds[l] ** 2) * errs[l] * self.precision[l], self.z[l + 1])
                nw = float(np.linalg.norm(upd_w))
                self.W[l] += lr_g * (self.cfg.grad_clip / nw if nw > self.cfg.grad_clip else 1.0) * upd_w
                prop = np.tanh(self.R[l] @ self.z[l])
                upd_r = np.outer((1.0 - prop ** 2) * (self.z[l + 1] - prop), self.z[l])
                nr = float(np.linalg.norm(upd_r))
                self.R[l] += lr_r * (self.cfg.grad_clip / nr if nr > self.cfg.grad_clip else 1.0) * upd_r
                if self.cfg.weight_decay > 0.0:
                    self.W[l] *= 1.0 - lr_g * self.cfg.weight_decay
                    self.R[l] *= 1.0 - lr_r * self.cfg.weight_decay
        t_err: Optional[np.ndarray] = None
        if self.temporal_prior_ready and self.prev_top is not None and prev_action_idx is not None and prev_action_vec is not None:
            t_err = self.z[-1] - self.temporal_prior
            t_sig = (1.0 - self.temporal_prior ** 2) * t_err * self.temporal_precision * self.cfg.temporal_weight
            upd_a, upd_b = np.outer(t_sig, self.prev_top), np.outer(t_sig, prev_action_vec)
            na, nb = float(np.linalg.norm(upd_a)), float(np.linalg.norm(upd_b))
            self.A[prev_action_idx] += self.cfg.lr_temporal * (self.cfg.grad_clip / na if na > self.cfg.grad_clip else 1.0) * upd_a
            self.B += self.cfg.lr_temporal * (self.cfg.grad_clip / nb if nb > self.cfg.grad_clip else 1.0) * upd_b
            if self.cfg.weight_decay > 0.0:
                decay = 1.0 - self.cfg.lr_temporal * self.cfg.weight_decay
                self.A[prev_action_idx] *= decay
                self.B *= decay
            self._project_temporal_norm(prev_action_idx)
        if self.cfg.use_precision:
            beta = float(np.clip(self.cfg.precision_beta, 0.01, 0.5))
            for l, err in enumerate(errs):
                self.error_var[l] = np.maximum(self.cfg.precision_eps, (1.0 - beta) * self.error_var[l] + beta * (err ** 2))
                self.precision[l] = np.clip(1.0 / self.error_var[l], self.cfg.precision_min, self.cfg.precision_max)
            if t_err is not None:
                self.temporal_var = np.maximum(self.cfg.precision_eps, (1.0 - beta) * self.temporal_var + beta * (t_err ** 2))
                self.temporal_precision = np.clip(1.0 / self.temporal_var, self.cfg.precision_min, self.cfg.precision_max)
        self.advance_temporal_state()

    def _project_temporal_norm(self, action_idx: int) -> None:
        s_vals = np.linalg.svd(self.A[action_idx], compute_uv=False)
        if len(s_vals) > 0 and float(s_vals[0]) > self.cfg.temporal_norm_max:
            self.A[action_idx] *= self.cfg.temporal_norm_max / float(s_vals[0])

    def top_state(self) -> np.ndarray:
        return self.z[-1].copy()
