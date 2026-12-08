from dataclasses import dataclass
import math
from typing import List, Optional
import numpy as np


@dataclass
class RLSPrediction:
    value: float
    scale: float
    ig_theta: float
    dof: float
    ready: bool


class RLS:
    def __init__(self, dimension: int, initial_variance: float = 1.0, forgetting_factor: float = 0.995) -> None:
        self.dim, self.initial_variance, self.forgetting_factor, self.size = dimension, initial_variance, forgetting_factor, dimension + 1
        self.reset()

    def reset(self) -> None:
        self.beta = np.zeros(self.size, dtype=np.float64)
        self.root = np.eye(self.size, dtype=np.float64) * math.sqrt(self.initial_variance)
        self.noise_shape = self.noise_scale = 0.0

    def observe(self, features: np.ndarray, target: float) -> float:
        x = np.asarray(features, dtype=np.float64)
        if x.shape != (self.dim,) or not np.all(np.isfinite(x)) or not math.isfinite(target):
            raise ValueError("RLS: non-finite or mismatched input")
        design = np.empty(self.size, dtype=np.float64)
        design[0], design[1:] = 1.0, x
        factor = self.root.T @ design
        alpha = self.forgetting_factor + float(np.dot(factor, factor))
        innovation = target - float(np.dot(self.beta, design))
        gain = (self.root @ factor) / alpha
        self.beta += gain * innovation
        lam = self.forgetting_factor
        root_lam = math.sqrt(lam)
        gamma = 1.0 / (alpha + root_lam * math.sqrt(alpha))
        s_upd = self.root - gamma * alpha * np.outer(gain, factor)
        if lam < 1.0:
            # Exact closed-form square-root prior-precision reversion:
            # Sigma_next^{-1} = lam * Sigma_post^{-1} + (1 - lam) * v0^{-1} * I
            u, s, _ = np.linalg.svd(s_upd, full_matrices=False)
            v0 = max(1e-9, self.initial_variance)
            s_next = s / np.sqrt(lam + (1.0 - lam) * (s * s) / v0)
            self.root = u * s_next[None, :]
        else:
            self.root = s_upd
        if not (np.all(np.isfinite(self.beta)) and np.all(np.isfinite(self.root))):
            self.reset()
            return 0.0
        self.noise_shape = lam * self.noise_shape + 0.5
        self.noise_scale = lam * self.noise_scale + 0.5 * (innovation * innovation) / alpha
        return innovation

    def predict(self, features: np.ndarray) -> RLSPrediction:
        x = np.asarray(features, dtype=np.float64)
        design = np.empty(self.size, dtype=np.float64)
        design[0], design[1:] = 1.0, x
        forecast = float(np.dot(self.beta, design))
        factor = self.root.T @ design
        leverage = 1.0 + float(np.dot(factor, factor))
        ig_theta = 0.5 * math.log(max(1.0, leverage))
        if self.noise_shape <= 0.0 or self.noise_scale <= 0.0:
            return RLSPrediction(forecast, 0.0, ig_theta, 0.0, False)
        return RLSPrediction(forecast, math.sqrt(max(0.0, (self.noise_scale / self.noise_shape) * leverage)), ig_theta, 2.0 * self.noise_shape, True)

    def apply_weight_shift(self, discount: float = 0.20) -> None:
        """Inflate posterior covariance toward v0*I upon a substrate weight commit."""
        if discount <= 0.0:
            self.reset()
            return
        d = float(np.clip(discount, 1e-4, 1.0))
        u, s, _ = np.linalg.svd(self.root, full_matrices=False)
        v0 = max(1e-9, self.initial_variance)
        s_next = s / np.sqrt(d + (1.0 - d) * (s * s) / v0)
        self.root = u * s_next[None, :]
        self.noise_shape *= d
        self.noise_scale *= d


class ActionRLS:
    """Per-action Bayesian linear Q-value heads over joint (z_top + controls) features."""

    def __init__(self, num_actions: int, dimension: int, initial_variance: float = 1.0, forgetting_factor: float = 0.992) -> None:
        self.num_actions = num_actions
        self.dimension = dimension
        self.heads = [RLS(dimension, initial_variance=initial_variance, forgetting_factor=forgetting_factor) for _ in range(num_actions)]
        self.counts = [0 for _ in range(num_actions)]

    def observe(self, action_idx: int, features: np.ndarray, target: float) -> float:
        self.counts[action_idx] += 1
        return self.heads[action_idx].observe(features, target)

    def predict(self, action_idx: int, features: np.ndarray) -> RLSPrediction:
        return self.heads[action_idx].predict(features)

    def count(self, action_idx: int) -> int:
        return self.counts[action_idx]

    def apply_weight_shift(self, discount: float = 0.20) -> None:
        """Discount all action heads upon a substrate weight commit."""
        for head in self.heads:
            head.apply_weight_shift(discount)
        d = max(0.0, float(discount))
        self.counts = [int(round(c * d)) for c in self.counts]


class DualHiddenErrorRLS:
    """Exact dual-space Bayesian RLS error probe over centered final-norm hidden states.

    Maintains a sliding weighted window of unit-norm hidden vectors ``h_unit`` and binary
    error targets ``y_err in {-1.0, +1.0}`` (+1 = erroneous draft, -1 = verified/solved
    draft), solving the primal ridge problem via its exact dual Cholesky factorization so
    per-step cost is O(m^2 d) instead of O(d^3) with exact Woodbury posterior uncertainty.
    """

    def __init__(
        self,
        prior_variance: float = 2.0,
        forgetting_factor: float = 0.992,
        max_window: int = 256,
        min_samples: int = 6,
        min_per_class: int = 2,
        class_balance: bool = True,
    ) -> None:
        self.prior_variance = max(1e-6, float(prior_variance))
        self.lam0 = 1.0 / self.prior_variance
        self.forgetting_factor = float(forgetting_factor)
        self.max_window = int(max_window)
        self.min_samples = int(min_samples)
        self.min_per_class = int(min_per_class)
        self.class_balance = bool(class_balance)
        self.reset()

    def reset(self) -> None:
        self.h_mean: Optional[np.ndarray] = None
        self.h_count: int = 0
        self.h_buf: List[np.ndarray] = []
        self.y_buf: List[float] = []
        self.n_pos: int = 0
        self.n_neg: int = 0
        self.beta: Optional[np.ndarray] = None
        self.beta_0: float = 0.0
        self.X_tilde: Optional[np.ndarray] = None
        self.chol_L: Optional[np.ndarray] = None
        self.sqrt_w: Optional[np.ndarray] = None
        self.noise_var: float = 1.0
        self.eff_dof: float = 0.0
        self.active_commit_id: str = "base"
        self.commit_ids: List[str] = []
        self.commit_weights: List[float] = []
        self.modalities: List[Optional[str]] = []

    @property
    def ready(self) -> bool:
        return (
            len(self.y_buf) >= self.min_samples
            and self.n_pos >= self.min_per_class
            and self.n_neg >= self.min_per_class
            and self.beta is not None
            and self.h_mean is not None
        )

    def observe_unlabeled(self, h_unit: np.ndarray) -> None:
        """Update running Welford mean on unit-norm hidden vector without mutating supervised buffers."""
        h = np.asarray(h_unit, dtype=np.float64)
        if h.ndim != 1 or not np.all(np.isfinite(h)):
            raise ValueError("DualHiddenErrorRLS: non-finite or non-1D hidden state")
        if self.h_mean is None:
            self.h_mean = h.copy()
            self.h_count = 1
        else:
            if h.shape != self.h_mean.shape:
                raise ValueError(f"DualHiddenErrorRLS: shape mismatch {h.shape} vs {self.h_mean.shape}")
            self.h_count += 1
            self.h_mean += (h - self.h_mean) / float(self.h_count)

    def _refit(self) -> None:
        m = len(self.y_buf)
        if m < 2 or self.h_mean is None:
            return
        H = np.asarray(self.h_buf, dtype=np.float64)
        y = np.asarray(self.y_buf, dtype=np.float64)
        X_tilde = H - self.h_mean[None, :]
        exps = np.arange(m - 1, -1, -1, dtype=np.float64)
        w_time = np.power(self.forgetting_factor, exps)
        cw = getattr(self, "commit_weights", None)
        if cw is not None and len(cw) == m:
            w_time = w_time * np.asarray(cw, dtype=np.float64)
        if self.class_balance:
            pos_mask = y > 0.0
            neg_mask = y < 0.0
            w_pos = float(np.sum(w_time[pos_mask]))
            w_neg = float(np.sum(w_time[neg_mask]))
            if w_pos > 1e-12 and w_neg > 1e-12:
                w_tot = w_pos + w_neg
                w = np.where(
                    pos_mask,
                    w_time * (0.5 * w_tot / w_pos),
                    w_time * (0.5 * w_tot / w_neg),
                )
            else:
                w = w_time
        else:
            w = w_time
        s = np.sqrt(w)
        K = X_tilde @ X_tilde.T + 1.0
        A = np.outer(s, s) * K
        A[np.diag_indices(m)] += self.lam0

        L = None
        for jitter in (0.0, 1e-8, 1e-6):
            try:
                A_try = A if jitter == 0.0 else (A + jitter * np.eye(m, dtype=np.float64))
                L = np.linalg.cholesky(A_try)
                break
            except np.linalg.LinAlgError:
                continue
        if L is None:
            return

        u = np.linalg.solve(L, s * y)
        alpha_tilde = np.linalg.solve(L.T, u)
        alpha = s * alpha_tilde

        self.beta = X_tilde.T @ alpha
        self.beta_0 = float(np.sum(alpha))
        self.X_tilde = X_tilde
        self.chol_L = L
        self.sqrt_w = s
        preds = K @ alpha
        resid = y - preds
        self.eff_dof = float(np.sum(w))
        self.noise_var = (1.0 + float(np.sum(w * resid * resid))) / (2.0 + self.eff_dof)

    def observe(
        self,
        h_unit: np.ndarray,
        y_err: float,
        update_mean: bool = True,
        commit_id: Optional[str] = None,
        modality: Optional[str] = None,
    ) -> float:
        h = np.asarray(h_unit, dtype=np.float64)
        if h.ndim != 1 or not np.all(np.isfinite(h)) or not math.isfinite(y_err):
            raise ValueError("DualHiddenErrorRLS: invalid observation")
        if not hasattr(self, "commit_ids"):
            self.active_commit_id = "base"
            self.commit_ids = ["base"] * len(self.y_buf)
            self.commit_weights = [1.0] * len(self.y_buf)
        if not hasattr(self, "modalities"):
            self.modalities = [None] * len(self.y_buf)
        pred_before = self.predict(h)
        innovation = float(y_err) - (pred_before.value if pred_before.ready else 0.0)
        if update_mean or self.h_mean is None:
            self.observe_unlabeled(h)
        elif h.shape != self.h_mean.shape:
            raise ValueError(f"DualHiddenErrorRLS: shape mismatch {h.shape} vs {self.h_mean.shape}")

        self.h_buf.append(h.copy())
        self.y_buf.append(float(y_err))
        self.commit_ids.append(commit_id or getattr(self, "active_commit_id", "base"))
        self.commit_weights.append(1.0)
        self.modalities.append(modality)
        if len(self.y_buf) > self.max_window:
            self.h_buf.pop(0)
            self.y_buf.pop(0)
            self.commit_ids.pop(0)
            self.commit_weights.pop(0)
            self.modalities.pop(0)
        self.n_pos = sum(1 for v in self.y_buf if v > 0.0)
        self.n_neg = sum(1 for v in self.y_buf if v < 0.0)
        if len(self.y_buf) >= 2:
            self._refit()
        return innovation

    def on_weight_commit(self, new_commit_id: str, flush: bool = True, gamma_shock: float = 0.20) -> None:
        """Handle substrate weight commit by flushing or discounting pre-commit rows."""
        if flush:
            self.reset()
            self.active_commit_id = new_commit_id
            return
        if not hasattr(self, "commit_ids"):
            self.commit_ids = ["base"] * len(self.y_buf)
            self.commit_weights = [1.0] * len(self.y_buf)
        if not hasattr(self, "modalities"):
            self.modalities = [None] * len(self.y_buf)
        self.active_commit_id = new_commit_id
        g = float(np.clip(gamma_shock, 1e-4, 1.0))
        kept_h: List[np.ndarray] = []
        kept_y: List[float] = []
        kept_c: List[str] = []
        kept_w: List[float] = []
        kept_m: List[Optional[str]] = []
        for h_i, y_i, c_i, w_i, m_i in zip(self.h_buf, self.y_buf, self.commit_ids, self.commit_weights, self.modalities):
            nw = float(w_i) * g
            if nw >= 1e-4:
                kept_h.append(h_i)
                kept_y.append(y_i)
                kept_c.append(c_i)
                kept_w.append(nw)
                kept_m.append(m_i)
        self.h_buf = kept_h
        self.y_buf = kept_y
        self.commit_ids = kept_c
        self.commit_weights = kept_w
        self.modalities = kept_m
        self.n_pos = sum(1 for v in self.y_buf if v > 0.0)
        self.n_neg = sum(1 for v in self.y_buf if v < 0.0)
        if len(self.y_buf) >= 2 and self.h_mean is not None:
            self._refit()
        else:
            self.beta = None
            self.beta_0 = 0.0
            self.X_tilde = None
            self.chol_L = None
            self.sqrt_w = None

    def predict(self, h_unit: np.ndarray) -> RLSPrediction:
        if not self.ready or self.h_mean is None or self.beta is None or self.X_tilde is None or self.chol_L is None or self.sqrt_w is None:
            return RLSPrediction(0.0, 0.0, 0.0, 0.0, False)
        h = np.asarray(h_unit, dtype=np.float64)
        if h.shape != self.h_mean.shape or not np.all(np.isfinite(h)):
            return RLSPrediction(0.0, 0.0, 0.0, 0.0, False)
        h_tilde = h - self.h_mean
        forecast = float(self.beta_0 + np.dot(self.beta, h_tilde))
        k = self.X_tilde @ h_tilde + 1.0
        v = np.linalg.solve(self.chol_L, self.sqrt_w * k)
        quad = max(0.0, (1.0 + float(np.dot(h_tilde, h_tilde)) - float(np.dot(v, v))) / self.lam0)
        leverage = 1.0 + quad
        ig_theta = 0.5 * math.log(max(1.0, leverage))
        scale = math.sqrt(max(0.0, self.noise_var * leverage))
        return RLSPrediction(forecast, scale, ig_theta, 2.0 * self.eff_dof, True)
