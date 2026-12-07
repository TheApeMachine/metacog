from dataclasses import dataclass
import math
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
