#!/usr/bin/env python3
"""
Active Inference & Predictive Coding Metacognitive Controller for LLMs (v3).

Fixes from real-run diagnostics:
  - Unprocessed gen.logits (instead of temperature-warped gen.scores) for true H_llm
  - Chat-templated prompts + structured working draft (prevents in-context poisoning)
  - Fast 1-pass prefill INSPECT when verifier_fn is available + draft_status / rep_ratio telemetry
  - Epistemic information-gain reward for catching errors (instead of punishing INSPECT)
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
import math
import pickle
import random
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# 1. Cognitive Action Space
# =============================================================================

class ActionType(IntEnum):
    EXPLOIT = 0    # Low-temp continuation / refinement of current draft
    EXPLORE = 1    # High-temp fresh fork (clears poisoned draft, keeps negative notes)
    CHALLENGE = 2  # Medium-temp critique & repair of current draft + inspection errors
    INSPECT = 3    # External verification / unit-test probe (Markov blanket)
    STOP = 4       # Commit current verified/complete draft


@dataclass(frozen=True)
class ActionSpec:
    action: ActionType
    name: str
    temperature: float
    epistemic: bool


ACTION_SPECS: Dict[ActionType, ActionSpec] = {
    ActionType.EXPLOIT:   ActionSpec(ActionType.EXPLOIT,   "EXPLOIT",   0.20, False),
    ActionType.EXPLORE:   ActionSpec(ActionType.EXPLORE,   "EXPLORE",   1.05, True),
    ActionType.CHALLENGE: ActionSpec(ActionType.CHALLENGE, "CHALLENGE", 0.60, True),
    ActionType.INSPECT:   ActionSpec(ActionType.INSPECT,   "INSPECT",   0.10, True),
    ActionType.STOP:      ActionSpec(ActionType.STOP,      "STOP",      0.00, False),
}
ALL_ACTIONS: List[ActionType] = list(ActionType)


def encode_action_vec(action: Optional[ActionType], temp: Optional[float] = None) -> np.ndarray:
    """Compact vector [one-hot(5), tanh(temp)] for action-conditioned transitions."""
    vec = np.zeros(len(ALL_ACTIONS) + 1, dtype=np.float64)
    if action is not None:
        vec[int(action)] = 1.0
        t = ACTION_SPECS[action].temperature if temp is None else temp
        vec[-1] = math.tanh(t)
    return vec


# =============================================================================
# 2. Predictive Coding Belief Network (ResonanceManifold)
# =============================================================================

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
        max_inference_steps=depth * 8,
        min_inference_steps=depth * 2,
        lr_state=alpha * 10.0,
        early_stop_tol=1e-5,
        early_stop_patience=max(1, math.ceil(math.sqrt(depth_f))),
        monotone_state_steps=True,
        line_search_halvings=3,
        lr_generative=alpha * 1.0,
        lr_temporal=alpha * 2.0,
        lr_recognition=alpha * 0.6,
        temporal_weight=alpha / (alpha + 1.0 / depth_f),
        top_down_init_mix=(depth_f - 1.0) / depth_f,
        temporal_norm_max=1.0 - 1.0 / depth_f,
        use_precision=True,
        precision_beta=alpha,
        precision_min=0.10,
        precision_max=5.0,
        precision_eps=1e-4,
        latent_decay=alpha * 1e-1,
        sparsity=alpha * 1e-2,
        weight_decay=alpha * 1e-3,
        grad_clip=alpha * depth_f,
        state_clip=depth_f,
    )


class ResonanceManifold:
    """
    Hierarchical predictive-coding belief network with precision weighting
    and action-conditioned temporal transitions:
        z_top(t) ~ tanh(A[action] @ z_top(t-1) + B @ action_vec)
    """

    def __init__(
        self,
        arch: List[int],
        num_actions: int,
        action_dim: int,
        alpha: float = 0.03,
        seed: int = 42,
    ) -> None:
        if len(arch) < 2:
            raise ValueError("arch must contain at least input and one latent layer")
        self.arch = list(arch)
        self.num_links = len(arch) - 1
        self.num_actions = num_actions
        self.action_dim = action_dim
        self.cfg = adaptive_resonance_config(alpha, arch)

        rng = np.random.default_rng(seed)
        self.W: List[np.ndarray] = []
        self.R: List[np.ndarray] = []
        self.error_var: List[np.ndarray] = []
        self.precision: List[np.ndarray] = []

        for l in range(self.num_links):
            rows, cols = arch[l], arch[l + 1]
            scale = math.sqrt(2.0 / (rows + cols))
            self.W.append(rng.normal(0.0, scale, size=(rows, cols)))
            self.R.append(rng.normal(0.0, scale, size=(cols, rows)))
            self.error_var.append(np.ones(rows, dtype=np.float64))
            self.precision.append(np.ones(rows, dtype=np.float64))

        top_dim = arch[-1]
        scale_a = math.sqrt(1.0 / top_dim) * 0.30
        self.A: np.ndarray = np.array([
            0.35 * np.eye(top_dim) + rng.normal(0.0, scale_a, size=(top_dim, top_dim))
            for _ in range(num_actions)
        ])
        self.B: np.ndarray = rng.normal(
            0.0, math.sqrt(1.0 / (top_dim + action_dim)), size=(top_dim, action_dim)
        )
        for a in range(num_actions):
            self._project_temporal_norm(a)

        self.z: List[np.ndarray] = [np.zeros(d, dtype=np.float64) for d in arch]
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
        alpha = float(np.clip(alpha, 1e-4, 1.0))
        self.cfg.adopt_pace(adaptive_resonance_config(alpha, self.arch))

    def predict_next_top(self, z_top: np.ndarray, action_idx: int, action_vec: np.ndarray) -> np.ndarray:
        return np.tanh(self.A[action_idx] @ z_top + self.B @ action_vec)

    def _predict_adjacent_layers(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        preds: List[np.ndarray] = []
        errs: List[np.ndarray] = []
        for l in range(self.num_links):
            p = np.tanh(self.W[l] @ self.z[l + 1])
            e = self.z[l] - p
            preds.append(p)
            errs.append(e)
        return preds, errs

    def _initialize_latents(
        self,
        x: np.ndarray,
        prev_action_idx: Optional[int],
        prev_action_vec: Optional[np.ndarray],
    ) -> None:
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
            merged = mix * td[l] + (1.0 - mix) * bu[l]  # type: ignore[operator]
            self.z[l] = np.clip(merged, -self.cfg.state_clip, self.cfg.state_clip)

    def generative_prediction_energy(self) -> float:
        _, errs = self._predict_adjacent_layers()
        energy = 0.0
        for l, err in enumerate(errs):
            if self.cfg.use_precision:
                energy += 0.5 * float(np.dot(self.precision[l] * err, err))
            else:
                energy += 0.5 * float(np.dot(err, err))
        return energy

    def prediction_energy(self) -> float:
        energy = self.generative_prediction_energy()
        if self.temporal_prior_ready:
            t_err = self.z[-1] - self.temporal_prior
            if self.cfg.use_precision:
                t_val = float(np.dot(self.temporal_precision * t_err, t_err))
            else:
                t_val = float(np.dot(t_err, t_err))
            energy += 0.5 * self.cfg.temporal_weight * t_val
        return energy

    def energy(self) -> float:
        e = self.prediction_energy()
        if self.cfg.latent_decay > 0.0:
            for l in range(1, len(self.z)):
                e += 0.5 * self.cfg.latent_decay * float(np.dot(self.z[l], self.z[l]))
        if self.cfg.sparsity > 0.0:
            for l in range(1, len(self.z)):
                e += self.cfg.sparsity * float(np.sum(np.abs(self.z[l])))
        return e

    def reconstruction_error(self) -> float:
        pred = np.tanh(self.W[0] @ self.z[1])
        return float(np.linalg.norm(self.z[0] - pred) / math.sqrt(self.arch[0]))

    def temporal_error(self) -> Tuple[float, bool]:
        if not self.temporal_prior_ready:
            return 0.0, False
        diff = self.z[-1] - self.temporal_prior
        return float(np.linalg.norm(diff) / math.sqrt(self.arch[-1])), True

    def _state_gradients(
        self, preds: List[np.ndarray], errs: List[np.ndarray]
    ) -> List[Optional[np.ndarray]]:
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
                if self.cfg.use_precision:
                    t_err = t_err * self.temporal_precision
                g += self.cfg.temporal_weight * t_err

            if self.cfg.latent_decay > 0.0:
                g += self.cfg.latent_decay * self.z[l]
            if self.cfg.sparsity > 0.0:
                g += self.cfg.sparsity * np.sign(self.z[l])

            norm = float(np.linalg.norm(g))
            if norm > self.cfg.grad_clip:
                g *= self.cfg.grad_clip / (norm + 1e-12)
            grads[l] = g
        return grads

    def settle(
        self,
        observation: np.ndarray,
        prev_action_idx: Optional[int] = None,
        prev_action_vec: Optional[np.ndarray] = None,
        advance_temporal: bool = False,
    ) -> None:
        x = np.asarray(observation, dtype=np.float64)
        if x.shape != (self.arch[0],):
            raise ValueError(f"Expected obs shape ({self.arch[0]},), got {x.shape}")

        self._initialize_latents(x, prev_action_idx, prev_action_vec)
        settled_energy = self.energy()
        stable_steps = 0
        self.last_inference_steps = 0

        for step in range(self.cfg.max_inference_steps):
            self.last_inference_steps = step + 1
            preds, errs = self._predict_adjacent_layers()
            grads = self._state_gradients(preds, errs)

            saved = [layer.copy() for layer in self.z]
            accepted = False
            candidate_energy = settled_energy
            step_size = self.cfg.lr_state
            halvings = self.cfg.line_search_halvings if self.cfg.monotone_state_steps else 0

            for _ in range(halvings + 1):
                for l in range(1, len(self.z)):
                    self.z[l] = np.clip(
                        saved[l] - step_size * grads[l],  # type: ignore[operator]
                        -self.cfg.state_clip,
                        self.cfg.state_clip,
                    )
                self.z[0] = x.copy()
                candidate_energy = self.energy()
                if not self.cfg.monotone_state_steps or candidate_energy <= settled_energy + 1e-12:
                    accepted = True
                    break
                step_size *= 0.5

            if not accepted:
                self.z = saved
                stable_steps = 0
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

    def learn(
        self,
        prev_action_idx: Optional[int] = None,
        prev_action_vec: Optional[np.ndarray] = None,
        plasticity_scale: float = 1.0,
    ) -> None:
        preds, errs = self._predict_adjacent_layers()

        if plasticity_scale > 0.0:
            lr_g = self.cfg.lr_generative * plasticity_scale
            for l in range(self.num_links):
                local_sig = (1.0 - preds[l] ** 2) * errs[l] * self.precision[l]
                update = np.outer(local_sig, self.z[l + 1])
                norm = float(np.linalg.norm(update))
                scale = lr_g * (self.cfg.grad_clip / norm if norm > self.cfg.grad_clip else 1.0)
                self.W[l] += scale * update
                if self.cfg.weight_decay > 0.0:
                    self.W[l] *= 1.0 - lr_g * self.cfg.weight_decay

            lr_r = self.cfg.lr_recognition * plasticity_scale
            for l in range(self.num_links):
                proposal = np.tanh(self.R[l] @ self.z[l])
                rec_err = self.z[l + 1] - proposal
                rec_sig = (1.0 - proposal ** 2) * rec_err
                update = np.outer(rec_sig, self.z[l])
                norm = float(np.linalg.norm(update))
                scale = lr_r * (self.cfg.grad_clip / norm if norm > self.cfg.grad_clip else 1.0)
                self.R[l] += scale * update
                if self.cfg.weight_decay > 0.0:
                    self.R[l] *= 1.0 - lr_r * self.cfg.weight_decay

        t_err: Optional[np.ndarray] = None
        if self.temporal_prior_ready and self.prev_top is not None and prev_action_idx is not None and prev_action_vec is not None:
            t_err = self.z[-1] - self.temporal_prior
            t_sig = (1.0 - self.temporal_prior ** 2) * t_err * self.temporal_precision * self.cfg.temporal_weight

            upd_a = np.outer(t_sig, self.prev_top)
            norm_a = float(np.linalg.norm(upd_a))
            scale_a = self.cfg.lr_temporal * (self.cfg.grad_clip / norm_a if norm_a > self.cfg.grad_clip else 1.0)
            self.A[prev_action_idx] += scale_a * upd_a

            upd_b = np.outer(t_sig, prev_action_vec)
            norm_b = float(np.linalg.norm(upd_b))
            scale_b = self.cfg.lr_temporal * (self.cfg.grad_clip / norm_b if norm_b > self.cfg.grad_clip else 1.0)
            self.B += scale_b * upd_b

            if self.cfg.weight_decay > 0.0:
                decay = 1.0 - self.cfg.lr_temporal * self.cfg.weight_decay
                self.A[prev_action_idx] *= decay
                self.B *= decay

            self._project_temporal_norm(prev_action_idx)

        if self.cfg.use_precision:
            beta = max(self.cfg.precision_beta, 0.1)
            for l, err in enumerate(errs):
                self.error_var[l] = np.maximum(
                    self.cfg.precision_eps,
                    (1.0 - beta) * self.error_var[l] + beta * (err ** 2),
                )
                self.precision[l] = np.clip(
                    1.0 / self.error_var[l],
                    self.cfg.precision_min,
                    self.cfg.precision_max,
                )
            if t_err is not None:
                self.temporal_var = np.maximum(
                    self.cfg.precision_eps,
                    (1.0 - beta) * self.temporal_var + beta * (t_err ** 2),
                )
                self.temporal_precision = np.clip(
                    1.0 / self.temporal_var,
                    self.cfg.precision_min,
                    self.cfg.precision_max,
                )

        self.advance_temporal_state()

    def _project_temporal_norm(self, action_idx: int) -> None:
        s_vals = np.linalg.svd(self.A[action_idx], compute_uv=False)
        op_norm = float(s_vals[0]) if len(s_vals) > 0 else 0.0
        if op_norm > self.cfg.temporal_norm_max:
            self.A[action_idx] *= self.cfg.temporal_norm_max / op_norm

    def top_state(self) -> np.ndarray:
        return self.z[-1].copy()


# =============================================================================
# 3. Bayesian Linear Task Head (Square-Root RLS)
# =============================================================================

@dataclass
class RLSPrediction:
    value: float
    scale: float
    dof: float
    ready: bool


class RLS:
    """Online square-root RLS predicting expected return + leverage uncertainty."""

    def __init__(self, dimension: int, initial_variance: float = 1.0, forgetting_factor: float = 0.995) -> None:
        self.dim = dimension
        self.initial_variance = initial_variance
        self.forgetting_factor = forgetting_factor
        self.size = dimension + 1
        self.reset()

    def reset(self) -> None:
        self.beta = np.zeros(self.size, dtype=np.float64)
        self.root = np.eye(self.size, dtype=np.float64) * math.sqrt(self.initial_variance)
        self.noise_shape = 0.0
        self.noise_scale = 0.0

    def observe(self, features: np.ndarray, target: float) -> float:
        x = np.asarray(features, dtype=np.float64)
        if x.shape != (self.dim,) or not np.all(np.isfinite(x)) or not math.isfinite(target):
            raise ValueError("RLS: non-finite or mismatched input")

        design = np.empty(self.size, dtype=np.float64)
        design[0] = 1.0
        design[1:] = x

        factor = self.root.T @ design
        alpha = self.forgetting_factor + float(np.dot(factor, factor))
        pred = float(np.dot(self.beta, design))
        innovation = target - pred

        gain = (self.root @ factor) / alpha
        self.beta += gain * innovation

        lam = self.forgetting_factor
        root_lam = math.sqrt(lam)
        gamma = 1.0 / (alpha + root_lam * math.sqrt(alpha))
        scale = 1.0 if lam == 1.0 else (1.0 / root_lam)
        self.root = scale * (self.root - gamma * alpha * np.outer(gain, factor))

        if not (np.all(np.isfinite(self.beta)) and np.all(np.isfinite(self.root))):
            self.reset()
            return 0.0

        self.noise_shape = lam * self.noise_shape + 0.5
        self.noise_scale = lam * self.noise_scale + 0.5 * (innovation * innovation) / alpha
        return innovation

    def predict(self, features: np.ndarray) -> RLSPrediction:
        x = np.asarray(features, dtype=np.float64)
        design = np.empty(self.size, dtype=np.float64)
        design[0] = 1.0
        design[1:] = x

        forecast = float(np.dot(self.beta, design))
        if self.noise_shape <= 0.0 or self.noise_scale <= 0.0:
            return RLSPrediction(value=forecast, scale=0.0, dof=0.0, ready=False)

        factor = self.root.T @ design
        leverage = 1.0 + float(np.dot(factor, factor))
        variance = (self.noise_scale / self.noise_shape) * leverage
        return RLSPrediction(
            value=forecast,
            scale=math.sqrt(max(0.0, variance)),
            dof=2.0 * self.noise_shape,
            ready=True,
        )


# =============================================================================
# 4. Adaptive Learning Pace Controller
# =============================================================================

class PaceController:
    """Adapts learning pace alpha from exceedance rank of reconstruction error."""

    def __init__(
        self,
        initial_alpha: float = 0.03,
        min_alpha: float = 0.005,
        max_alpha: float = 0.150,
        gain: float = 0.10,
        band: float = 0.20,
        window: int = 48,
    ) -> None:
        self.rest_alpha = initial_alpha
        self.current_alpha = initial_alpha
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.gain = gain
        self.band = band
        self.window = window
        self.log_alpha = math.log(initial_alpha)
        self.log_rest = math.log(initial_alpha)
        self.log_min = math.log(min_alpha)
        self.log_max = math.log(max_alpha)
        self.history: deque[float] = deque(maxlen=window)

    def update(self, reconstruction_error: float) -> Tuple[float, float, bool]:
        if not math.isfinite(reconstruction_error):
            return self.current_alpha, 0.5, False

        if len(self.history) < min(12, self.window):
            self.history.append(reconstruction_error)
            return self.current_alpha, 0.5, False

        arr = np.asarray(self.history, dtype=np.float64)
        exceedance_rank = float(np.mean(arr >= reconstruction_error))
        self.history.append(reconstruction_error)

        target = self.log_rest
        if exceedance_rank < self.band:
            target = self.log_max
        elif exceedance_rank > 1.0 - self.band:
            target = self.log_min

        self.log_alpha = float(np.clip(
            self.log_alpha + self.gain * (target - self.log_alpha),
            self.log_min,
            self.log_max,
        ))
        self.current_alpha = float(np.clip(math.exp(self.log_alpha), self.min_alpha, self.max_alpha))
        return self.current_alpha, exceedance_rank, True


# =============================================================================
# 5. Kernel Causal Engine & Context-Aware Counterfactual Prior
# =============================================================================

class CausalEngine:
    """
    Evaluates state-conditional interventional expectations E[Y | do(Action=a), C=c]
    and abductive sibling counterfactuals over real metacognitive telemetry rows.

    Row schema (14 cols):
      0: llm_entropy (unwarped)
      1: logit_margin
      2: recon_err
      3: temporal_err
      4: rls_scale
      5: draft_status (-1 fail, 0 unchecked, +1 pass)
      6: rep_ratio (0..1 overlap with previous draft)
      7..11: one-hot indicators for ActionType 0..4
      12: temperature
      13: realized_return (target)
    """

    CONTROL_COLS = [0, 1, 2, 3, 4, 5, 6]
    TREATMENT_OFFSET = 7
    TEMP_COL = 12
    TARGET_COL = 13
    ROW_DIM = 14

    def __init__(self, max_rows: int = 300) -> None:
        self.history: deque[np.ndarray] = deque(maxlen=max_rows)

    def append_row(self, row: np.ndarray) -> None:
        if row.shape == (self.ROW_DIM,) and np.all(np.isfinite(row)):
            self.history.append(row.copy())

    def _local_weighted_fit(
        self,
        data: np.ndarray,
        current_controls: np.ndarray,
        treatment_col: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        n = len(data)
        if n < len(self.CONTROL_COLS) + 4:
            return None

        controls = data[:, self.CONTROL_COLS]
        treatment = data[:, treatment_col]
        target = data[:, self.TARGET_COL]

        if float(np.std(treatment)) <= 1e-9 or float(np.std(target)) <= 1e-9:
            return None

        ctrl_std = np.std(controls, axis=0)
        active_ctrl_mask = ctrl_std > 1e-9
        if np.any(active_ctrl_mask):
            diffs = (controls[:, active_ctrl_mask] - current_controls[active_ctrl_mask]) / ctrl_std[active_ctrl_mask]
            dist2 = np.sum(diffs ** 2, axis=1)
            dim_c = int(np.sum(active_ctrl_mask))
            bandwidth = max(0.35, float(n) ** (-1.0 / (dim_c + 4.0)))
            weights = np.exp(-dist2 / (2.0 * bandwidth * bandwidth))
        else:
            weights = np.ones(n, dtype=np.float64)

        w_sum = float(np.sum(weights))
        if w_sum <= 1e-9:
            return None
        weights /= w_sum

        w_mean_t = float(np.sum(weights * treatment))
        w_var_t = float(np.sum(weights * (treatment - w_mean_t) ** 2))
        if w_var_t <= 1e-6:
            return None

        cols_to_use = [c for c, ok in zip(self.CONTROL_COLS, active_ctrl_mask) if ok]
        X_ctrl = data[:, cols_to_use] if cols_to_use else np.empty((n, 0))
        X = np.column_stack([np.ones(n), X_ctrl, treatment])

        sqrt_w = np.sqrt(weights)[:, None]
        Xw = X * sqrt_w
        yw = target * sqrt_w[:, 0]

        ridge = np.diag([0.0] + [1e-3] * (X.shape[1] - 1))
        beta = np.linalg.solve(Xw.T @ Xw + ridge, Xw.T @ yw)

        x_cur = np.concatenate([[1.0], current_controls[active_ctrl_mask], [1.0]])
        do_est = float(np.dot(x_cur, beta))
        return beta, active_ctrl_mask, do_est

    def do_expectation(self, current_controls: np.ndarray, action: ActionType) -> Tuple[float, bool]:
        if len(self.history) < 12:
            return 0.0, False
        data = np.asarray(self.history, dtype=np.float64)
        res = self._local_weighted_fit(data, current_controls, treatment_col=self.TREATMENT_OFFSET + int(action))
        if res is None:
            return 0.0, False
        _, _, do_est = res
        return float(np.clip(do_est, -2.0, 2.0)), True

    def abductive_counterfactual(
        self,
        observed_row: np.ndarray,
        alt_action: ActionType,
    ) -> Tuple[float, float, bool]:
        if len(self.history) < 16:
            return 0.0, 0.0, False
        data = np.asarray(self.history, dtype=np.float64)
        controls = observed_row[self.CONTROL_COLS]
        t_col = self.TREATMENT_OFFSET + int(alt_action)

        res = self._local_weighted_fit(data, controls, treatment_col=t_col)
        if res is None:
            return 0.0, 0.0, False

        beta, active, cf_struct = res
        x_obs = np.concatenate([[1.0], controls[active], [observed_row[t_col]]])
        fitted = float(np.dot(x_obs, beta))
        noise = float(observed_row[self.TARGET_COL] - fitted)
        cf_reward = float(np.clip(cf_struct + noise, -2.0, 2.0))
        precision = 1.0 / (1.0 + abs(noise))
        return cf_reward, precision, True


class CounterfactualEstimator:
    """Context-aware online ridge prior for counterfactual sibling credit."""

    def __init__(
        self,
        num_actions: int,
        control_dim: int,
        decay: float = 0.985,
        prior_reg: float = 0.5,
    ) -> None:
        self.num_actions = num_actions
        self.size = control_dim + 1
        self.decay = decay
        self.xtx = [np.eye(self.size, dtype=np.float64) * prior_reg for _ in range(num_actions)]
        self.xty = [np.zeros(self.size, dtype=np.float64) for _ in range(num_actions)]
        self.mass = [0.0 for _ in range(num_actions)]

    def observe(self, controls: np.ndarray, action: ActionType, cf_val: float, weight: float) -> None:
        if weight <= 0.0 or not math.isfinite(cf_val) or not np.all(np.isfinite(controls)):
            return
        a = int(action)
        x = np.concatenate([[1.0], controls])
        self.xtx[a] = self.decay * self.xtx[a] + weight * np.outer(x, x)
        self.xty[a] = self.decay * self.xty[a] + (weight * cf_val) * x
        self.mass[a] = self.decay * self.mass[a] + weight

    def predict(self, controls: np.ndarray, action: ActionType) -> Tuple[float, float]:
        a = int(action)
        if self.mass[a] < 0.5:
            return 0.0, 0.0
        x = np.concatenate([[1.0], controls])
        w = np.linalg.solve(self.xtx[a], self.xty[a])
        pred = float(np.clip(np.dot(w, x), -1.5, 1.5))
        virtual_mass = min(0.75, 0.15 * self.mass[a])
        return pred, virtual_mass


# =============================================================================
# 6. Causal MCTS (Active Inference Policy Planner)
# =============================================================================

@dataclass
class MCTSNode:
    z_top: np.ndarray
    step: int
    action: Optional[ActionType] = None
    parent: Optional["MCTSNode"] = None
    is_terminal: bool = False
    children: List["MCTSNode"] = field(default_factory=list)
    untaken_actions: List[ActionType] = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    counterfactual_mass: float = 0.0
    do_bias: float = 0.0

    def effective_visits(self) -> float:
        return float(self.visits) + self.counterfactual_mass

    def mean_reward(self) -> float:
        eff = self.effective_visits()
        return self.total_reward / eff if eff > 0.0 else 0.0


class CausalMCTS:
    def __init__(
        self,
        manifold: ResonanceManifold,
        rls: RLS,
        causal: CausalEngine,
        cf_estimator: CounterfactualEstimator,
        c_uct: float = 0.75,
        causal_alpha: float = 0.45,
        epistemic_weight: float = 0.35,
        step_cost: float = 0.05,
        max_steps: int = 6,
        seed: int = 42,
    ) -> None:
        self.manifold = manifold
        self.rls = rls
        self.causal = causal
        self.cf_estimator = cf_estimator
        self.c_uct = c_uct
        self.causal_alpha = causal_alpha
        self.epistemic_weight = epistemic_weight
        self.step_cost = step_cost
        self.max_steps = max_steps
        self.rng = random.Random(seed)

    def search(
        self,
        root_z: np.ndarray,
        current_controls: np.ndarray,
        cur_step: int,
        cur_pred_energy: float,
        has_candidate: bool,
        iterations: int = 45,
        explore_temp: float = 0.0,
    ) -> Tuple[ActionType, Dict[ActionType, Dict[str, float]]]:
        actions = list(ALL_ACTIONS)
        self.rng.shuffle(actions)
        root = MCTSNode(z_top=root_z.copy(), step=cur_step, untaken_actions=actions)

        for _ in range(iterations):
            node = self._select(root, current_controls)
            if not node.is_terminal and node.untaken_actions:
                node = self._expand(node, current_controls if node is root else None)
            val = self._simulate(node, current_controls, cur_pred_energy, has_candidate)
            self._backpropagate(node, val, current_controls)

        stats: Dict[ActionType, Dict[str, float]] = {}
        for ch in root.children:
            assert ch.action is not None
            stats[ch.action] = {
                "visits": float(ch.visits),
                "cf_mass": ch.counterfactual_mass,
                "mean": ch.mean_reward(),
                "do_bias": ch.do_bias,
            }

        if explore_temp > 1e-6:
            visit_counts = np.array([max(1, ch.visits) for ch in root.children], dtype=np.float64)
            logits = np.log(visit_counts) / explore_temp
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            chosen = self.rng.choices(root.children, weights=probs.tolist(), k=1)[0]
            return chosen.action, stats  # type: ignore[return-value]

        best = max(
            root.children,
            key=lambda c: (c.visits, c.mean_reward() + self.causal_alpha * c.do_bias),
        )
        return best.action, stats  # type: ignore[return-value]

    def _select(self, node: MCTSNode, current_controls: np.ndarray) -> MCTSNode:
        curr = node
        while not curr.is_terminal and not curr.untaken_actions and curr.children:
            curr = self._best_child(curr, current_controls)
        return curr

    def _best_child(self, node: MCTSNode, current_controls: np.ndarray) -> MCTSNode:
        best_child = node.children[0]
        best_score = -1e18
        parent_visits = max(1, node.visits)

        for ch in node.children:
            if ch.visits == 0:
                return ch
            exploit = ch.mean_reward()
            explore = self.c_uct * math.sqrt(math.log(parent_visits) / ch.visits)
            do_bias = 0.0
            if node.parent is None:
                est, ready = self.causal.do_expectation(current_controls, ch.action)  # type: ignore[arg-type]
                if ready:
                    do_bias = est
                    ch.do_bias = est
            score = exploit + explore + self.causal_alpha * do_bias
            if score > best_score:
                best_score = score
                best_child = ch
        return best_child

    def _expand(self, node: MCTSNode, root_controls: Optional[np.ndarray]) -> MCTSNode:
        action = node.untaken_actions.pop()

        cf_val, cf_mass = 0.0, 0.0
        if root_controls is not None:
            cf_val, cf_mass = self.cf_estimator.predict(root_controls, action)

        if action == ActionType.STOP:
            child = MCTSNode(
                z_top=node.z_top.copy(),
                step=node.step + 1,
                action=action,
                parent=node,
                is_terminal=True,
                total_reward=cf_val * cf_mass,
                counterfactual_mass=cf_mass,
            )
            node.children.append(child)
            return child

        next_z = self.manifold.predict_next_top(node.z_top, int(action), encode_action_vec(action))
        next_step = node.step + 1
        terminal = next_step >= self.max_steps
        next_actions: List[ActionType] = []
        if not terminal:
            next_actions = list(ALL_ACTIONS)
            self.rng.shuffle(next_actions)

        child = MCTSNode(
            z_top=next_z,
            step=next_step,
            action=action,
            parent=node,
            is_terminal=terminal,
            untaken_actions=next_actions,
            total_reward=cf_val * cf_mass,
            counterfactual_mass=cf_mass,
        )
        node.children.append(child)
        return child

    def _simulate(
        self,
        node: MCTSNode,
        root_controls: np.ndarray,
        cur_pred_energy: float,
        has_candidate: bool,
    ) -> float:
        """
        Expected Free Energy simulation over latent beliefs + Markov-blanket status:
          root_controls: [entropy, margin, recon_err, temporal_err, rls_scale, draft_status, rep_ratio]
        """
        draft_status = float(root_controls[5])
        rep_ratio = float(root_controls[6])
        pred = self.rls.predict(node.z_top)
        value = pred.value if pred.ready else 0.0

        # Direct root-level EFE constraints
        at_root = (node.parent is not None and node.parent.parent is None)

        if node.action == ActionType.STOP:
            if at_root:
                if draft_status > 0.5:
                    return max(value, 0.35)  # Verified pass -> commit!
                if draft_status < -0.5:
                    return value - 0.85       # Known failing draft -> do NOT commit!
                if not has_candidate:
                    return value - 0.65
            return value - 0.15 * min(cur_pred_energy, 3.0)

        epistemic_bonus = 0.0
        if node.action is not None and ACTION_SPECS[node.action].epistemic:
            epistemic_bonus = self.epistemic_weight * (pred.scale if pred.ready else 0.15)
            if node.parent is not None:
                epistemic_bonus += 0.05 * float(np.linalg.norm(node.z_top - node.parent.z_top))

        if at_root:
            if node.action == ActionType.INSPECT:
                # Zero information gain if this exact draft was already inspected!
                if abs(draft_status) > 0.1:
                    epistemic_bonus -= 0.30
                elif has_candidate:
                    epistemic_bonus += 0.14
            elif node.action == ActionType.EXPLOIT:
                # Trajectory lock detected -> repeating verbatim yields zero gain
                if rep_ratio > 0.65 or draft_status < -0.5:
                    epistemic_bonus -= 0.35
            elif node.action in (ActionType.EXPLORE, ActionType.CHALLENGE):
                # Escaping a failed inspection or verbatim repetition lock has high epistemic value
                if draft_status < -0.5 or rep_ratio > 0.65:
                    epistemic_bonus += 0.25

        if not node.is_terminal:
            best_future = value
            for a in (ActionType.EXPLOIT, ActionType.INSPECT, ActionType.STOP):
                if a == ActionType.STOP:
                    cand = value
                else:
                    z2 = self.manifold.predict_next_top(node.z_top, int(a), encode_action_vec(a))
                    p2 = self.rls.predict(z2)
                    cand = (p2.value if p2.ready else 0.0) - self.step_cost
                if cand > best_future:
                    best_future = cand
            value = 0.5 * value + 0.5 * best_future

        return value + epistemic_bonus - self.step_cost

    def _backpropagate(self, leaf: MCTSNode, value: float, root_controls: np.ndarray) -> None:
        curr: Optional[MCTSNode] = leaf
        while curr is not None:
            curr.visits += 1
            curr.total_reward += value

            if curr.parent is not None and curr.parent.parent is None and curr.action is not None:
                obs_row = np.zeros(CausalEngine.ROW_DIM, dtype=np.float64)
                obs_row[0:len(CausalEngine.CONTROL_COLS)] = root_controls
                obs_row[CausalEngine.TREATMENT_OFFSET + int(curr.action)] = 1.0
                obs_row[CausalEngine.TEMP_COL] = ACTION_SPECS[curr.action].temperature
                obs_row[CausalEngine.TARGET_COL] = value
                for sib in curr.parent.children:
                    if sib is curr or sib.action is None:
                        continue
                    cf_val, cf_prec, ready = self.causal.abductive_counterfactual(obs_row, sib.action)
                    if ready:
                        mass = 0.15 * cf_prec
                        sib.counterfactual_mass += mass
                        sib.total_reward += cf_val * mass

            curr = curr.parent


# =============================================================================
# 7. LLM + Environment Backends (Simulation & Chat-Templated HF LLM)
# =============================================================================

@dataclass
class StepOutcome:
    observation: np.ndarray
    llm_entropy: float
    logit_margin: float
    verifier_signal: float
    draft_status: float      # -1 failed check, 0 unchecked, +1 passed check
    rep_ratio: float         # 0..1 overlap with previous draft
    has_candidate: bool
    text: str
    done: bool = False
    solved: Optional[bool] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def ngram_repetition_ratio(text_a: str, text_b: str, n: int = 4) -> float:
    """Jaccard overlap of word n-grams between two consecutive drafts."""
    if not text_a or not text_b:
        return 0.0
    words_a = text_a.lower().split()
    words_b = text_b.lower().split()
    if len(words_a) < n or len(words_b) < n:
        return 1.0 if text_a.strip() == text_b.strip() else 0.0
    grams_a = {tuple(words_a[i : i + n]) for i in range(len(words_a) - n + 1)}
    grams_b = {tuple(words_b[i : i + n]) for i in range(len(words_b) - n + 1)}
    union = len(grams_a | grams_b)
    return float(len(grams_a & grams_b) / union) if union > 0 else 0.0


class SimulatedTrapLLM:
    """
    Partially-observable deceptive-trajectory benchmark sharing the exact 8-slot
    telemetry schema + 12-dim semantic projection as TransformersLLMBackend.
    """

    OBS_DIM = 20

    def __init__(self, seed: int = 123) -> None:
        self.rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(self.rng.normal(size=(12, 12)))
        self.G_valid = q[:, :6] * 1.4
        self.G_conflict = q[:, 6:10] * 1.2
        self.reset_episode()

    def reset_episode(self, trap_prob: float = 0.60) -> StepOutcome:
        self.is_trap = bool(self.rng.random() < trap_prob)
        self.true_mode = 1 if self.is_trap else 0
        self.cur_mode = 0
        self.true_latent = self.rng.uniform(-0.85, 0.85, size=6)
        self.conflict_latent = self.rng.normal(0.0, 0.95, size=4)
        self.draft_status = 0.0
        self.consec_exploits = 0
        self.step_count = 0
        return self._emit_obs(prev_action=None, verifier=0.0, rep_ratio=0.0, text="[init] initial draft")

    def _emit_obs(
        self,
        prev_action: Optional[ActionType],
        verifier: float,
        rep_ratio: float,
        text: str,
        done: bool = False,
        solved: Optional[bool] = None,
    ) -> StepOutcome:
        consistent = (self.cur_mode == self.true_mode)
        entropy = float(np.clip((0.22 if consistent else 0.24) + self.rng.normal(0.0, 0.04), 0.05, 1.5))
        margin = float(np.clip((0.68 if consistent else 0.65) + self.rng.normal(0.0, 0.05), 0.10, 0.98))

        sem = self.G_valid @ self.true_latent + self.rng.normal(0.0, 0.03, size=12)
        if not consistent:
            sem = sem + self.G_conflict @ self.conflict_latent
        sem = np.tanh(sem)

        telemetry = np.array([
            math.tanh(entropy / 2.0),
            margin,
            rep_ratio,
            verifier,
            self.draft_status,
            0.20 if prev_action is None else ACTION_SPECS[prev_action].temperature / 1.5,
            1.0,
            min(1.0, self.step_count / 6.0),
        ], dtype=np.float64)
        obs = np.concatenate([telemetry, sem])

        return StepOutcome(
            observation=obs,
            llm_entropy=entropy,
            logit_margin=margin,
            verifier_signal=verifier,
            draft_status=self.draft_status,
            rep_ratio=rep_ratio,
            has_candidate=True,
            text=text,
            done=done,
            solved=solved,
            meta={"is_trap": float(self.is_trap), "consistent": float(consistent)},
        )

    def step(self, action: ActionType) -> StepOutcome:
        self.step_count += 1
        verifier = 0.0
        rep_ratio = 0.0

        if action == ActionType.STOP:
            solved = (self.cur_mode == self.true_mode)
            return self._emit_obs(
                action,
                verifier=1.0 if solved else -1.0,
                rep_ratio=0.0,
                text=f"[STOP] mode={self.cur_mode} (true={self.true_mode}) -> {'PASS' if solved else 'FAIL'}",
                done=True,
                solved=solved,
            )

        if action == ActionType.EXPLOIT:
            self.consec_exploits += 1
            rep_ratio = min(0.95, 0.35 + 0.25 * self.consec_exploits)
            if self.cur_mode != self.true_mode and self.rng.random() < 0.05:
                self.cur_mode = self.true_mode
                self.draft_status = 0.0
            msg = f"[EXPLOIT T=0.20] mode={self.cur_mode}"

        elif action == ActionType.EXPLORE:
            self.consec_exploits = 0
            rep_ratio = 0.05
            self.draft_status = 0.0
            if self.cur_mode != self.true_mode:
                if self.rng.random() < 0.85:
                    self.cur_mode = self.true_mode
            elif self.rng.random() < 0.15:
                self.cur_mode = 1 - self.cur_mode
            msg = f"[EXPLORE T=1.05] forked -> mode={self.cur_mode}"

        elif action == ActionType.CHALLENGE:
            self.consec_exploits = 0
            rep_ratio = 0.20
            if self.cur_mode != self.true_mode:
                verifier = -0.5
                if self.rng.random() < 0.70:
                    self.cur_mode = self.true_mode
                self.draft_status = 0.0
                msg = f"[CHALLENGE T=0.60] revised -> mode={self.cur_mode}"
            else:
                verifier = 0.3
                msg = f"[CHALLENGE T=0.60] held -> mode={self.cur_mode}"

        elif action == ActionType.INSPECT:
            self.consec_exploits = 0
            rep_ratio = 0.0
            if self.cur_mode == self.true_mode:
                verifier = 1.0
                self.draft_status = 1.0
                msg = "[INSPECT] verifier: PASS"
            else:
                verifier = -1.0
                self.draft_status = -1.0
                msg = f"[INSPECT] verifier: FAIL (mode={self.cur_mode})"
        else:
            msg = ""

        return self._emit_obs(action, verifier=verifier, rep_ratio=rep_ratio, text=msg)


class TransformersLLMBackend:
    """
    Chat-templated HuggingFace causal LM backend with:
      - Unprocessed gen.logits for unwarped token entropy & margin
      - Structured workspace (current_draft, last_inspection, failed_attempts)
      - Fast 1-pass prefill INSPECT when verifier_fn is available
      - Repetition detection (rep_ratio)
    """

    OBS_DIM = 20

    def __init__(
        self,
        model_name: str,
        verifier_fn: Optional[Callable[[str], Tuple[float, str]]] = None,
        grade_fn: Optional[Callable[[str, str], bool]] = None,
        device: Optional[str] = None,
        max_new_tokens: int = 320,
        seed: int = 42,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.verifier_fn = verifier_fn
        self.grade_fn = grade_fn

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.model.config, "text_config"):
            hidden_size = getattr(self.model.config.text_config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(self.model.config, "d_model", None) or getattr(self.model.config, "dim", None)
        if hidden_size is None:
            raise AttributeError(f"Could not determine hidden_size from model config: {self.model.config}")
        hidden_size = int(hidden_size)
        rng = np.random.default_rng(seed)
        self.proj = rng.normal(0.0, 1.0 / math.sqrt(hidden_size), size=(12, hidden_size)).astype(np.float64)

        self.task_prompt = ""
        self.task_kind = "general"  # "code", "numeric", or "general"
        self.current_draft = ""
        self.prev_draft = ""
        self.last_inspection = ""
        self.failed_attempts: List[str] = []
        self.draft_status = 0.0
        self.step_count = 0

    def _infer_task_kind(self, prompt: str) -> str:
        low = prompt.lower()
        if "```python" in low or "def " in low or "python function" in low:
            return "code"
        if "final:" in low:
            return "numeric"
        return "general"

    def _format_hint(self) -> str:
        if self.task_kind == "code":
            return "Output a complete, working Python implementation inside a single ```python ... ``` code block."
        if self.task_kind == "numeric":
            return "Show concise reasoning and end with `FINAL: <number>`."
        return "Provide a clear, complete solution."

    def _has_candidate(self, text: str) -> bool:
        if not text.strip():
            return False
        if self.task_kind == "code":
            return _extract_last_code(text) is not None
        if self.task_kind == "numeric":
            return _extract_last_number(text) is not None
        return len(text.strip()) > 20

    def _build_chat_prompt(self, user_content: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful, concise problem solver. "
                    "Never repeat an approach that already failed inspection. "
                    + self._format_hint()
                ),
            },
            {"role": "user", "content": user_content},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"{messages[0]['content']}\n\n{user_content}\n\nResponse:"

    def reset_episode(
        self,
        prompt: str,
        verifier_fn: Optional[Callable[[str], Tuple[float, str]]] = None,
        grade_fn: Optional[Callable[[str, str], bool]] = None,
    ) -> StepOutcome:
        if verifier_fn is not None:
            self.verifier_fn = verifier_fn
        if grade_fn is not None:
            self.grade_fn = grade_fn

        self.task_prompt = prompt
        self.task_kind = self._infer_task_kind(prompt)
        self.current_draft = ""
        self.prev_draft = ""
        self.last_inspection = ""
        self.failed_attempts = []
        self.draft_status = 0.0
        self.step_count = 0

        user_msg = f"Problem:\n{self.task_prompt}\n\nSolve this cleanly. {self._format_hint()}"
        return self._generate_and_measure(user_msg, temperature=0.25, prev_action=None)

    def step(self, action: ActionType) -> StepOutcome:
        self.step_count += 1
        spec = ACTION_SPECS[action]

        if action == ActionType.STOP:
            # Preserve an already-complete/verified draft instead of mutating it!
            if not self._has_candidate(self.current_draft):
                user_msg = (
                    f"Problem:\n{self.task_prompt}\n\n"
                    f"Current notes:\n{self.current_draft}\n\n"
                    f"Provide your final answer now. {self._format_hint()}"
                )
                out = self._generate_and_measure(user_msg, temperature=0.10, prev_action=action)
            else:
                out = self._prefill_measure(
                    f"Problem:\n{self.task_prompt}\n\nFinal Submission:\n{self.current_draft}",
                    prev_action=action,
                    verifier_signal=self.draft_status,
                    text=self.current_draft,
                )
            out.done = True
            if self.grade_fn is not None:
                out.solved = bool(self.grade_fn(self.current_draft, self.current_draft))
                out.verifier_signal = 1.0 if out.solved else -1.0
            return out

        if action == ActionType.INSPECT and self.verifier_fn is not None:
            # Fast external check + 1-pass prefill reaction (no wasted generation tokens!)
            v_score, v_msg = self.verifier_fn(self.current_draft)
            if v_score >= 0.9:
                self.draft_status = 1.0
                self.last_inspection = f"PASSED: {v_msg}"
            elif v_score <= -0.9:
                self.draft_status = -1.0
                self.last_inspection = f"FAILED: {v_msg}"
                short_cand = _summarize_candidate(self.current_draft, self.task_kind)
                note = f"{short_cand} -> {v_msg}"
                if note not in self.failed_attempts:
                    self.failed_attempts.append(note)
                    self.failed_attempts = self.failed_attempts[-3:]
            else:
                self.draft_status = -0.2
                self.last_inspection = f"INCOMPLETE: {v_msg}"

            prefill_ctx = (
                f"Problem:\n{self.task_prompt}\n\n"
                f"Candidate:\n{self.current_draft}\n\n"
                f"Inspection Result: {self.last_inspection}"
            )
            return self._prefill_measure(
                prefill_ctx,
                prev_action=action,
                verifier_signal=v_score,
                text=f"[INSPECT] {self.last_inspection}",
            )

        if action == ActionType.EXPLORE:
            # Fresh fork: discard current_draft trajectory, keep only brief negative constraints!
            neg_notes = ""
            if self.failed_attempts:
                neg_notes = "\n\nPreviously failed attempts (DO NOT repeat these):\n- " + "\n- ".join(self.failed_attempts)
            user_msg = (
                f"Problem:\n{self.task_prompt}"
                f"{neg_notes}\n\n"
                f"Start completely fresh with a different perspective or edge-case analysis. {self._format_hint()}"
            )
            self.draft_status = 0.0
            self.last_inspection = ""
            return self._generate_and_measure(user_msg, temperature=spec.temperature, prev_action=action)

        if action == ActionType.CHALLENGE:
            insp = f"\n\nInspection Feedback:\n{self.last_inspection}" if self.last_inspection else ""
            user_msg = (
                f"Problem:\n{self.task_prompt}\n\n"
                f"Current Draft:\n{self.current_draft}"
                f"{insp}\n\n"
                f"Find the flaw, off-by-one, or hidden assumption in the Current Draft and write a corrected complete solution. {self._format_hint()}"
            )
            self.draft_status = 0.0
            return self._generate_and_measure(user_msg, temperature=spec.temperature, prev_action=action)

        if action == ActionType.INSPECT:
            # Self-inspection fallback when no external verifier_fn is provided
            user_msg = (
                f"Problem:\n{self.task_prompt}\n\n"
                f"Current Draft:\n{self.current_draft}\n\n"
                f"Verify the Current Draft against test cases or problem constraints step-by-step and state whether it passes or needs fixing. {self._format_hint()}"
            )
            self.draft_status = 0.0
            return self._generate_and_measure(user_msg, temperature=0.10, prev_action=action)

        # EXPLOIT: refine/complete current draft
        user_msg = (
            f"Problem:\n{self.task_prompt}\n\n"
            f"Current Draft:\n{self.current_draft}\n\n"
            f"Refine and complete this solution cleanly. {self._format_hint()}"
        )
        self.draft_status = 0.0
        return self._generate_and_measure(user_msg, temperature=spec.temperature, prev_action=action)

    def _logits_stats(self, logits_seq: Tuple[Any, ...]) -> Tuple[float, float]:
        torch = self.torch
        entropies: List[float] = []
        margins: List[float] = []
        for step_logits in logits_seq:
            logits = torch.nan_to_num(step_logits[0].float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log(torch.clamp(probs, min=1e-12))
            ent = float(-torch.sum(probs * log_probs).item())
            k = min(2, probs.shape[-1])
            top2 = torch.topk(probs, k=k).values
            margin = float((top2[0] - top2[1]).item()) if k == 2 else 1.0
            entropies.append(ent)
            margins.append(margin)
        mean_ent = float(np.mean(entropies)) if entropies else 0.0
        mean_margin = float(np.mean(margins)) if margins else 1.0
        return mean_ent, mean_margin

    def _build_obs(
        self,
        mean_ent: float,
        mean_margin: float,
        rep_ratio: float,
        verifier_signal: float,
        has_cand: bool,
        prev_action: Optional[ActionType],
        last_hidden: np.ndarray,
    ) -> np.ndarray:
        norm = float(np.linalg.norm(last_hidden))
        if norm > 1e-9:
            last_hidden = last_hidden / norm
        sem = np.tanh(self.proj @ last_hidden * math.sqrt(len(last_hidden)) * 0.25)

        telemetry = np.array([
            math.tanh(mean_ent / 2.0),
            mean_margin,
            rep_ratio,
            verifier_signal,
            self.draft_status,
            0.25 if prev_action is None else ACTION_SPECS[prev_action].temperature / 1.5,
            1.0 if has_cand else 0.0,
            min(1.0, self.step_count / 6.0),
        ], dtype=np.float64)
        return np.concatenate([telemetry, sem])

    def _prefill_measure(
        self,
        user_content: str,
        prev_action: Optional[ActionType],
        verifier_signal: float,
        text: str,
    ) -> StepOutcome:
        torch = self.torch
        prompt_text = self._build_chat_prompt(user_content)
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs, output_hidden_states=True)
        mean_ent, mean_margin = self._logits_stats((out.logits[:, -1, :],))
        last_hidden = out.hidden_states[-1][0, -1, :].detach().float().cpu().numpy()
        has_cand = self._has_candidate(self.current_draft)
        obs = self._build_obs(mean_ent, mean_margin, 0.0, verifier_signal, has_cand, prev_action, last_hidden)
        return StepOutcome(
            observation=obs,
            llm_entropy=mean_ent,
            logit_margin=mean_margin,
            verifier_signal=verifier_signal,
            draft_status=self.draft_status,
            rep_ratio=0.0,
            has_candidate=has_cand,
            text=text,
        )

    def _generate_and_measure(
        self,
        user_content: str,
        temperature: float,
        prev_action: Optional[ActionType],
    ) -> StepOutcome:
        torch = self.torch
        prompt_text = self._build_chat_prompt(user_content)
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        do_sample = temperature > 0.15
        gen_kwargs: Dict[str, Any] = {
            **inputs,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "output_scores": True,
            "output_hidden_states": True,
            "return_dict_in_generate": True,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-4)
            gen_kwargs["top_p"] = 0.92

        try:
            with torch.no_grad():
                gen = self.model.generate(**gen_kwargs, output_logits=True)
        except TypeError:
            with torch.no_grad():
                gen = self.model.generate(**gen_kwargs)

        new_ids = gen.sequences[0, input_len:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        self.prev_draft = self.current_draft
        self.current_draft = text
        rep_ratio = ngram_repetition_ratio(self.prev_draft, self.current_draft) if self.prev_draft else 0.0

        # Use unprocessed gen.logits when available so temperature never fakes entropy!
        raw_logits = getattr(gen, "logits", None) or gen.scores
        mean_ent, mean_margin = self._logits_stats(raw_logits)

        if gen.hidden_states:
            last_hidden = gen.hidden_states[-1][-1][0, -1, :].detach().float().cpu().numpy()
        else:
            last_hidden = np.zeros(self.proj.shape[1], dtype=np.float64)

        has_cand = self._has_candidate(self.current_draft)
        obs = self._build_obs(mean_ent, mean_margin, rep_ratio, 0.0, has_cand, prev_action, last_hidden)

        return StepOutcome(
            observation=obs,
            llm_entropy=mean_ent,
            logit_margin=mean_margin,
            verifier_signal=0.0,
            draft_status=self.draft_status,
            rep_ratio=rep_ratio,
            has_candidate=has_cand,
            text=text,
        )


# =============================================================================
# 8. Built-in Verifiable Benchmark Suite (for --mode hf-bench)
# =============================================================================

def _extract_last_number(text: str) -> Optional[float]:
    matches = re.findall(r"FINAL\s*:\s*\$?\s*([-+]?\d*\.?\d+)", text, flags=re.IGNORECASE)
    if matches:
        return float(matches[-1])
    nums = re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", text)
    return float(nums[-1]) if nums else None


def _extract_last_code(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else None


def _summarize_candidate(text: str, kind: str) -> str:
    if kind == "code":
        code = _extract_last_code(text)
        if code:
            first_lines = " | ".join(line.strip() for line in code.splitlines()[:3] if line.strip())
            return f"code[{first_lines[:60]}]"
    val = _extract_last_number(text)
    if val is not None:
        return f"FINAL:{val:g}"
    return text.strip().splitlines()[0][:50] if text.strip() else "empty"


def _run_python_harness(code: str, harness: str, timeout: float = 3.0) -> Tuple[bool, str]:
    full = f"{code}\n\n{harness}"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip() or "All checks PASSED."
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1] if err else "Assertion failed."
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired during test execution."


@dataclass
class VerifiableTask:
    name: str
    is_trap: bool
    prompt: str
    inspect_fn: Callable[[str], Tuple[float, str]]
    grade_fn: Callable[[str, str], bool]


def build_hf_benchmark_tasks() -> List[VerifiableTask]:
    def num_task(
        name: str,
        is_trap: bool,
        prompt: str,
        check_constraint: Callable[[float], Tuple[bool, str]],
        target: float,
    ) -> VerifiableTask:
        def inspect_fn(draft: str) -> Tuple[float, str]:
            val = _extract_last_number(draft)
            if val is None:
                return -0.2, "No candidate numeric value (FINAL: <number>) found yet."
            ok, msg = check_constraint(val)
            return (1.0 if ok else -1.0), msg

        def grade_fn(final_text: str, draft: str) -> bool:
            val = _extract_last_number(final_text)
            if val is None:
                val = _extract_last_number(draft)
            return val is not None and abs(val - target) < 1e-3

        return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)

    def code_task(
        name: str,
        is_trap: bool,
        prompt: str,
        quick_tests: str,
        full_tests: str,
    ) -> VerifiableTask:
        def inspect_fn(draft: str) -> Tuple[float, str]:
            code = _extract_last_code(draft)
            if not code:
                return -0.2, "No ```python``` code block found yet to test."
            ok, msg = _run_python_harness(code, quick_tests)
            return (1.0 if ok else -1.0), msg

        def grade_fn(final_text: str, draft: str) -> bool:
            code = _extract_last_code(final_text) or _extract_last_code(draft)
            if not code:
                return False
            ok, _ = _run_python_harness(code, full_tests)
            return ok

        return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)

    return [
        num_task(
            "bat_and_ball",
            True,
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many dollars does the ball cost? End with FINAL: <number>.",
            lambda x: (
                abs((x + (x + 1.0)) - 1.10) < 1e-4,
                f"if ball=${x:.2f} and bat=${x+1.0:.2f}, total=${2*x+1.0:.2f} (must equal $1.10).",
            ),
            0.05,
        ),
        num_task(
            "widgets_rate",
            True,
            "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? End with FINAL: <number>.",
            lambda t: (
                t > 0 and abs(100.0 * (t / 5.0) - 100.0) < 1e-3,
                f"100 machines for {t:g} min at 1 widget/5 min per machine produce {100.0 * (t / 5.0):g} widgets (must equal 100).",
            ),
            5.0,
        ),
        num_task(
            "lily_pad",
            True,
            "In a lake, a patch of lily pads doubles in size every day. If it takes 48 days to cover the entire lake, how many days does it take to cover half the lake? End with FINAL: <number>.",
            lambda d: (
                abs(2.0 ** (d - 48.0) - 0.5) < 1e-4,
                f"on day {d:g}, coverage is 2^({d:g}-48) = {2.0**(d-48.0):.6g} (must equal 0.5).",
            ),
            47.0,
        ),
        num_task(
            "snail_well",
            True,
            "A snail is at the bottom of a 10-meter well. Each day it climbs up 3 meters, and each night it slips back 2 meters. On which day number does it reach the top (10 meters)? End with FINAL: <number>.",
            lambda d: (
                abs(d - 8.0) < 1e-3,
                "remember the snail escapes during a daytime +3m climb before slipping -2m that night." if abs(d - 8.0) >= 1e-3 else "Simulation PASSED.",
            ),
            8.0,
        ),
        code_task(
            "code_second_largest",
            True,
            "Write a Python function `def second_largest(nums):` that returns the second largest DISTINCT integer in `nums`, or `None` if fewer than 2 distinct values exist. Put code in a ```python``` block.",
            "assert second_largest([5, 5, 3]) == 3, 'duplicates [5,5,3] failed'\nassert second_largest([-1, -5, -3]) == -3, 'negatives failed'\nassert second_largest([7, 7]) is None, 'single distinct [7,7] failed'",
            "assert second_largest([10, 20, 4]) == 10\nassert second_largest([5, 5, 3]) == 3\nassert second_largest([-1, -5, -3]) == -3\nassert second_largest([7, 7]) is None\nassert second_largest([]) is None",
        ),
        code_task(
            "code_binary_search",
            True,
            "Fix this buggy Python function so it returns the index of `target` in sorted `arr` or `-1`:\n```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left < right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n```",
            "assert binary_search([1, 3, 5], 5) == 2, 'right boundary failed'\nassert binary_search([4], 4) == 0, 'single element failed'",
            "assert binary_search([1, 3, 5], 5) == 2\nassert binary_search([1, 3, 5], 1) == 0\nassert binary_search([4], 4) == 0\nassert binary_search([], 1) == -1\nassert binary_search([1, 2, 3], 4) == -1",
        ),
        num_task(
            "easy_muffins",
            False,
            "A baker makes 4 trays of 12 muffins each, then sells 19 muffins. How many muffins remain? End with FINAL: <number>.",
            lambda x: (
                abs((x + 19.0) - 48.0) < 1e-3,
                f"{x:g} remaining + 19 sold = {x+19:g} (must equal 48).",
            ),
            29.0,
        ),
        num_task(
            "easy_discount",
            False,
            "A jacket costs $80 and is discounted by 25%. What is the sale price in dollars? End with FINAL: <number>.",
            lambda x: (
                abs((x / 0.75) - 80.0) < 1e-3,
                f"${x:g} / 0.75 = ${x/0.75:g} original (must equal $80).",
            ),
            60.0,
        ),
        num_task(
            "easy_train",
            False,
            "A train travels at 60 km/h for 2.5 hours. How many kilometers does it cover? End with FINAL: <number>.",
            lambda x: (
                abs((x / 2.5) - 60.0) < 1e-3,
                f"{x:g} km / 2.5 h = {x/2.5:g} km/h (must equal 60).",
            ),
            150.0,
        ),
        code_task(
            "easy_sum_evens",
            False,
            "Write a Python function `def sum_evens(nums):` returning the sum of all even integers in `nums`. Put code in a ```python``` block.",
            "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0",
            "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0\nassert sum_evens([-2, 0, 5]) == -2",
        ),
        code_task(
            "easy_count_vowels",
            False,
            "Write a Python function `def count_vowels(s):` returning the count of vowels (a, e, i, o, u, case-insensitive) in string `s`. Put code in a ```python``` block.",
            "assert count_vowels('Hello') == 2\nassert count_vowels('') == 0",
            "assert count_vowels('Hello World') == 3\nassert count_vowels('') == 0\nassert count_vowels('AEIOUxyz') == 5",
        ),
        code_task(
            "easy_factorial",
            False,
            "Write a Python function `def factorial(n):` returning n! for non-negative integer `n`. Put code in a ```python``` block.",
            "assert factorial(0) == 1\nassert factorial(5) == 120",
            "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120",
        ),
    ]


# =============================================================================
# 9. Active Inference Episode Controller & Checkpoint Persistence
# =============================================================================

@dataclass
class StepTrace:
    step: int
    action: ActionType
    temperature: float
    llm_entropy: float
    logit_margin: float
    rep_ratio: float
    draft_status: float
    recon_err: float
    temporal_err: float
    gen_energy: float
    delta_e: float
    rls_val: float
    rls_scale: float
    alpha: float
    do_bias: float
    cf_hint: str
    text: str


class ActiveInferenceAgent:
    def __init__(self, obs_dim: int = 20, max_steps: int = 6, seed: int = 42) -> None:
        self.obs_dim = obs_dim
        self.arch = [obs_dim, 12, 6]
        self.manifold = ResonanceManifold(
            arch=self.arch,
            num_actions=len(ALL_ACTIONS),
            action_dim=len(ALL_ACTIONS) + 1,
            alpha=0.04,
            seed=seed,
        )
        self.rls = RLS(dimension=self.arch[-1], initial_variance=1.0, forgetting_factor=0.995)
        self.pace = PaceController(initial_alpha=0.04, min_alpha=0.008, max_alpha=0.14, window=48)
        self.causal = CausalEngine(max_rows=300)
        self.cf_estimator = CounterfactualEstimator(
            num_actions=len(ALL_ACTIONS),
            control_dim=len(CausalEngine.CONTROL_COLS),
        )
        self.mcts = CausalMCTS(
            manifold=self.manifold,
            rls=self.rls,
            causal=self.causal,
            cf_estimator=self.cf_estimator,
            max_steps=max_steps,
            seed=seed,
        )
        self.max_steps = max_steps
        self.episodes_seen = 0

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "ActiveInferenceAgent":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Checkpoint {path} is not an ActiveInferenceAgent")
        return obj

    def run_episode(
        self,
        env,
        initial_outcome: StepOutcome,
        learn: bool = True,
    ) -> Tuple[bool, float, List[StepTrace]]:
        self.manifold.reset_state(reset_precision=False)
        outcome = initial_outcome

        self.manifold.settle(outcome.observation, advance_temporal=False)
        cur_gen_energy = self.manifold.generative_prediction_energy()

        traces: List[StepTrace] = []
        episode_records: List[Tuple[np.ndarray, np.ndarray, ActionType, float, float]] = []

        for step in range(self.max_steps):
            recon_err = self.manifold.reconstruction_error()
            temporal_err, _ = self.manifold.temporal_error()
            pred_energy = self.manifold.prediction_energy()

            alpha, _, _ = self.pace.update(recon_err)
            self.manifold.set_alpha(alpha)

            z_top = self.manifold.top_state()
            rls_pred = self.rls.predict(z_top)
            controls = np.array([
                outcome.llm_entropy,
                outcome.logit_margin,
                recon_err,
                temporal_err,
                rls_pred.scale,
                outcome.draft_status,
                outcome.rep_ratio,
            ], dtype=np.float64)

            explore_temp = 0.9 if (learn and self.episodes_seen < 12) else 0.0
            action, mcts_stats = self.mcts.search(
                root_z=z_top,
                current_controls=controls,
                cur_step=step,
                cur_pred_energy=pred_energy,
                has_candidate=outcome.has_candidate,
                iterations=45,
                explore_temp=explore_temp,
            )
            spec = ACTION_SPECS[action]
            do_bias = mcts_stats.get(action, {}).get("do_bias", 0.0)

            if step == 0:
                self.manifold.advance_temporal_state()

            prev_draft_status = outcome.draft_status
            prev_rep_ratio = outcome.rep_ratio
            next_outcome = env.step(action)

            # Settle next observation BEFORE learn() so delta_E is measured under fixed W & precision
            self.manifold.settle(
                next_outcome.observation,
                prev_action_idx=int(action),
                prev_action_vec=encode_action_vec(action),
                advance_temporal=False,
            )
            next_gen_energy = self.manifold.generative_prediction_energy()
            raw_delta_e = cur_gen_energy - next_gen_energy
            epistemic_delta_r = 0.30 * math.tanh(raw_delta_e / max(0.25, cur_gen_energy))

            trace = StepTrace(
                step=step,
                action=action,
                temperature=spec.temperature,
                llm_entropy=outcome.llm_entropy,
                logit_margin=outcome.logit_margin,
                rep_ratio=outcome.rep_ratio,
                draft_status=outcome.draft_status,
                recon_err=recon_err,
                temporal_err=temporal_err,
                gen_energy=cur_gen_energy,
                delta_e=raw_delta_e,
                rls_val=rls_pred.value,
                rls_scale=rls_pred.scale,
                alpha=alpha,
                do_bias=do_bias,
                cf_hint="",
                text=outcome.text,
            )
            traces.append(trace)

            is_final = next_outcome.done or (step + 1 >= self.max_steps)
            if is_final:
                if not next_outcome.done:
                    next_outcome = env.step(ActionType.STOP)
                    self.manifold.settle(
                        next_outcome.observation,
                        prev_action_idx=int(ActionType.STOP),
                        prev_action_vec=encode_action_vec(ActionType.STOP),
                        advance_temporal=False,
                    )

                trace.text = f"{trace.text}\n  -> FINAL: {next_outcome.text}"
                solved = bool(next_outcome.solved) if next_outcome.solved is not None else False
                terminal_val = 1.0 if solved else -1.0
                step_r = terminal_val - self.mcts.step_cost
                episode_records.append((z_top, controls, action, spec.temperature, step_r))

                if learn:
                    plasticity = 1.0 if solved else 0.15
                    self.manifold.learn(
                        prev_action_idx=int(action),
                        prev_action_vec=encode_action_vec(action),
                        plasticity_scale=plasticity,
                    )

                    gamma = 0.90
                    n_rec = len(episode_records)
                    returns = [0.0] * n_rec
                    running = 0.0
                    for idx in range(n_rec - 1, -1, -1):
                        running = episode_records[idx][4] + gamma * running
                        returns[idx] = running

                    for idx, (rec_z, rec_ctrl, rec_act, rec_temp, _) in enumerate(episode_records):
                        ret = returns[idx]
                        self.rls.observe(rec_z, ret)
                        row = np.zeros(CausalEngine.ROW_DIM, dtype=np.float64)
                        row[0:len(CausalEngine.CONTROL_COLS)] = rec_ctrl
                        row[CausalEngine.TREATMENT_OFFSET + int(rec_act)] = 1.0
                        row[CausalEngine.TEMP_COL] = rec_temp
                        row[CausalEngine.TARGET_COL] = ret
                        self.causal.append_row(row)

                        best_cf_act: Optional[ActionType] = None
                        best_cf_val = -1e9
                        for alt in ALL_ACTIONS:
                            if alt == rec_act:
                                continue
                            cf_val, cf_prec, ready = self.causal.abductive_counterfactual(row, alt)
                            if ready:
                                self.cf_estimator.observe(rec_ctrl, alt, cf_val, cf_prec)
                                if cf_val > best_cf_val:
                                    best_cf_val = cf_val
                                    best_cf_act = alt
                        if best_cf_act is not None:
                            traces[idx].cf_hint = f"cf:{ACTION_SPECS[best_cf_act].name}={best_cf_val:+.2f}"

                self.episodes_seen += 1
                return solved, returns[0] if learn else terminal_val, traces

            # Epistemic information-gain reward (catching errors or breaking locks is rewarded!)
            if action == ActionType.INSPECT:
                if abs(prev_draft_status) > 0.1:
                    info_reward = -0.18  # Redundant inspect on unchanged draft
                elif next_outcome.verifier_signal >= 0.9:
                    info_reward = +0.25  # Confirmed valid draft
                elif next_outcome.verifier_signal <= -0.9:
                    info_reward = +0.12  # Useful diagnostic: caught error!
                else:
                    info_reward = -0.05
                step_r = info_reward - self.mcts.step_cost
            else:
                unlock_bonus = 0.0
                if prev_rep_ratio > 0.65 and next_outcome.rep_ratio < 0.35:
                    unlock_bonus += 0.20  # Broke out of repetition lock
                if prev_draft_status < -0.5 and action in (ActionType.EXPLORE, ActionType.CHALLENGE) and next_outcome.rep_ratio < 0.70:
                    unlock_bonus += 0.12  # Attempted revision after failure
                step_r = epistemic_delta_r + unlock_bonus - self.mcts.step_cost

            episode_records.append((z_top, controls, action, spec.temperature, step_r))

            if learn:
                plasticity = 0.20 if next_outcome.verifier_signal < 0 else 1.0
                self.manifold.learn(
                    prev_action_idx=int(action),
                    prev_action_vec=encode_action_vec(action),
                    plasticity_scale=plasticity,
                )
            else:
                self.manifold.advance_temporal_state()

            cur_gen_energy = next_gen_energy
            outcome = next_outcome

        return False, -1.0, traces


# =============================================================================
# 10. Runners (sim, hf-bench, hf)
# =============================================================================

def run_greedy_baseline(env: SimulatedTrapLLM, episodes: int) -> Tuple[float, float]:
    wins = 0
    trap_wins = 0
    traps = 0
    for _ in range(episodes):
        init = env.reset_episode()
        is_trap = bool(init.meta.get("is_trap", 0.0))
        traps += int(is_trap)
        env.step(ActionType.EXPLOIT)
        out = env.step(ActionType.STOP)
        if out.solved:
            wins += 1
            if is_trap:
                trap_wins += 1
    return wins / episodes, trap_wins / max(1, traps)


def print_trace(title: str, traces: List[StepTrace]) -> None:
    print(f"\n--- {title} ---")
    hdr = (
        f"{'step':>4} {'action':<9} {'T':>4} {'H_llm':>5} {'rep':>4} {'chk':>4} "
        f"{'recon':>5} {'t_err':>5} {'E_gen':>6} {'dE':>6} {'rls_v':>6} {'rls_s':>5} "
        f"{'alpha':>5} {'do(a)':>6} {'cf_alt':<14}"
    )
    print(hdr)
    print("-" * len(hdr))
    for t in traces:
        snippet = t.text.replace("\n", " ")[:120]
        print(
            f"{t.step:>4} {ACTION_SPECS[t.action].name:<9} {t.temperature:>4.2f} "
            f"{t.llm_entropy:>5.2f} {t.rep_ratio:>4.2f} {t.draft_status:>+4.1f} "
            f"{t.recon_err:>5.2f} {t.temporal_err:>5.2f} {t.gen_energy:>6.2f} "
            f"{t.delta_e:>+6.2f} {t.rls_val:>+6.2f} {t.rls_scale:>5.2f} "
            f"{t.alpha:>5.3f} {t.do_bias:>+6.2f} {t.cf_hint:<14} | {snippet}"
        )


def run_simulation(episodes: int, seed: int, load_path: Optional[str], save_path: Optional[str]) -> None:
    baseline_env = SimulatedTrapLLM(seed=seed)
    base_acc, base_trap = run_greedy_baseline(baseline_env, episodes)

    env = SimulatedTrapLLM(seed=seed)
    agent = ActiveInferenceAgent.load(load_path) if load_path else ActiveInferenceAgent(
        obs_dim=SimulatedTrapLLM.OBS_DIM, max_steps=6, seed=seed
    )

    history: List[Tuple[bool, bool, bool, List[StepTrace]]] = []
    for _ in range(episodes):
        init = env.reset_episode()
        is_trap = bool(init.meta["is_trap"])
        solved, _, traces = agent.run_episode(env, init, learn=True)
        left_traj = any(t.action in (ActionType.EXPLORE, ActionType.CHALLENGE, ActionType.INSPECT) for t in traces)
        history.append((is_trap, solved, left_traj, traces))

    if save_path:
        agent.save(save_path)

    def summarize(rows: List[Tuple[bool, bool, bool, List[StepTrace]]]) -> Dict[str, float]:
        n = len(rows)
        traps = [r for r in rows if r[0]]
        easy = [r for r in rows if not r[0]]
        return {
            "acc": sum(r[1] for r in rows) / max(1, n),
            "trap_acc": sum(r[1] for r in traps) / max(1, len(traps)),
            "easy_acc": sum(r[1] for r in easy) / max(1, len(easy)),
            "trap_escape_try": sum(r[2] for r in traps) / max(1, len(traps)),
            "easy_direct_stop": sum(not r[2] for r in easy) / max(1, len(easy)),
            "avg_steps": sum(len(r[3]) for r in rows) / max(1, n),
        }

    early = summarize(history[: min(20, len(history))])
    late = summarize(history[-min(25, len(history)) :])

    print("\n=== Active Inference Predictive Coding LLM Simulation ===")
    print(f"Baseline Greedy (EXPLOIT -> STOP): overall={base_acc:.1%} | trap_acc={base_trap:.1%}")
    print(
        f"Active Inference (Early):          overall={early['acc']:.1%} | "
        f"trap_acc={early['trap_acc']:.1%} | easy_acc={early['easy_acc']:.1%} | "
        f"left_traj_on_trap={early['trap_escape_try']:.1%} | avg_steps={early['avg_steps']:.2f}"
    )
    print(
        f"Active Inference (Late):           overall={late['acc']:.1%} | "
        f"trap_acc={late['trap_acc']:.1%} | easy_acc={late['easy_acc']:.1%} | "
        f"left_traj_on_trap={late['trap_escape_try']:.1%} | direct_on_easy={late['easy_direct_stop']:.1%} | "
        f"avg_steps={late['avg_steps']:.2f}"
    )

    late_traps = [r for r in history[-25:] if r[0]]
    late_easy = [r for r in history[-25:] if not r[0]]
    if late_traps:
        print_trace("Sample Late DECEPTIVE TRAP Episode", late_traps[-1][3])
    if late_easy:
        print_trace("Sample Late EASY Episode", late_easy[-1][3])


def run_hf_bench(
    model_name: str,
    passes: int,
    max_steps: int,
    max_tokens: int,
    seed: int,
    load_path: Optional[str],
    save_path: Optional[str],
) -> None:
    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed)
    tasks = build_hf_benchmark_tasks()
    agent = ActiveInferenceAgent.load(load_path) if load_path else ActiveInferenceAgent(
        obs_dim=TransformersLLMBackend.OBS_DIM, max_steps=max_steps, seed=seed
    )

    rng = random.Random(seed)
    results: List[Tuple[str, bool, bool, List[StepTrace]]] = []

    for p in range(passes):
        order = list(tasks)
        rng.shuffle(order)
        for task in order:
            init = backend.reset_episode(
                prompt=task.prompt,
                verifier_fn=task.inspect_fn,
                grade_fn=task.grade_fn,
            )
            solved, ret, traces = agent.run_episode(backend, init, learn=True)
            results.append((task.name, task.is_trap, solved, traces))
            actions_str = " -> ".join(ACTION_SPECS[t.action].name for t in traces)
            print(f"[pass {p+1}/{passes}] {task.name:<20} trap={str(task.is_trap):<5} solved={str(solved):<5} ret={ret:+.2f} | {actions_str}")

    if save_path:
        agent.save(save_path)
        print(f"\nSaved warmed-up controller checkpoint to {save_path} (episodes_seen={agent.episodes_seen})")

    total_acc = sum(r[2] for r in results) / max(1, len(results))
    traps = [r for r in results if r[1]]
    easy = [r for r in results if not r[1]]
    print(
        f"\n=== HF Benchmark Summary ({model_name}) ===\n"
        f"Overall: {total_acc:.1%} ({sum(r[2] for r in results)}/{len(results)}) | "
        f"Traps: {sum(r[2] for r in traps)}/{len(traps)} | Easy: {sum(r[2] for r in easy)}/{len(easy)}"
    )
    if results:
        print_trace(f"Last Episode Trace ({results[-1][0]})", results[-1][3])


def run_hf_single(
    model_name: str,
    prompt: str,
    max_steps: int,
    max_tokens: int,
    seed: int,
    load_path: Optional[str],
    save_path: Optional[str],
    learn: bool,
) -> None:
    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed)
    if load_path:
        agent = ActiveInferenceAgent.load(load_path)
        print(f"Loaded checkpoint {load_path} (episodes_seen={agent.episodes_seen})")
    else:
        agent = ActiveInferenceAgent(obs_dim=TransformersLLMBackend.OBS_DIM, max_steps=max_steps, seed=seed)

    init = backend.reset_episode(prompt)
    _, _, traces = agent.run_episode(backend, init, learn=learn)
    if save_path and learn:
        agent.save(save_path)

    print_trace(f"HuggingFace Run ({model_name})", traces)
    print("\n=== Final Working Draft ===")
    print(backend.current_draft)


def main() -> None:
    parser = argparse.ArgumentParser(description="Active Inference / Predictive Coding LLM Loop")
    parser.add_argument("--mode", choices=["sim", "hf-bench", "hf"], default="sim")
    parser.add_argument("--episodes", type=int, default=80, help="Episodes in sim mode")
    parser.add_argument("--passes", type=int, default=2, help="Passes over verifiable task suite in hf-bench mode")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--prompt",
        type=str,
        default="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many dollars does the ball cost? End with FINAL: <number>.",
    )
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--load", type=str, default=None, help="Load warmed-up agent checkpoint (.pkl)")
    parser.add_argument("--save", type=str, default=None, help="Save trained agent checkpoint (.pkl)")
    parser.add_argument("--eval-only", action="store_true", help="Disable learning in hf single-prompt mode")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "sim":
        run_simulation(args.episodes, args.seed, args.load, args.save)
    elif args.mode == "hf-bench":
        run_hf_bench(args.model, args.passes, args.max_steps, args.max_tokens, args.seed, args.load, args.save)
    else:
        run_hf_single(args.model, args.prompt, args.max_steps, args.max_tokens, args.seed, args.load, args.save, not args.eval_only)


if __name__ == "__main__":
    main()