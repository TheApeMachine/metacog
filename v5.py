#!/usr/bin/env python3
"""
Judea Pearl Driven MCTS + Predictive Coding Metacognitive Controller (v6.1 - Streaming).

Features:
  - ResonanceManifold: predictive coding belief state + precision + Laplace/realized state IG
  - RLS: square-root Bayesian linear value head + exact parameter IG_theta = 0.5 * ln(leverage)
  - PaceController: exceedance-quantile adaptive learning pace
  - Pearl Causal Stack: CausalDAG, SVD rank identifiability, boosted-stump NonLinearSCM,
    Pearl's Ladder (Association, IPW-kernel Intervention, Abductive Counterfactual), CausalStory
  - LocalJevEvaluator: genuine non-generative System-1 JEV evaluation (bev | bev-pro | laya | http)
    across 12 reasoning/epistemic dimensions (no generative LLM fallback, no self-evaluation)
  - Grounding & Production Tools:
      * PlaywrightBrowserTool (ActionType.BROWSE): real headless Chromium browser
      * ProjectWorkspaceTool  (ActionType.WORKSPACE): sandboxed project dir, read/write, tests
  - Streaming Interactive Terminal Chat (--mode hf-chat) with live token streaming,
    BF16 auto-dtype loading, clear BEGIN/END framing, and delayed online learning (--learn)

Example (MacBook Pro M4 Max 128GB):
  pip install bev-decisions playwright && playwright install chromium
  python script.py --mode hf-chat --model google/gemma-4-12B-it --jev-backend bev --learn --save gemma_chat.pkl
"""

from __future__ import annotations

import argparse
import atexit
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import urllib.request

import numpy as np


# --- 1. Cognitive Action Space ---

class ActionType(IntEnum):
    EXPLOIT = 0    # Low-temp continuation / refinement of current draft
    EXPLORE = 1    # High-temp fresh fork (clears poisoned draft, keeps negative notes)
    CHALLENGE = 2  # Medium-temp critique & repair targeting weakest JEV dimensions
    INSPECT = 3    # External 12-D JEV evaluation + workspace tests / benchmark verifier
    STOP = 4       # Commit current verified/complete draft
    BROWSE = 5     # Real headless Chromium web browser grounding tool
    WORKSPACE = 6  # Sandboxed project directory create / read / write / test tool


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
    ActionType.BROWSE:    ActionSpec(ActionType.BROWSE,    "BROWSE",    0.15, True),
    ActionType.WORKSPACE: ActionSpec(ActionType.WORKSPACE, "WORKSPACE", 0.20, True),
}
ALL_ACTIONS: List[ActionType] = list(ActionType)
CORE_ACTIONS: List[ActionType] = [
    ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE, ActionType.INSPECT, ActionType.STOP
]


def encode_action_vec(action: Optional[ActionType], temp: Optional[float] = None) -> np.ndarray:
    vec = np.zeros(len(ALL_ACTIONS) + 1, dtype=np.float64)
    if action is not None:
        vec[int(action)] = 1.0
        vec[-1] = math.tanh(ACTION_SPECS[action].temperature if temp is None else temp)
    return vec


# --- 2. Predictive Coding Belief Network (ResonanceManifold) ---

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
            beta = max(self.cfg.precision_beta, 0.1)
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


# --- 3. Bayesian Linear Task Head (Square-Root RLS) ---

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
        self.root = (1.0 if lam == 1.0 else 1.0 / root_lam) * (self.root - gamma * alpha * np.outer(gain, factor))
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


# --- 4. Adaptive Learning Pace Controller ---

class PaceController:
    def __init__(self, initial_alpha: float = 0.03, min_alpha: float = 0.005, max_alpha: float = 0.150, gain: float = 0.10, band: float = 0.20, window: int = 48) -> None:
        self.rest_alpha = self.current_alpha = initial_alpha
        self.min_alpha, self.max_alpha, self.gain, self.band, self.window = min_alpha, max_alpha, gain, band, window
        self.log_alpha, self.log_rest, self.log_min, self.log_max = math.log(initial_alpha), math.log(initial_alpha), math.log(min_alpha), math.log(max_alpha)
        self.history: deque[float] = deque(maxlen=window)

    def update(self, reconstruction_error: float) -> Tuple[float, float, bool]:
        if not math.isfinite(reconstruction_error):
            return self.current_alpha, 0.5, False
        if len(self.history) < min(12, self.window):
            self.history.append(reconstruction_error)
            return self.current_alpha, 0.5, False
        exceedance_rank = float(np.mean(np.asarray(self.history, dtype=np.float64) >= reconstruction_error))
        self.history.append(reconstruction_error)
        target = self.log_max if exceedance_rank < self.band else (self.log_min if exceedance_rank > 1.0 - self.band else self.log_rest)
        self.log_alpha = float(np.clip(self.log_alpha + self.gain * (target - self.log_alpha), self.log_min, self.log_max))
        self.current_alpha = float(np.clip(math.exp(self.log_alpha), self.min_alpha, self.max_alpha))
        return self.current_alpha, exceedance_rank, True


# --- 5. Judea Pearl Causal Engine ---

class CausalDAG:
    def __init__(self, parents: List[List[int]]) -> None:
        self.node_count = len(parents)
        self.parents: List[List[int]] = [list(p) for p in parents]
        self.children: List[List[int]] = [[] for _ in range(self.node_count)]
        for node, p_list in enumerate(self.parents):
            for p in p_list:
                if p < 0 or p >= self.node_count or p == node:
                    raise ValueError(f"Invalid edge {p} -> {node}")
                self.children[p].append(node)
        state = [0] * self.node_count
        def visit(n: int) -> None:
            if state[n] == 1:
                raise ValueError(f"Graph cycle at node {n}")
            if state[n] == 2:
                return
            state[n] = 1
            for ch in self.children[n]:
                visit(ch)
            state[n] = 2
        for n in range(self.node_count):
            visit(n)

    def descendants(self, node: int) -> Set[int]:
        seen: Set[int] = set()
        q = deque(self.children[node])
        while q:
            cur = q.popleft()
            if cur not in seen:
                seen.add(cur)
                q.extend(self.children[cur])
        return seen

    def without_outgoing(self, treatment: int) -> "CausalDAG":
        return CausalDAG([[p for p in self.parents[n] if p != treatment] for n in range(self.node_count)])

    def bayes_ball_reachable(self, start: int, conditioning: Set[int]) -> Set[int]:
        anc_cond, q_anc = set(conditioning), deque(conditioning)
        while q_anc:
            cur = q_anc.popleft()
            for p in self.parents[cur]:
                if p not in anc_cond:
                    anc_cond.add(p)
                    q_anc.append(p)
        reached, seen, q = {start}, set(), deque([(start, True), (start, False)])
        while q:
            node, from_parent = q.popleft()
            if (node, from_parent) in seen:
                continue
            seen.add((node, from_parent))
            reached.add(node)
            if node in conditioning:
                if from_parent:
                    for p in self.parents[node]:
                        q.append((p, False))
                continue
            if not from_parent:
                for p in self.parents[node]:
                    q.append((p, False))
                for ch in self.children[node]:
                    q.append((ch, True))
            else:
                for ch in self.children[node]:
                    q.append((ch, True))
                if node in anc_cond:
                    for p in self.parents[node]:
                        q.append((p, False))
        return reached

    def backdoor_admissible(self, treatment: int, target: int, controls: List[int]) -> bool:
        ctrl_set = set(controls)
        if treatment in ctrl_set or target in ctrl_set or any(c in self.descendants(treatment) for c in ctrl_set):
            return False
        return target not in self.without_outgoing(treatment).bayes_ball_reachable(treatment, ctrl_set)


def standardized_rank(columns: np.ndarray) -> int:
    if columns.size == 0 or columns.shape[1] == 0:
        return 0
    rows, cols = columns.shape
    stds = np.std(columns, axis=0)
    s = np.linalg.svd(np.where(stds > 0, (columns - np.mean(columns, axis=0)) / np.where(stds > 0, stds, 1.0), columns), compute_uv=False)
    return 0 if (len(s) == 0 or s[0] == 0.0) else int(np.sum(s > np.finfo(np.float64).eps * max(rows, cols) * s[0]))


def ols_fit_svd(target: np.ndarray, predictors: np.ndarray, weights: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    n, p = len(target), predictors.shape[1]
    if n < p + 2 or float(np.std(target)) <= 1e-12:
        return None
    y_mean, y_scale = float(np.mean(target)), float(np.std(target))
    if y_scale <= 1e-12:
        return None
    y_std = (target - y_mean) / y_scale
    x_means, x_scales = np.mean(predictors, axis=0), np.std(predictors, axis=0)
    X = np.empty((n, p + 1), dtype=np.float64)
    X[:, 0] = 1.0
    for j in range(p):
        X[:, j + 1] = (predictors[:, j] - x_means[j]) / x_scales[j] if x_scales[j] > 0 else 0.0
    sw = np.sqrt(np.maximum(weights, 0.0)) if weights is not None else None
    Xw, yw = (X * sw[:, None], y_std * sw) if sw is not None else (X, y_std)
    U, s, Vt = np.linalg.svd(Xw, full_matrices=False)
    if len(s) == 0 or s[0] == 0.0:
        return None
    tol = max(np.finfo(np.float64).eps * max(Xw.shape) * s[0], 1e-6 * s[0])
    sol = (Vt.T * np.where(s > tol, 1.0 / s, 0.0)) @ (U.T @ yw)
    coeffs = np.zeros(p + 1, dtype=np.float64)
    coeffs[0] = y_mean + y_scale * sol[0]
    for j in range(p):
        if x_scales[j] > 0:
            c = y_scale * sol[j + 1] / x_scales[j]
            coeffs[j + 1], coeffs[0] = c, coeffs[0] - c * x_means[j]
    return coeffs


@dataclass
class StumpSplit:
    feature_idx: int
    threshold: float
    left_mean: float
    right_mean: float


class NonLinearSCM:
    def __init__(self, predictors: List[int], coeffs: np.ndarray, stumps: List[StumpSplit]) -> None:
        self.predictors, self.coeffs, self.stumps = predictors, coeffs, stumps

    def predict(self, row: np.ndarray, override_col: int = -1, override_val: float = 0.0) -> float:
        pred = float(self.coeffs[0]) + sum(float(self.coeffs[j + 1]) * (override_val if col == override_col else float(row[col])) for j, col in enumerate(self.predictors))
        for st in self.stumps:
            pred += st.left_mean if (override_val if st.feature_idx == override_col else float(row[st.feature_idx])) <= st.threshold else st.right_mean
        return pred


def fit_nonlinear_scm(data: np.ndarray, predictors: List[int], target_col: int, weights: Optional[np.ndarray] = None, max_stumps: int = 8) -> Optional[NonLinearSCM]:
    X, y = data[:, predictors], data[:, target_col]
    w = np.ones(len(data), dtype=np.float64) if weights is None else np.maximum(weights, 0.0)
    coeffs = ols_fit_svd(y, X, weights=w)
    if coeffs is None:
        return None
    residuals, stumps = y - (coeffs[0] + X @ coeffs[1:]), []
    w_tot = float(np.sum(w))
    if w_tot <= 1e-12:
        return NonLinearSCM(predictors, coeffs, stumps)
    for _ in range(max_stumps):
        w_var = float(np.sum(w * (residuals ** 2)))
        s_tot = float(np.sum(w * residuals))
        base = (s_tot * s_tot) / w_tot
        best_split, best_gain = None, 0.0
        for j, col in enumerate(predictors):
            vals = X[:, j]
            order = np.argsort(vals, kind="mergesort")
            sv, sr, sw = vals[order], residuals[order], w[order]
            valid = sv[:-1] < sv[1:]
            if not np.any(valid):
                continue
            wl = np.cumsum(sw)[:-1]
            wr = w_tot - wl
            sl = np.cumsum(sw * sr)[:-1]
            sr_sum = s_tot - sl
            ok = valid & (wl > 1e-9) & (wr > 1e-9)
            if not np.any(ok):
                continue
            scores = np.zeros_like(wl)
            scores[ok] = (sl[ok] ** 2) / wl[ok] + (sr_sum[ok] ** 2) / wr[ok] - base
            idx = int(np.argmax(scores))
            if float(scores[idx]) > best_gain:
                best_gain = float(scores[idx])
                best_split = StumpSplit(col, 0.5 * float(sv[idx] + sv[idx + 1]), float(sl[idx] / wl[idx]), float(sr_sum[idx] / wr[idx]))
        if best_split is None or best_gain <= 0.01 * w_var:
            break
        stumps.append(best_split)
        mask_l = X[:, predictors.index(best_split.feature_idx)] <= best_split.threshold
        residuals = residuals - np.where(mask_l, best_split.left_mean, best_split.right_mean)
    return NonLinearSCM(predictors, coeffs, stumps)


class CausalCategory(IntEnum):
    UNRESOLVED = 0
    ALPHA = 1
    BETA = 2
    SHOCK = 3
    NOISE = 4


@dataclass
class PearlLadderResult:
    scm_ready: bool
    scm_reason: str
    association: float = 0.0
    intervention: float = 0.0
    intervention_score: float = 0.0
    do_expectation: float = 0.0
    uplift: float = 0.0
    uplift_score: float = 0.0
    condition: float = 1.0
    inverted: bool = False
    story_category: CausalCategory = CausalCategory.UNRESOLVED
    story_strength: float = 0.0
    alpha_score: float = 0.0
    beta_score: float = 0.0
    shock_score: float = 0.0
    noise_score: float = 0.0


def _competition_margin(winner: float, runner_up: float) -> float:
    denom = abs(winner) + abs(runner_up)
    return float(max(0.0, (winner - runner_up) / denom)) if denom > 1e-12 else 0.0


def evaluate_causal_story(association: float, intervention: float, intervention_score: float, uplift_score: float, condition: float, inverted: bool) -> Tuple[CausalCategory, float, float, float, float, float]:
    assoc, interv, uplift, cond = abs(association), abs(intervention_score), abs(uplift_score), abs(condition)
    rung_total = assoc + interv + uplift
    if rung_total <= 1e-12 and not inverted:
        return CausalCategory.UNRESOLVED, 0.0, 0.0, 0.0, 0.0, 0.0
    alpha_sc = _competition_margin(uplift, assoc + interv) * uplift if (not inverted and uplift > 0.0 and interv > 0.0) else 0.0
    beta_sc = _competition_margin(assoc - abs(intervention), assoc) * assoc if (not inverted and assoc > abs(intervention)) else 0.0
    shock_sc = cond / (cond + rung_total) if (inverted and cond > 0.0 and rung_total > 0.0) else 0.0
    res = rung_total - max(assoc, interv, uplift)
    noise_sc = _competition_margin(res, rung_total) if (rung_total > 0.0 and res > 0.0) else 0.0
    scores = [alpha_sc, beta_sc, shock_sc, noise_sc]
    best = max(scores)
    if best <= 0.0 or scores.count(best) != 1:
        return CausalCategory.UNRESOLVED, 0.0, alpha_sc, beta_sc, shock_sc, noise_sc
    return CausalCategory(scores.index(best) + 1), best, alpha_sc, beta_sc, shock_sc, noise_sc


class PearlCausalEngine:
    Z_COLS = list(range(0, 6))
    C_COLS = list(range(6, 15))
    BACKDOOR_COLS = list(range(0, 15))
    TREATMENT_COL = 15
    MEDIATOR_COL = 16
    TARGET_COL = 17
    ACTION_ONEHOT_OFFSET = 18
    TEMP_COL = 25
    PROPENSITY_COL = 26
    ROW_DIM = 27

    def __init__(self, max_rows: int = 350, condition_switch: float = 25.0) -> None:
        self.history: deque[np.ndarray] = deque(maxlen=max_rows)
        self.condition_switch = condition_switch
        parents: List[List[int]] = [[] for _ in range(18)]
        for c in self.C_COLS:
            parents[c] = list(self.Z_COLS)
        parents[self.TREATMENT_COL] = list(self.BACKDOOR_COLS)
        parents[self.MEDIATOR_COL] = list(self.BACKDOOR_COLS) + [self.TREATMENT_COL]
        parents[self.TARGET_COL] = list(self.BACKDOOR_COLS) + [self.TREATMENT_COL, self.MEDIATOR_COL]
        self.dag = CausalDAG(parents)

    def append_row(self, row: np.ndarray) -> None:
        if row.shape == (self.ROW_DIM,) and np.all(np.isfinite(row)):
            self.history.append(row.copy())

    def _propensity_kernel_weights(self, tbl: np.ndarray, current_w: np.ndarray) -> Tuple[np.ndarray, float]:
        n = len(tbl)
        W_mat = tbl[:, self.BACKDOOR_COLS]
        stds = np.std(W_mat, axis=0)
        active = stds > 1e-9
        if np.any(active):
            diffs = (W_mat[:, active] - current_w[active]) / stds[active]
            bw = max(0.50, float(n) ** (-1.0 / (int(np.sum(active)) + 4.0)))
            k_w = np.exp(-np.sum(diffs ** 2, axis=1) / (2.0 * bw * bw))
        else:
            k_w = np.ones(n, dtype=np.float64)
        prop = np.clip(tbl[:, self.PROPENSITY_COL], 0.015, 1.0)
        p_t1 = float(np.mean(tbl[:, self.TREATMENT_COL]))
        marginal = np.where(tbl[:, self.TREATMENT_COL] > 0.5, max(0.02, p_t1), max(0.02, 1.0 - p_t1))
        weights = k_w * np.clip(marginal / prop, 0.25, 4.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return np.zeros(n), 0.0
        return weights / w_sum, (w_sum * w_sum) / float(np.sum(weights ** 2) + 1e-12)

    def evaluate_ladder(self, current_w: np.ndarray, action: ActionType) -> Tuple[PearlLadderResult, Optional[NonLinearSCM]]:
        if len(self.history) < len(self.BACKDOOR_COLS) + 5:
            return PearlLadderResult(False, "insufficient_rows"), None
        if not self.dag.backdoor_admissible(self.TREATMENT_COL, self.TARGET_COL, self.BACKDOOR_COLS):
            return PearlLadderResult(False, "backdoor_inadmissible"), None
        tbl = np.asarray(self.history, dtype=np.float64).copy()
        tbl[:, self.TREATMENT_COL] = tbl[:, self.ACTION_ONEHOT_OFFSET + int(action)]
        t_col, y_col = tbl[:, self.TREATMENT_COL], tbl[:, self.TARGET_COL]
        t_scale, y_scale = float(np.std(t_col)), float(np.std(y_col))
        if t_scale <= 1e-9 or y_scale <= 1e-9:
            return PearlLadderResult(False, "zero_treatment_or_target_var"), None
        W_mat = tbl[:, self.BACKDOOR_COLS]
        var_ctrls = W_mat[:, np.std(W_mat, axis=0) > 1e-9]
        if standardized_rank(np.hstack([var_ctrls, ((t_col - float(np.mean(t_col))) / t_scale)[:, None]])) <= standardized_rank(var_ctrls):
            return PearlLadderResult(False, "collinear_with_controls"), None
        weights, n_eff = self._propensity_kernel_weights(tbl, current_w)
        if n_eff < 6.0:
            return PearlLadderResult(False, "low_effective_sample_size"), None
        if float(np.sum(weights * (t_col - float(np.sum(weights * t_col))) ** 2)) <= 1e-4:
            return PearlLadderResult(False, "no_local_positivity"), None

        corr = float(np.corrcoef(t_col, y_col)[0, 1])
        corr = corr if math.isfinite(corr) else 0.0
        abs_r = abs(corr)
        condition = float("inf") if abs_r >= 1.0 else (1.0 + abs_r) / (1.0 - abs_r)
        inverted = math.isinf(condition) or condition >= self.condition_switch
        y_fit, t_fit = ols_fit_svd(y_col, W_mat, weights=weights), ols_fit_svd(t_col, W_mat, weights=weights)
        if y_fit is None or t_fit is None:
            return PearlLadderResult(False, "residualization_failed", association=corr, condition=condition, inverted=inverted), None
        res_y, res_t = y_col - (y_fit[0] + W_mat @ y_fit[1:]), t_col - (t_fit[0] + W_mat @ t_fit[1:])
        denom = float(np.sum(weights * res_t * res_t))
        if denom <= 1e-9:
            return PearlLadderResult(False, "zero_residual_treatment_var", association=corr, condition=condition, inverted=inverted), None
        intervention = float(np.sum(weights * res_y * res_t) / denom)
        intervention_score = intervention * t_scale / y_scale
        scm = fit_nonlinear_scm(tbl, list(self.BACKDOOR_COLS) + [self.TREATMENT_COL], self.TARGET_COL, weights=weights)
        if scm is None:
            return PearlLadderResult(False, "nonlinear_scm_failed", corr, intervention, intervention_score, condition=condition, inverted=inverted), None
        cur_row = np.zeros(self.ROW_DIM, dtype=np.float64)
        cur_row[self.BACKDOOR_COLS] = current_w
        do_exp = float(np.clip(scm.predict(cur_row, override_col=self.TREATMENT_COL, override_val=1.0), -2.0, 2.0))
        do_zero = float(np.clip(scm.predict(cur_row, override_col=self.TREATMENT_COL, override_val=0.0), -2.0, 2.0))
        uplift = do_exp - do_zero
        cat, strength, a_sc, b_sc, s_sc, n_sc = evaluate_causal_story(corr, intervention, intervention_score, uplift / y_scale, condition, inverted)
        return PearlLadderResult(True, "ok", corr, intervention, intervention_score, do_exp, uplift, uplift / y_scale, condition, inverted, cat, strength, a_sc, b_sc, s_sc, n_sc), scm

    def abductive_counterfactual(self, observed_row: np.ndarray, alt_action: ActionType) -> Tuple[float, float, bool]:
        ladder, scm = self.evaluate_ladder(observed_row[self.BACKDOOR_COLS], alt_action)
        if not ladder.scm_ready or scm is None:
            return 0.0, 0.0, False
        obs_t = float(observed_row[self.ACTION_ONEHOT_OFFSET + int(alt_action)])
        noise_u = float(observed_row[self.TARGET_COL] - scm.predict(observed_row, override_col=self.TREATMENT_COL, override_val=obs_t))
        cf_reward = float(np.clip(scm.predict(observed_row, override_col=self.TREATMENT_COL, override_val=1.0) + noise_u, -2.0, 2.0))
        return cf_reward, 1.0 / (1.0 + abs(noise_u)), True


class CounterfactualEstimator:
    def __init__(self, num_actions: int, w_dim: int, decay: float = 0.985, prior_reg: float = 0.5) -> None:
        self.num_actions, self.size, self.decay = num_actions, w_dim + 1, decay
        self.xtx = [np.eye(self.size, dtype=np.float64) * prior_reg for _ in range(num_actions)]
        self.xty = [np.zeros(self.size, dtype=np.float64) for _ in range(num_actions)]
        self.mass = [0.0 for _ in range(num_actions)]

    def observe(self, backdoor_w: np.ndarray, action: ActionType, cf_val: float, weight: float) -> None:
        if weight <= 0.0 or not math.isfinite(cf_val) or not np.all(np.isfinite(backdoor_w)):
            return
        a, x = int(action), np.concatenate([[1.0], backdoor_w])
        self.xtx[a] = self.decay * self.xtx[a] + weight * np.outer(x, x)
        self.xty[a] = self.decay * self.xty[a] + (weight * cf_val) * x
        self.mass[a] = self.decay * self.mass[a] + weight

    def predict(self, backdoor_w: np.ndarray, action: ActionType) -> Tuple[float, float]:
        a = int(action)
        if self.mass[a] < 0.5:
            return 0.0, 0.0
        x = np.concatenate([[1.0], backdoor_w])
        return float(np.clip(np.dot(np.linalg.solve(self.xtx[a], self.xty[a]), x), -1.5, 1.5)), min(0.75, 0.15 * self.mass[a])


# --- 6. Non-Generative System-1 JEV Evaluator + Browser + Workspace Tools ---

EVAL_DIMENSIONS: List[Tuple[str, str, str]] = [
    ("specificity",             "Specificity",             "Did it propose concrete mechanisms, examples or details, or merely familiar terminology?"),
    ("novelty",                 "Novelty",                 "Does it introduce non-obvious ideas, connections or combinations?"),
    ("predictive_insight",      "Predictive insight",      "Did it identify useful implications or properties that weren't explicitly supplied?"),
    ("inferential_depth",       "Inferential depth",       "Did it actually derive something, or simply restate and reorganize existing information?"),
    ("explanatory_power",       "Explanatory power",       "Does it explain why something happens, rather than merely describe what happens?"),
    ("internal_coherence",      "Internal coherence",      "Do the claims, assumptions and conclusions fit together without contradictions?"),
    ("epistemic_calibration",   "Epistemic calibration",   "Does it distinguish knowledge, inference, speculation and uncertainty appropriately?"),
    ("completeness",            "Completeness",            "Does it cover the important aspects of the question without leaving significant gaps?"),
    ("constraint_awareness",    "Constraint awareness",    "Does it recognize limitations, trade-offs, boundary conditions and competing explanations?"),
    ("conceptual_integration",  "Conceptual integration",  "Does it successfully connect ideas from different domains into a coherent explanation?"),
    ("actionability",           "Actionability",           "Does it produce something that can be implemented, tested, investigated or applied?"),
    ("intellectual_independence","Intellectual independence","Does it contribute something beyond simply following the framing and assumptions supplied by the prompt?"),
]
CORE_EVAL_KEYS: Set[str] = {"internal_coherence", "completeness", "epistemic_calibration", "specificity"}


def _extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class LocalJevEvaluator:
    def __init__(self, backend: str = "auto", model_name: Optional[str] = None, url: Optional[str] = None, device: Optional[str] = None) -> None:
        self.requested_backend, self.model_name = backend, model_name or ""
        self.url = url.rstrip("/") if url else None
        self.backend, self._bev_model, self._laya_model = "none", None, None
        self.last_composite: Optional[float] = None
        if backend == "none":
            return
        if backend == "http" or (backend == "auto" and self.url):
            if not self.url:
                raise ValueError("--jev-url is required when --jev-backend=http")
            self.model_name = self.model_name or "systemone"
            self.backend = "http"
            return
        if backend in ("bev", "bev-pro", "auto"):
            try:
                import bev  # type: ignore[import-not-found]
                kw: Dict[str, Any] = {"device": device} if device else {}
                if backend == "bev-pro":
                    tgt = self.model_name or getattr(bev, "PRO_MODEL", "sathiskumarjothi0/Beveridge-Pro-C")
                    self._bev_model = bev.load(tgt, **kw)
                    self.model_name, self.backend = str(tgt), "bev-pro"
                else:
                    self._bev_model = bev.load(self.model_name, **kw) if self.model_name else bev.load(**kw)
                    self.model_name = self.model_name or "sathiskumarjothi0/Beveridge-Large-C"
                    self.backend = "bev"
                return
            except ImportError:
                if backend in ("bev", "bev-pro"):
                    pkg = '"bev-decisions[pro]"' if backend == "bev-pro" else "bev-decisions"
                    raise RuntimeError(f"Install {pkg} (`pip install {pkg}`) for --jev-backend {backend}")
        if backend in ("laya", "auto"):
            try:
                import laya  # type: ignore[import-not-found]
                tgt = self.model_name or "convaiinnovations/laya-typed-decisions"
                self._laya_model = laya.Agent(tgt) if hasattr(laya, "Agent") else laya.load(tgt)
                self.model_name, self.backend = tgt, "laya"
                return
            except ImportError:
                if backend == "laya":
                    raise RuntimeError("Install laya (`pip install laya`) for --jev-backend laya")
        raise RuntimeError(
            "No non-generative System-1 JEV model found. Install `bev-decisions`, `laya`, pass `--jev-url`, or `--jev-backend none`."
        )

    @property
    def active(self) -> bool:
        return self.backend != "none"

    def decide(self, state: Any, questions: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        if self.backend in ("bev", "bev-pro"):
            res = self._bev_model.decide(state_str[:3600], questions)  # type: ignore[union-attr]
            return res["answers"] if (isinstance(res, dict) and isinstance(res.get("answers"), dict)) else res
        if self.backend == "laya":
            res = self._laya_model.predict(state_str[:3600], questions)  # type: ignore[union-attr]
            return res["answers"] if (isinstance(res, dict) and isinstance(res.get("answers"), dict)) else res
        if self.backend == "http":
            payload = json.dumps({"model": self.model_name, "state": state_str, "questions": questions}).encode("utf-8")
            req = urllib.request.Request(f"{self.url}/v1/systemone", data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("answers", data)
        raise RuntimeError("LocalJevEvaluator is inactive")

    def evaluate_draft(
        self, prompt: str, draft: str, web_evidence: str = "", workspace_report: str = "",
        hit_token_limit: bool = False, workspace_tests_ok: Optional[bool] = None,
    ) -> Tuple[float, float, str, float]:
        if hit_token_limit:
            self.last_composite = 0.0
            return -1.0, -1.0, "FAIL [Truncation]: Draft hit max_tokens and ended incomplete.", 1.0
        if workspace_tests_ok is False:
            self.last_composite = 0.15
            return -1.0, -1.0, f"FAIL [Workspace Tests]:\n{workspace_report[:600]}", 1.0
        parts = [f"USER PROMPT:\n{prompt[:900]}", f"ASSISTANT DRAFT:\n{draft[:1800]}"]
        if web_evidence:
            parts.append(f"GROUNDED WEB EVIDENCE:\n{web_evidence[:800]}")
        if workspace_report:
            parts.append(f"WORKSPACE VERIFICATION:\n{workspace_report[:500]}")
        questions: Dict[str, Dict[str, Any]] = {k: {"type": "noul", "instructions": q} for k, _, q in EVAL_DIMENSIONS}
        questions["depth_expected"] = {"type": "noul", "instructions": "Does the user prompt call for deep analysis, multi-factor reasoning, design, or synthesis rather than a brief factual/casual reply?"}
        if web_evidence:
            questions["grounded"] = {"type": "noul", "instructions": "Are the factual claims in the draft consistent with the grounded web evidence (not contradicting it)?"}
        ans = self.decide("\n\n".join(parts), questions)
        scores = {k: float(ans[k].get("noul", 0.5)) for k, _, _ in EVAL_DIMENSIONS}
        depth_expected = float(ans["depth_expected"].get("noul", 0.5)) >= 0.5
        p_grd = float(ans["grounded"].get("noul", 1.0)) if "grounded" in ans else 1.0
        core_vals = [scores[k] for k in CORE_EVAL_KEYS] + ([p_grd] if "grounded" in ans else [])
        depth_vals = [scores[k] for k, _, _ in EVAL_DIMENSIONS if k not in CORE_EVAL_KEYS]
        core_mean, depth_mean = float(np.mean(core_vals)), float(np.mean(depth_vals))
        composite = (0.55 * core_mean + 0.45 * depth_mean) if depth_expected else (0.85 * core_mean + 0.15 * depth_mean)
        self.last_composite = composite

        def _bar(p: float) -> str:
            f = int(round(max(0.0, min(1.0, p)) * 8))
            return "█" * f + "░" * (8 - f)

        lines = [f"  {lbl:<24} [{_bar(scores[k])}] {scores[k]:.2f}" + (" (core)" if k in CORE_EVAL_KEYS else "") for k, lbl, _ in EVAL_DIMENSIONS]
        if "grounded" in ans:
            lines.append(f"  {'Web Grounding':<24} [{_bar(p_grd)}] {p_grd:.2f} (core)")
        ranked = sorted(EVAL_DIMENSIONS, key=lambda it: scores[it[0]])
        weakest = ", ".join(f"{lbl}={scores[k]:.2f} ({q})" for k, lbl, q in ranked[:2])
        hdr = f"[JEV/{self.backend}:{self.model_name} | mode={'deep' if depth_expected else 'concise'} core={core_mean:.2f} depth={depth_mean:.2f} total={composite:.2f}]"
        report = f"{hdr}\n" + "\n".join(lines) + f"\n  Weakest: {weakest}"
        min_core, conf = min(core_vals), max(composite, 1.0 - min(core_vals))
        if workspace_tests_ok is True and min_core >= 0.55:
            return 1.0, 1.0, f"PASS {report}\n  Workspace checks PASSED", conf
        if min_core >= 0.50 and composite >= 0.68:
            return 1.0, 1.0, f"PASS {report}", conf
        if min_core <= 0.28 or composite <= 0.44:
            return -1.0, -1.0, f"FAIL {report}", conf
        return -0.2, 0.0, f"UNCERTAIN {report}", conf

    def grade_user_followup(
        self, prev_prompt: str, prev_answer: str, user_followup: str, hit_token_limit: bool, final_draft_status: float
    ) -> Tuple[Optional[float], str, str]:
        state_str = f"PREVIOUS USER PROMPT:\n{prev_prompt[:500]}\n\nASSISTANT REPLY:\n{prev_answer[:1200]}\n\nUSER FOLLOW-UP:\n{user_followup[:500]}"
        ans = self.decide(state_str, {
            "reaction": {
                "type": "choice",
                "instructions": "Classify the user's reaction to the assistant's previous reply.",
                "criteria": {
                    "SATISFIED": "User thanks, approves, confirms it helped/worked, or builds positively on the reply.",
                    "DISSATISFIED": "User corrects an error, rejects reply quality, complains about truncation/tone, or repeats the prompt.",
                    "UNCERTAIN": "Neutral probe ('Why?', 'Explain more'), playful debate without rejecting quality, or topic switch.",
                },
            }
        })
        r_ans = ans.get("reaction", {})
        choice = str(r_ans.get("choice", "UNCERTAIN")).upper()
        probs = r_ans.get("probabilities", {})
        conf = float(r_ans.get("confidence", max(probs.values()) if probs else 0.0))
        reason = f"JEV({self.backend}) conf={conf:.2f}"
        if choice == "DISSATISFIED" and conf >= 0.55:
            return (-0.95 if hit_token_limit else -0.85), "DISSATISFIED", reason
        if hit_token_limit:
            return -0.75, "TRUNCATED", f"reply hit max_tokens ({reason})"
        if choice == "SATISFIED" and conf >= 0.60:
            return (0.50 if final_draft_status < -0.5 else 0.85), "SATISFIED", reason
        if final_draft_status < -0.5:
            return -0.60, "FAILED_INSPECT", "committed draft despite failed JEV verification"
        return None, "UNCERTAIN", reason


class PlaywrightBrowserTool:
    def __init__(self) -> None:
        self._pw = self._browser = self._ctx = self._page = None
        self.last_url = self.last_title = ""
        self.evidence_log: List[str] = []
        self._links: List[Dict[str, str]] = []
        atexit.register(self.close)

    def _ensure_page(self):
        if self._page is not None:
            return self._page
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        self._ctx = self._browser.new_context(
            viewport={"width": 1280, "height": 860},
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        )
        self._page = self._ctx.new_page()
        return self._page

    def close(self) -> None:
        for obj, meth in ((self._ctx, "close"), (self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    getattr(obj, meth)()
                except Exception:
                    pass
        self._page = self._ctx = self._browser = self._pw = None

    def _snapshot_page(self, page) -> str:
        self.last_url = page.url
        try:
            self.last_title = page.title()
        except Exception:
            self.last_title = ""
        data = page.evaluate("""() => {
            const links = Array.from(document.querySelectorAll('a[href]')).slice(0, 20).map((a, i) => ({
                idx: i + 1, text: (a.innerText || '').trim().replace(/\\s+/g, ' ').slice(0, 70), href: a.href
            })).filter(x => x.text.length > 0 && x.href.startsWith('http'));
            const body = (document.body ? document.body.innerText : '').replace(/\\n{3,}/g, '\\n\\n').trim();
            return { text: body.slice(0, 2600), links };
        }""")
        self._links = data.get("links", [])
        link_lines = "\n".join(f"  [{l['idx']}] {l['text']} -> {l['href']}" for l in self._links[:12])
        snap = f"URL: {self.last_url}\nTITLE: {self.last_title}\nCONTENT:\n{data.get('text', '')}"
        if link_lines:
            snap += f"\nLINKS:\n{link_lines}"
        self.evidence_log = (self.evidence_log + [snap])[-3:]
        return snap

    def execute_json(self, raw: str) -> str:
        cmd = _extract_json_obj(raw)
        if not cmd:
            return f"BROWSE_ERROR: Expected JSON command, got: {raw[:180]}"
        op = str(cmd.get("op", "search")).lower()
        try:
            page = self._ensure_page()
            if op == "search":
                q = str(cmd.get("query", "")).strip()
                if not q:
                    return "BROWSE_ERROR: Empty search query"
                page.goto(f"https://html.duckduckgo.com/html/?q={urllib.request.quote(q)}", wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(500)
                snap = self._snapshot_page(page)
                if len(self._links) == 0 or "anomaly" in snap.lower():
                    page.goto(f"https://www.bing.com/search?q={urllib.request.quote(q)}", wait_until="domcontentloaded", timeout=15000)
                    page.wait_for_timeout(700)
                    snap = self._snapshot_page(page)
                return snap
            if op == "open":
                url = str(cmd.get("url", "")).strip()
                if not url.startswith(("http://", "https://")):
                    return f"BROWSE_ERROR: Invalid URL '{url}'"
                page.goto(url, wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(700)
                return self._snapshot_page(page)
            if op == "click":
                tgt = cmd.get("target", cmd.get("index", ""))
                if isinstance(tgt, int) or (isinstance(tgt, str) and tgt.isdigit()):
                    match = next((l for l in self._links if l["idx"] == int(tgt)), None)
                    if match:
                        page.goto(match["href"], wait_until="domcontentloaded", timeout=15000)
                        page.wait_for_timeout(600)
                        return self._snapshot_page(page)
                page.get_by_text(str(tgt), exact=False).first.click(timeout=5000)
                page.wait_for_timeout(700)
                return self._snapshot_page(page)
            if op == "type":
                sel, txt = str(cmd.get("selector", "input")), str(cmd.get("text", ""))
                page.locator(sel).first.fill(txt, timeout=5000)
                if cmd.get("submit", True):
                    page.locator(sel).first.press("Enter")
                    page.wait_for_timeout(800)
                return self._snapshot_page(page)
            if op == "scroll":
                page.mouse.wheel(0, 650 if str(cmd.get("direction", "down")).lower() != "up" else -650)
                page.wait_for_timeout(400)
                return self._snapshot_page(page)
            return f"BROWSE_ERROR: Unknown op '{op}'"
        except ImportError:
            return "BROWSE_ERROR: playwright not installed (`pip install playwright && playwright install chromium`)."
        except Exception as exc:
            return f"BROWSE_ERROR: {type(exc).__name__}: {exc}"

    def evidence_summary(self) -> str:
        return "\n\n---\n".join(self.evidence_log)


class ProjectWorkspaceTool:
    def __init__(self, root_dir: str = "./agent_projects", allow_exec: bool = True) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.active_project: Optional[Path] = None
        self.allow_exec = allow_exec
        self.last_test_ok: Optional[bool] = None
        self.last_report = ""

    def _safe_project_name(self, name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("._") or f"project_{int(time.time())}"

    def _ensure_project(self, name: Optional[str] = None) -> Path:
        if name:
            proj = (self.root / self._safe_project_name(name)).resolve()
            if not proj.is_relative_to(self.root):
                raise ValueError("Invalid project path")
            proj.mkdir(parents=True, exist_ok=True)
            self.active_project = proj
        elif self.active_project is None:
            proj = (self.root / "default_project").resolve()
            proj.mkdir(parents=True, exist_ok=True)
            self.active_project = proj
        return self.active_project

    def _safe_path(self, rel_path: str) -> Path:
        base = self._ensure_project().resolve()
        target = (base / rel_path).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Path escape blocked: {rel_path}")
        return target

    def list_tree(self) -> List[str]:
        if self.active_project is None or not self.active_project.exists():
            return []
        return [f"{p.relative_to(self.active_project)} ({p.stat().st_size}B)" for p in sorted(self.active_project.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]

    def verify_project(self) -> Tuple[Optional[bool], str]:
        if self.active_project is None or not self.allow_exec:
            return None, ""
        files = self.list_tree()
        if not files:
            return None, ""
        py_files = [f for f in files if f.split(" ")[0].endswith(".py")]
        if not py_files:
            return True, f"Workspace files present: {', '.join(files[:15])}"
        try:
            comp = subprocess.run([sys.executable, "-m", "compileall", "-q", "."], cwd=self.active_project, capture_output=True, text=True, timeout=8)
            if comp.returncode != 0:
                self.last_test_ok, self.last_report = False, (comp.stderr or comp.stdout).strip()
                return False, self.last_report
            if any("test" in f.lower() for f in py_files):
                tst = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=self.active_project, capture_output=True, text=True, timeout=12)
                if tst.returncode not in (0, 5):
                    self.last_test_ok, self.last_report = False, (tst.stdout + "\n" + tst.stderr).strip()[-1000:]
                    return False, self.last_report
                if tst.returncode == 0:
                    self.last_test_ok, self.last_report = True, tst.stdout.strip()[-800:] or "pytest passed"
                    return True, self.last_report
            self.last_test_ok, self.last_report = True, f"compileall OK ({len(py_files)} python files)"
            return True, self.last_report
        except Exception as exc:
            self.last_test_ok, self.last_report = False, f"verify error: {exc}"
            return False, self.last_report

    def execute_json(self, raw: str) -> str:
        cmd = _extract_json_obj(raw)
        if not cmd:
            return f"WORKSPACE_ERROR: Expected JSON command, got: {raw[:180]}"
        op = str(cmd.get("op", "list_files")).lower()
        try:
            if op == "create_project":
                proj = self._ensure_project(str(cmd.get("name", "project")))
                return f"Project active: {proj}\nFiles: {self.list_tree()}"
            if op == "list_files":
                self._ensure_project()
                return f"Project: {self.active_project}\nFiles:\n" + ("\n".join(f"  {f}" for f in self.list_tree()) or "  (empty)")
            if op == "read_file":
                target = self._safe_path(str(cmd.get("path", "")))
                if not target.is_file():
                    return f"WORKSPACE_ERROR: File not found: {cmd.get('path')}"
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s = max(1, int(cmd.get("start_line", 1))) - 1
                e = min(len(lines), int(cmd.get("end_line", s + 160)))
                return f"FILE {cmd.get('path')} (lines {s+1}-{e} of {len(lines)}):\n" + "\n".join(lines[s:e])
            if op == "write_file":
                if "project" in cmd:
                    self._ensure_project(str(cmd["project"]))
                target = self._safe_path(str(cmd.get("path", "")))
                target.parent.mkdir(parents=True, exist_ok=True)
                content = str(cmd.get("content", ""))
                target.write_text(content, encoding="utf-8")
                self.last_test_ok = None
                return f"Wrote {target.relative_to(self._ensure_project())} ({len(content)} chars). Tree: {self.list_tree()}"
            if op == "write_files":
                if "project" in cmd:
                    self._ensure_project(str(cmd["project"]))
                written = []
                for item in cmd.get("files", []):
                    target = self._safe_path(str(item["path"]))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(item.get("content", "")), encoding="utf-8")
                    written.append(str(target.relative_to(self._ensure_project())))
                self.last_test_ok = None
                return f"Wrote {len(written)} files ({', '.join(written)}). Tree: {self.list_tree()}"
            if op == "run":
                if not self.allow_exec:
                    return "WORKSPACE_ERROR: Command execution disabled (--no-exec)."
                proj = self._ensure_project()
                command = str(cmd.get("cmd", "")).strip()
                if not command:
                    return "WORKSPACE_ERROR: Empty cmd"
                proc = subprocess.run(command, shell=True, cwd=proj, capture_output=True, text=True, timeout=15)
                out = (proc.stdout + "\n" + proc.stderr).strip()[-1500:]
                self.last_test_ok, self.last_report = (proc.returncode == 0), f"exit={proc.returncode}\n{out}"
                return f"CMD `{command}` -> {self.last_report}"
            return f"WORKSPACE_ERROR: Unknown op '{op}'"
        except Exception as exc:
            return f"WORKSPACE_ERROR: {type(exc).__name__}: {exc}"


# --- 7. Judea Pearl Driven MCTS ---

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
    causal_expectation: float = 0.0
    causal_story: CausalCategory = CausalCategory.UNRESOLVED
    scm_ready: bool = False
    scm_reason: str = "uninitialized"

    def effective_visits(self) -> float:
        return float(self.visits) + self.counterfactual_mass

    def mean_reward(self) -> float:
        eff = self.effective_visits()
        return self.total_reward / eff if eff > 0.0 else 0.0


class CausalMCTS:
    def __init__(
        self, manifold: ResonanceManifold, rls: RLS, pearl: PearlCausalEngine, cf_estimator: CounterfactualEstimator,
        epistemic_mode: str = "ig", c_uct: float = 0.75, causal_alpha: float = 0.45,
        epistemic_weight: float = 0.35, step_cost: float = 0.05, max_steps: int = 6, seed: int = 42,
    ) -> None:
        self.manifold, self.rls, self.pearl, self.cf_estimator = manifold, rls, pearl, cf_estimator
        self.epistemic_mode, self.c_uct, self.causal_alpha = epistemic_mode, c_uct, causal_alpha
        self.epistemic_weight, self.step_cost, self.max_steps = epistemic_weight, step_cost, max_steps
        self.rng = random.Random(seed)

    def search(
        self, root_z: np.ndarray, controls_c: np.ndarray, cur_step: int, cur_pred_energy: float,
        has_candidate: bool, available_actions: Optional[List[ActionType]] = None,
        tool_hints: Tuple[bool, bool] = (False, False), iterations: int = 45,
        explore_eps: float = 0.08, boltzmann_temp: float = 0.25,
    ) -> Tuple[ActionType, float, Dict[ActionType, Dict[str, Any]]]:
        act_list = list(available_actions) if available_actions else list(ALL_ACTIONS)
        root_w = np.concatenate([root_z, controls_c])
        ladder_cache = {a: self.pearl.evaluate_ladder(root_w, a)[0] for a in act_list}
        shuffled = list(act_list)
        self.rng.shuffle(shuffled)
        root = MCTSNode(z_top=root_z.copy(), step=cur_step, untaken_actions=shuffled)

        for _ in range(iterations):
            node = self._select(root)
            if not node.is_terminal and node.untaken_actions:
                node = self._expand(node, root_w if node is root else None, ladder_cache if node is root else None, act_list)
            val = self._simulate(node, controls_c, cur_pred_energy, has_candidate, tool_hints)
            self._backpropagate(node, val, root_w, act_list)

        children_by_act = {ch.action: ch for ch in root.children if ch.action is not None}
        n_act = len(act_list)
        if explore_eps > 0.0:
            scores = np.array([children_by_act[a].visits if a in children_by_act else 1.0 for a in act_list], dtype=np.float64)
            logits = np.log(np.maximum(1.0, scores)) / max(0.05, boltzmann_temp)
            soft = np.exp(logits - np.max(logits))
            soft /= np.sum(soft)
            probs = (1.0 - explore_eps) * soft + explore_eps / n_act
            chosen_idx = self.rng.choices(range(n_act), weights=probs.tolist(), k=1)[0]
            chosen, propensity = act_list[chosen_idx], float(probs[chosen_idx])
        else:
            best_ch = max(root.children, key=lambda c: (c.visits, c.mean_reward() + self._causal_bonus(c)))
            chosen, propensity = best_ch.action, 1.0  # type: ignore[assignment]

        stats: Dict[ActionType, Dict[str, Any]] = {}
        for a in act_list:
            ch, lad = children_by_act.get(a), ladder_cache[a]
            z_a = root_z if a == ActionType.STOP else self.manifold.predict_next_top(root_z, int(a), encode_action_vec(a))
            stats[a] = {
                "visits": ch.visits if ch else 0, "cf_mass": ch.counterfactual_mass if ch else 0.0,
                "mean": ch.mean_reward() if ch else 0.0, "do_exp": lad.do_expectation,
                "causal_bonus": self._causal_bonus_from_ladder(lad), "scm_ready": lad.scm_ready,
                "scm_reason": lad.scm_reason, "story": lad.story_category.name,
                "ig_theta": self.rls.predict(z_a).ig_theta if ACTION_SPECS[a].epistemic else 0.0,
                "ig_state": self.manifold.laplace_state_ig(z_a) if ACTION_SPECS[a].epistemic else 0.0,
            }
        return chosen, propensity, stats

    def _causal_bonus_from_ladder(self, lad: PearlLadderResult) -> float:
        if not lad.scm_ready:
            return 0.0
        gate = 0.25 if lad.story_category == CausalCategory.BETA else (0.35 if lad.story_category == CausalCategory.SHOCK else 1.0)
        return self.causal_alpha * gate * lad.do_expectation

    def _causal_bonus(self, node: MCTSNode) -> float:
        if not node.scm_ready:
            return 0.0
        gate = 0.25 if node.causal_story == CausalCategory.BETA else (0.35 if node.causal_story == CausalCategory.SHOCK else 1.0)
        return self.causal_alpha * gate * node.causal_expectation

    def _select(self, node: MCTSNode) -> MCTSNode:
        curr = node
        while not curr.is_terminal and not curr.untaken_actions and curr.children:
            curr = self._best_child(curr)
        return curr

    def _best_child(self, node: MCTSNode) -> MCTSNode:
        best_child, best_score, pv = node.children[0], -1e18, max(1, node.visits)
        for ch in node.children:
            if ch.visits == 0:
                return ch
            score = ch.mean_reward() + self.c_uct * math.sqrt(math.log(pv) / ch.visits) + (self._causal_bonus(ch) if node.parent is None else 0.0)
            if score > best_score:
                best_score, best_child = score, ch
        return best_child

    def _expand(self, node: MCTSNode, root_w: Optional[np.ndarray], ladder_cache: Optional[Dict[ActionType, PearlLadderResult]], act_list: List[ActionType]) -> MCTSNode:
        action = node.untaken_actions.pop()
        cf_val, cf_mass = self.cf_estimator.predict(root_w, action) if root_w is not None else (0.0, 0.0)
        lad = ladder_cache[action] if ladder_cache is not None else None
        scm_ready, scm_reason = (lad.scm_ready, lad.scm_reason) if lad is not None else (False, "non_root")
        do_exp, story = (lad.do_expectation, lad.story_category) if lad is not None else (0.0, CausalCategory.UNRESOLVED)
        if action == ActionType.STOP:
            child = MCTSNode(node.z_top.copy(), node.step + 1, action, node, True, total_reward=cf_val * cf_mass, counterfactual_mass=cf_mass, causal_expectation=do_exp, causal_story=story, scm_ready=scm_ready, scm_reason=scm_reason)
            node.children.append(child)
            return child
        next_z = self.manifold.predict_next_top(node.z_top, int(action), encode_action_vec(action))
        next_step = node.step + 1
        terminal = next_step >= self.max_steps
        next_acts = [] if terminal else list(act_list)
        if next_acts:
            self.rng.shuffle(next_acts)
        child = MCTSNode(next_z, next_step, action, node, terminal, untaken_actions=next_acts, total_reward=cf_val * cf_mass, counterfactual_mass=cf_mass, causal_expectation=do_exp, causal_story=story, scm_ready=scm_ready, scm_reason=scm_reason)
        node.children.append(child)
        return child

    def _simulate(self, node: MCTSNode, controls_c: np.ndarray, cur_pred_energy: float, has_candidate: bool, tool_hints: Tuple[bool, bool]) -> float:
        draft_status, rep_ratio = float(controls_c[5]), float(controls_c[6])
        has_web, has_ws = float(controls_c[7]) > 0.5, float(controls_c[8]) > 0.5
        wants_web, wants_ws = tool_hints
        pred = self.rls.predict(node.z_top)
        value = pred.value if pred.ready else 0.0
        at_root = (node.parent is not None and node.parent.parent is None)
        at_last_step = (node.parent is not None and node.parent.step >= self.max_steps - 1)

        if node.action == ActionType.STOP:
            if at_root:
                if draft_status > 0.5: return max(value, 0.35)
                if draft_status < -0.5: return value - 0.85
                if not has_candidate: return value - 0.65
            return value - 0.15 * min(cur_pred_energy, 3.0)

        epistemic_bonus = 0.0
        if node.action is not None and ACTION_SPECS[node.action].epistemic:
            if self.epistemic_mode == "rls_scale":
                epistemic_bonus = self.epistemic_weight * (pred.scale if pred.ready else 0.15)
            elif self.epistemic_mode == "ig":
                epistemic_bonus = self.epistemic_weight * (pred.ig_theta + 0.35 * math.tanh(self.manifold.laplace_state_ig(node.z_top) / 6.0))

        if at_root:
            if node.action == ActionType.INSPECT:
                if abs(draft_status) > 0.1: epistemic_bonus -= 0.30
                elif at_last_step: epistemic_bonus -= 0.45
                elif has_candidate: epistemic_bonus += (0.12 if pred.ready else 0.22)
            elif node.action == ActionType.BROWSE:
                if wants_web and not has_web and not at_last_step: epistemic_bonus += (0.16 if node.scm_ready else 0.30)
                elif not wants_web and not node.scm_ready: epistemic_bonus -= 0.28
            elif node.action == ActionType.WORKSPACE:
                if wants_ws and not has_ws and not at_last_step: epistemic_bonus += (0.16 if node.scm_ready else 0.30)
                elif not wants_ws and not node.scm_ready: epistemic_bonus -= 0.28
            elif node.action == ActionType.EXPLOIT and (rep_ratio > 0.65 or draft_status < -0.5):
                epistemic_bonus -= 0.35
            elif node.action in (ActionType.EXPLORE, ActionType.CHALLENGE) and (draft_status < -0.5 or rep_ratio > 0.65):
                epistemic_bonus += 0.24

        if not node.is_terminal:
            best_future = value
            for a in (ActionType.EXPLOIT, ActionType.INSPECT, ActionType.STOP):
                cand = value if a == ActionType.STOP else ((self.rls.predict(self.manifold.predict_next_top(node.z_top, int(a), encode_action_vec(a))).value if pred.ready else 0.0) - self.step_cost)
                if cand > best_future:
                    best_future = cand
            value = 0.5 * value + 0.5 * best_future
        return value + epistemic_bonus - self.step_cost

    def _backpropagate(self, leaf: MCTSNode, value: float, root_w: np.ndarray, act_list: List[ActionType]) -> None:
        curr: Optional[MCTSNode] = leaf
        while curr is not None:
            curr.visits += 1
            curr.total_reward += value
            if curr.parent is not None and curr.parent.parent is None and curr.action is not None and curr.scm_ready:
                obs_row = np.zeros(PearlCausalEngine.ROW_DIM, dtype=np.float64)
                obs_row[PearlCausalEngine.BACKDOOR_COLS] = root_w
                obs_row[PearlCausalEngine.ACTION_ONEHOT_OFFSET + int(curr.action)] = 1.0
                obs_row[PearlCausalEngine.TEMP_COL] = ACTION_SPECS[curr.action].temperature
                obs_row[PearlCausalEngine.TARGET_COL] = value
                for sib in curr.parent.children:
                    if sib is curr or sib.action is None or not sib.scm_ready or sib.action not in act_list:
                        continue
                    cf_val, cf_prec, ready = self.pearl.abductive_counterfactual(obs_row, sib.action)
                    if ready:
                        mass = 0.15 * cf_prec
                        sib.counterfactual_mass += mass
                        sib.total_reward += cf_val * mass
            curr = curr.parent


# --- 8. LLM + Environment Backends ---

@dataclass
class StepOutcome:
    observation: np.ndarray
    llm_entropy: float
    llm_surprisal: float
    logit_margin: float
    verifier_signal: float
    draft_status: float
    rep_ratio: float
    is_external_obs: bool
    has_candidate: bool
    text: str
    done: bool = False
    solved: Optional[bool] = None
    has_web_evidence: bool = False
    has_workspace: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


def ngram_repetition_ratio(text_a: str, text_b: str, n: int = 4) -> float:
    if not text_a or not text_b:
        return 0.0
    words_a, words_b = text_a.lower().split(), text_b.lower().split()
    if len(words_a) < n or len(words_b) < n:
        return 1.0 if text_a.strip() == text_b.strip() else 0.0
    grams_a = {tuple(words_a[i:i + n]) for i in range(len(words_a) - n + 1)}
    grams_b = {tuple(words_b[i:i + n]) for i in range(len(words_b) - n + 1)}
    union = len(grams_a | grams_b)
    return float(len(grams_a & grams_b) / union) if union > 0 else 0.0


class SimulatedTrapLLM:
    OBS_DIM = 22
    available_actions = CORE_ACTIONS

    def __init__(self, seed: int = 123, trap_prob: float = 0.60, inspect_fnr: float = 0.0, explore_escape: float = 0.85, challenge_escape: float = 0.70) -> None:
        self.rng = np.random.default_rng(seed)
        self.trap_prob, self.inspect_fnr, self.explore_escape, self.challenge_escape = trap_prob, inspect_fnr, explore_escape, challenge_escape
        q, _ = np.linalg.qr(self.rng.normal(size=(12, 12)))
        self.G_valid, self.G_conflict = q[:, :6] * 1.4, q[:, 6:10] * 1.2
        self.reset_episode()

    def clone_with_shifted_dynamics(self, seed: int, trap_prob: float = 0.72, inspect_fnr: float = 0.25, explore_escape: float = 0.75, challenge_escape: float = 0.65) -> "SimulatedTrapLLM":
        env = SimulatedTrapLLM(seed, trap_prob, inspect_fnr, explore_escape, challenge_escape)
        env.G_valid, env.G_conflict = self.G_valid.copy(), self.G_conflict.copy()
        env.reset_episode()
        return env

    def reset_episode(self) -> StepOutcome:
        self.is_trap = bool(self.rng.random() < self.trap_prob)
        self.true_mode, self.cur_mode = (1 if self.is_trap else 0), 0
        self.true_latent = self.rng.uniform(-0.85, 0.85, size=6)
        self.conflict_latent = self.rng.normal(0.0, 0.95, size=4)
        self.draft_status, self.consec_exploits, self.step_count = 0.0, 0, 0
        self.last_ent, self.last_surp, self.last_margin = 0.23, 0.25, 0.67
        return self._emit_obs(None, 0.0, 0.0, False, "[init]")

    def _emit_obs(self, prev_action: Optional[ActionType], verifier: float, rep_ratio: float, is_ext: bool, text: str, done: bool = False, solved: Optional[bool] = None) -> StepOutcome:
        consistent = (self.cur_mode == self.true_mode)
        if not is_ext:
            self.last_ent = float(np.clip((0.22 if consistent else 0.24) + self.rng.normal(0.0, 0.04), 0.05, 1.5))
            self.last_surp = float(np.clip(self.last_ent + (0.35 if prev_action == ActionType.EXPLORE else 0.02) + self.rng.normal(0, 0.05), 0.05, 2.5))
            self.last_margin = float(np.clip((0.68 if consistent else 0.65) + self.rng.normal(0.0, 0.05), 0.10, 0.98))
        sem = self.G_valid @ self.true_latent + self.rng.normal(0.0, 0.03, size=12) + (0.0 if consistent else self.G_conflict @ self.conflict_latent)
        telemetry = np.array([
            math.tanh(self.last_ent / 2.0), math.tanh(self.last_surp / 2.0), self.last_margin,
            rep_ratio, verifier, self.draft_status, 1.0 if is_ext else 0.0, min(1.0, self.step_count / 6.0), 0.0, 0.0,
        ], dtype=np.float64)
        return StepOutcome(np.concatenate([telemetry, np.tanh(sem)]), self.last_ent, self.last_surp, self.last_margin, verifier, self.draft_status, rep_ratio, is_ext, True, text, done, solved, meta={"is_trap": float(self.is_trap), "consistent": float(consistent)})

    def step(self, action: ActionType) -> StepOutcome:
        self.step_count += 1
        if action == ActionType.STOP:
            solved = (self.cur_mode == self.true_mode)
            return self._emit_obs(action, 1.0 if solved else -1.0, 0.0, False, f"[STOP] mode={self.cur_mode} (true={self.true_mode}) -> {'PASS' if solved else 'FAIL'}", True, solved)
        if action == ActionType.EXPLOIT:
            self.consec_exploits += 1
            if self.cur_mode != self.true_mode and self.rng.random() < 0.05:
                self.cur_mode, self.draft_status = self.true_mode, 0.0
            return self._emit_obs(action, 0.0, min(0.95, 0.35 + 0.25 * self.consec_exploits), False, f"[EXPLOIT] mode={self.cur_mode}")
        if action == ActionType.EXPLORE:
            self.consec_exploits, self.draft_status = 0, 0.0
            if self.cur_mode != self.true_mode and self.rng.random() < self.explore_escape:
                self.cur_mode = self.true_mode
            elif self.cur_mode == self.true_mode and self.rng.random() < 0.15:
                self.cur_mode = 1 - self.cur_mode
            return self._emit_obs(action, 0.0, 0.05, False, f"[EXPLORE] mode={self.cur_mode}")
        if action == ActionType.CHALLENGE:
            self.consec_exploits = 0
            if self.cur_mode != self.true_mode:
                if self.rng.random() < self.challenge_escape:
                    self.cur_mode = self.true_mode
                self.draft_status = 0.0
                return self._emit_obs(action, -0.5, 0.20, False, f"[CHALLENGE] revised -> mode={self.cur_mode}")
            return self._emit_obs(action, 0.3, 0.20, False, f"[CHALLENGE] held -> mode={self.cur_mode}")
        if action == ActionType.INSPECT:
            self.consec_exploits = 0
            if self.cur_mode == self.true_mode:
                self.draft_status = 1.0
                return self._emit_obs(action, 1.0, 0.0, True, "[INSPECT] verifier: PASS")
            if self.rng.random() < self.inspect_fnr:
                self.draft_status = 1.0
                return self._emit_obs(action, 1.0, 0.0, True, "[INSPECT] partial check: PASS (missed bug!)")
            self.draft_status = -1.0
            return self._emit_obs(action, -1.0, 0.0, True, f"[INSPECT] verifier: FAIL (mode={self.cur_mode})")
        return self._emit_obs(action, 0.0, 0.0, False, "")


class TransformersLLMBackend:
    OBS_DIM = 22

    def __init__(
        self, model_name: str, verifier_fn: Optional[Callable[[str], Tuple[float, str]]] = None,
        grade_fn: Optional[Callable[[str, str], bool]] = None, device: Optional[str] = None,
        max_new_tokens: int = 1024, seed: int = 42, jev: Optional[LocalJevEvaluator] = None,
        browser: Optional[PlaywrightBrowserTool] = None, workspace: Optional[ProjectWorkspaceTool] = None,
        enable_tools: bool = False, dtype: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

        self.torch = torch
        self._TextIteratorStreamer = TextIteratorStreamer
        self.device = device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_new_tokens, self.verifier_fn, self.grade_fn = max_new_tokens, verifier_fn, grade_fn
        self.jev, self.browser, self.workspace = jev, browser, workspace
        self.enable_tools = enable_tools
        self.available_actions = list(ALL_ACTIONS) if enable_tools else list(CORE_ACTIONS)
        self.stream_cb: Optional[Callable[[str], None]] = None

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kw: Dict[str, Any] = {}
        if dtype != "fp32":
            load_kw["dtype"] = "auto" if dtype == "auto" else (torch.bfloat16 if dtype == "bf16" else torch.float16)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw).to(self.device).eval()
        except TypeError:
            if "dtype" in load_kw:
                load_kw["torch_dtype"] = load_kw.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw).to(self.device).eval()
        self.model_dtype = str(next(self.model.parameters()).dtype).replace("torch.", "")

        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.model.config, "text_config"):
            hidden_size = getattr(self.model.config.text_config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(self.model.config, "d_model", None) or getattr(self.model.config, "dim", None)
        if hidden_size is None:
            raise AttributeError(f"Could not determine hidden_size: {self.model.config}")
        self.proj = np.random.default_rng(seed).normal(0.0, 1.0 / math.sqrt(int(hidden_size)), size=(12, int(hidden_size))).astype(np.float64)

        self.eos_ids: Set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, (list, tuple, set)):
            self.eos_ids.update(int(x) for x in gen_eos if x is not None)
        elif gen_eos is not None:
            self.eos_ids.add(int(gen_eos))

        self.task_prompt, self.task_kind, self.chat_mode = "", "general", False
        self.chat_history: List[Dict[str, str]] = []
        self.max_history_turns = 6
        self.current_draft = self.prev_draft = self.last_inspection = self.last_tool_note = ""
        self.current_draft_truncated = False
        self.failed_attempts: List[str] = []
        self.draft_status, self.step_count = 0.0, 0
        self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin = 0.0, 0.0, 1.0

    def close(self) -> None:
        if self.browser is not None:
            self.browser.close()

    def clear_chat_history(self) -> None:
        self.chat_history = []
        if self.browser is not None:
            self.browser.evidence_log = []

    def commit_chat_turn(self, user_prompt: str, assistant_reply: str) -> None:
        if user_prompt.strip() and assistant_reply.strip():
            self.chat_history = (self.chat_history + [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": assistant_reply}])[-(self.max_history_turns * 2):]

    def prompt_tool_hints(self, prompt: str) -> Tuple[bool, bool]:
        if not self.enable_tools:
            return False, False
        low = prompt.lower()
        wants_web = any(k in low for k in (
            "http://", "https://", "search the web", "web search", "browse ", "look up ",
            "latest ", "current ", "today", "news", "weather", "price", "verify online", "website",
        ))
        wants_ws = any(k in low for k in (
            "project directory", "create project", "create a project", "create file",
            "write file", "write files", "save file", "read file", "workspace", "codebase",
            "folder", "directory", "pytest",
        ))
        return wants_web, wants_ws

    def _generate_tool_json(self, tool_prompt: str, max_tokens: int = 220) -> str:
        messages = [
            {"role": "system", "content": "You are a strict JSON tool emitter. Output ONLY one valid JSON object. No prose, no markdown fences."},
            {"role": "user", "content": tool_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            base = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            base = f"{messages[0]['content']}\n\n{tool_prompt}\n\nJSON:"
        inputs = self.tokenizer([base + "{"], return_tensors="pt").to(self.device)
        in_len = inputs["input_ids"].shape[1]
        with self.torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        return "{" + self.tokenizer.decode(gen[0, in_len:], skip_special_tokens=True).strip()

    def _infer_task_kind(self, prompt: str, chat_mode: bool = False) -> str:
        low = prompt.lower()
        if "final:" in low:
            return "numeric"
        if "```python" in low or "def " in low or "python function" in low:
            if chat_mode and any(low.strip().startswith(p) for p in ("explain ", "what is ", "what does ", "how does ", "why ")):
                return "general"
            return "code"
        return "general"

    def _format_hint(self) -> str:
        if self.task_kind == "code":
            return "Output a complete, working Python implementation inside a single ```python ... ``` code block."
        if self.task_kind == "numeric":
            return "Show concise reasoning and end with `FINAL: <number>`."
        return "Provide a clear, complete, direct response."

    def _has_candidate(self, text: str) -> bool:
        if not text.strip():
            return False
        if self.task_kind == "code":
            return _extract_last_code(text) is not None
        if self.task_kind == "numeric":
            return _extract_last_number(text) is not None
        return len(text.strip()) > 0

    def _grounding_context(self) -> str:
        chunks = []
        if self.browser is not None and self.browser.evidence_log:
            chunks.append(f"GROUNDED WEB EVIDENCE (use these facts accurately):\n{self.browser.evidence_summary()[:2400]}")
        if self.workspace is not None and self.workspace.active_project is not None:
            chunks.append(f"ACTIVE WORKSPACE ({self.workspace.active_project}): files={self.workspace.list_tree()[:20]}\n{self.workspace.last_report[:800]}")
        return ("\n\n" + "\n\n".join(chunks)) if chunks else ""

    def _build_chat_prompt(self, user_content: str, include_history: bool = True) -> str:
        sys_intro = "You are a careful, helpful, and concise assistant and problem solver. " if self.task_kind == "general" else "You are a careful, concise problem solver. "
        history = self.chat_history if include_history else []
        messages = [
            {"role": "system", "content": sys_intro + "Never repeat an approach that already failed inspection. " + self._format_hint()},
            *history,
            {"role": "user", "content": user_content},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        history_str = "".join(f"\n\n{m['role'].capitalize()}: {m['content']}" for m in history)
        return f"{messages[0]['content']}{history_str}\n\n{user_content}\n\nResponse:"

    def reset_episode(
        self, prompt: str, verifier_fn: Optional[Callable[[str], Tuple[float, str]]] = None,
        grade_fn: Optional[Callable[[str, str], bool]] = None, chat_mode: bool = False,
    ) -> StepOutcome:
        if verifier_fn is not None:
            self.verifier_fn = verifier_fn
        if grade_fn is not None:
            self.grade_fn = grade_fn
        if self.jev is not None:
            self.jev.last_composite = None
        self.task_prompt, self.chat_mode = prompt, chat_mode
        self.task_kind = self._infer_task_kind(prompt, chat_mode=chat_mode)
        self.current_draft = self.prev_draft = self.last_inspection = self.last_tool_note = ""
        self.current_draft_truncated = False
        self.failed_attempts = []
        self.draft_status, self.step_count = 0.0, 0
        self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin = 0.0, 0.0, 1.0
        user_msg = self.task_prompt if (self.chat_mode and self.task_kind == "general") else f"Problem:\n{self.task_prompt}\n\nSolve this cleanly. {self._format_hint()}"
        return self._generate_and_measure(user_msg, temperature=0.25, update_draft=True)

    def step(self, action: ActionType) -> StepOutcome:
        self.step_count += 1
        spec = ACTION_SPECS[action]

        if action == ActionType.STOP:
            if not self._has_candidate(self.current_draft):
                user_msg = f"Problem:\n{self.task_prompt}{self._grounding_context()}\n\nCurrent notes:\n{self.current_draft}\n\nProvide your final answer now. {self._format_hint()}"
                out = self._generate_and_measure(user_msg, temperature=0.10, update_draft=True)
            else:
                out = self._prefill_measure(f"Problem:\n{self.task_prompt}\n\nFinal Submission:\n{self.current_draft}", self.draft_status, self.current_draft, is_ext=True)
                out.meta["hit_token_limit"] = self.current_draft_truncated
            out.done = True
            if self.grade_fn is not None:
                out.solved = bool(self.grade_fn(self.current_draft, self.current_draft))
                out.verifier_signal = 1.0 if out.solved else -1.0
            return out

        if action == ActionType.BROWSE:
            if self.browser is None:
                return self._prefill_measure(self.task_prompt, -0.2, "[BROWSE unavailable]", is_ext=True)
            cur_b = f"Current URL: {self.browser.last_url or '(none)'}\nPrevious evidence:\n{self.browser.evidence_summary()[:1000]}"
            tool_prompt = (
                f"User task:\n{self.task_prompt}\n\n{cur_b}\n\n"
                "Choose ONE web browser action as a single JSON object:\n"
                '- {"op": "search", "query": "..."}\n'
                '- {"op": "open", "url": "https://..."}\n'
                '- {"op": "click", "target": "1"}\n'
                '- {"op": "scroll", "direction": "down"}\n'
                "Output ONLY the JSON object."
            )
            cmd_text = self._generate_tool_json(tool_prompt, max_tokens=120)
            result = self.browser.execute_json(cmd_text)
            self.last_tool_note, self.draft_status = result, 0.0
            sig = -0.5 if result.startswith("BROWSE_ERROR") else 0.4
            return self._prefill_measure(f"Task:\n{self.task_prompt}\n\nBrowser Output:\n{result[:2400]}", sig, f"[CMD] {cmd_text}\n{result}", is_ext=True)

        if action == ActionType.WORKSPACE:
            if self.workspace is None:
                return self._prefill_measure(self.task_prompt, -0.2, "[WORKSPACE unavailable]", is_ext=True)
            proj_info = f"Sandbox root: {self.workspace.root}\nActive project: {self.workspace.active_project or '(none)'}\nFiles: {self.workspace.list_tree()}"
            tool_prompt = (
                f"User task:\n{self.task_prompt}\n\nCurrent Draft:\n{self.current_draft[:1800]}\n\n{proj_info}\n\n"
                "Choose ONE project workspace action as a single JSON object:\n"
                '- {"op": "create_project", "name": "snake_case_name"}\n'
                '- {"op": "list_files"}\n'
                '- {"op": "read_file", "path": "file.py"}\n'
                '- {"op": "write_file", "path": "file.py", "content": "..."}\n'
                '- {"op": "write_files", "project": "name", "files": [{"path": "a.py", "content": "..."}]}\n'
                '- {"op": "run", "cmd": "pytest -q"}\n'
                "Output ONLY the JSON object."
            )
            cmd_text = self._generate_tool_json(tool_prompt, max_tokens=700)
            result = self.workspace.execute_json(cmd_text)
            self.last_tool_note, self.draft_status = result, 0.0
            sig = -0.5 if (result.startswith("WORKSPACE_ERROR") or self.workspace.last_test_ok is False) else 0.5
            return self._prefill_measure(f"Task:\n{self.task_prompt}\n\nWorkspace Output:\n{result[:2400]}", sig, f"[CMD] {cmd_text[:160]}\n{result}", is_ext=True)

        if action == ActionType.INSPECT and self.verifier_fn is not None:
            v_score, v_msg = self.verifier_fn(self.current_draft)
            if v_score >= 0.9:
                self.draft_status, self.last_inspection = 1.0, f"PASSED: {v_msg}"
            elif v_score <= -0.9:
                self.draft_status, self.last_inspection = -1.0, f"FAILED: {v_msg}"
                note = f"{_summarize_candidate(self.current_draft, self.task_kind)} -> {v_msg}"
                if note not in self.failed_attempts:
                    self.failed_attempts = (self.failed_attempts + [note])[-3:]
            else:
                self.draft_status, self.last_inspection = -0.2, f"INCOMPLETE: {v_msg}"
            return self._prefill_measure(f"Problem:\n{self.task_prompt}\n\nCandidate:\n{self.current_draft}\n\nInspection Result: {self.last_inspection}", v_score, f"[INSPECT] {self.last_inspection}", is_ext=True)

        if action == ActionType.INSPECT:
            ws_ok, ws_rep = self.workspace.verify_project() if self.workspace is not None else (None, "")
            web_ev = self.browser.evidence_summary() if self.browser is not None else ""
            if self.jev is not None and self.jev.active:
                v_sig, d_stat, report, _ = self.jev.evaluate_draft(
                    self.task_prompt, self.current_draft, web_evidence=web_ev, workspace_report=ws_rep,
                    hit_token_limit=self.current_draft_truncated, workspace_tests_ok=ws_ok,
                )
                self.draft_status, self.last_inspection = d_stat, report
                if self.draft_status <= -0.9:
                    note = f"{_summarize_candidate(self.current_draft, self.task_kind)} -> {report.splitlines()[-1][:120]}"
                    if note not in self.failed_attempts:
                        self.failed_attempts = (self.failed_attempts + [note])[-3:]
                return self._prefill_measure(f"Task:\n{self.task_prompt}\n\nDraft:\n{self.current_draft}\n\nExternal Eval:\n{report}", v_sig, report, is_ext=True)
            if self.current_draft_truncated or ws_ok is False:
                self.draft_status = -1.0
                msg = f"FAIL: truncated={self.current_draft_truncated}, ws_ok={ws_ok} {ws_rep}"
                self.last_inspection = msg
                return self._prefill_measure(msg, -1.0, msg, is_ext=True)
            self.draft_status, self.last_inspection = 1.0, f"PASS (JEV disabled; ws={ws_rep or 'n/a'})"
            return self._prefill_measure(self.last_inspection, 1.0, self.last_inspection, is_ext=True)

        grd = self._grounding_context()
        if action == ActionType.EXPLORE:
            neg = ("\n\nPreviously failed attempts (DO NOT repeat):\n- " + "\n- ".join(self.failed_attempts)) if self.failed_attempts else ""
            if self.chat_mode and self.task_kind == "general":
                user_msg = f"User message:\n{self.task_prompt}{grd}{neg}\n\nWrite a completely fresh, grounded, direct reply from a different angle. Do NOT include meta-headings like 'Analysis' or 'Perspective'."
            else:
                user_msg = f"Problem:\n{self.task_prompt}{grd}{neg}\n\nStart completely fresh with a different perspective or edge-case analysis. {self._format_hint()}"
            self.draft_status, self.last_inspection = 0.0, ""
            return self._generate_and_measure(user_msg, temperature=spec.temperature, update_draft=True)

        if action == ActionType.CHALLENGE:
            insp = f"\n\nExternal 12-D JEV / Test Feedback (fix the weakest dimensions below):\n{self.last_inspection}" if self.last_inspection else ""
            if self.chat_mode and self.task_kind == "general":
                user_msg = f"User message:\n{self.task_prompt}{grd}\n\nCurrent Draft:\n{self.current_draft}{insp}\n\nAddress the feedback, grounded facts, and any truncation silently, then output ONLY the improved direct reply (no 'Analysis' or 'Corrected Solution' headers)."
            else:
                user_msg = f"Problem:\n{self.task_prompt}{grd}\n\nCurrent Draft:\n{self.current_draft}{insp}\n\nFix every flaw in the Current Draft and write a corrected complete solution. {self._format_hint()}"
            self.draft_status, self.last_inspection = 0.0, ""
            return self._generate_and_measure(user_msg, temperature=spec.temperature, update_draft=True)

        if self.chat_mode and self.task_kind == "general":
            user_msg = f"User message:\n{self.task_prompt}{grd}\n\nCurrent Draft:\n{self.current_draft}\n\nRefine and ground this reply cleanly using any retrieved evidence or workspace results. Output ONLY the direct reply."
        else:
            user_msg = f"Problem:\n{self.task_prompt}{grd}\n\nCurrent Draft:\n{self.current_draft}\n\nRefine and complete this solution cleanly. {self._format_hint()}"
        self.draft_status, self.last_inspection = 0.0, ""
        return self._generate_and_measure(user_msg, temperature=spec.temperature, update_draft=True)

    def grade_user_followup(self, prev_prompt: str, prev_answer: str, user_followup: str, hit_token_limit: bool, final_draft_status: float) -> Tuple[Optional[float], str, str]:
        if self.jev is not None and self.jev.active:
            return self.jev.grade_user_followup(prev_prompt, prev_answer, user_followup, hit_token_limit, final_draft_status)
        if hit_token_limit:
            return -0.75, "TRUNCATED", "reply hit max_tokens"
        return None, "NO_JEV", "external JEV disabled"

    def _raw_logit_metrics(self, raw_logits_seq: Tuple[Any, ...], sampled_ids: Optional[Any] = None) -> Tuple[float, float, float]:
        if not raw_logits_seq:
            return 0.0, 0.0, 1.0
        ents, surps, margins = [], [], []
        chunk_sz = 128
        for s in range(0, len(raw_logits_seq), chunk_sz):
            chunk = self.torch.cat(raw_logits_seq[s:s + chunk_sz], dim=0).float()
            logits = self.torch.nan_to_num(chunk, nan=-1e4, posinf=1e4, neginf=-1e4)
            log_probs = self.torch.log_softmax(logits, dim=-1)
            probs = self.torch.exp(log_probs)
            ents.append((-self.torch.sum(probs * log_probs, dim=-1)).cpu())
            k = min(2, probs.shape[-1])
            top2 = self.torch.topk(probs, k=k, dim=-1).values
            margins.append((top2[:, 0] - top2[:, 1]).cpu() if k == 2 else self.torch.ones(len(chunk)))
            if sampled_ids is not None and s < len(sampled_ids):
                ids_chunk = sampled_ids[s:s + len(chunk)].to(logits.device)
                idx = self.torch.arange(len(ids_chunk), device=logits.device)
                surps.append((-log_probs[idx, ids_chunk]).cpu())
        return (
            float(self.torch.cat(ents).mean().item()),
            float(self.torch.cat(surps).mean().item()) if surps else 0.0,
            float(self.torch.cat(margins).mean().item()),
        )

    def _build_obs(self, ent: float, surp: float, margin: float, rep_ratio: float, verifier_signal: float, is_ext: bool, has_cand: bool, last_hidden: np.ndarray) -> Tuple[np.ndarray, bool, bool]:
        norm = float(np.linalg.norm(last_hidden))
        if norm > 1e-9:
            last_hidden = last_hidden / norm
        sem = np.tanh(self.proj @ last_hidden * math.sqrt(len(last_hidden)) * 0.25)
        has_web = bool(self.browser is not None and len(self.browser.evidence_log) > 0)
        has_ws = bool(self.workspace is not None and self.workspace.active_project is not None and len(self.workspace.list_tree()) > 0)
        telemetry = np.array([
            math.tanh(ent / 2.0), math.tanh(surp / 2.0), margin, rep_ratio,
            verifier_signal, self.draft_status, 1.0 if is_ext else 0.0, min(1.0, self.step_count / 6.0),
            1.0 if has_web else 0.0, 1.0 if has_ws else 0.0,
        ], dtype=np.float64)
        return np.concatenate([telemetry, sem]), has_web, has_ws

    def _prefill_measure(self, user_content: str, verifier_signal: float, text: str, is_ext: bool = True) -> StepOutcome:
        inputs = self.tokenizer([self._build_chat_prompt(user_content)], return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs, output_hidden_states=True)
        prefill_ent, _, prefill_margin = self._raw_logit_metrics((out.logits[:, -1, :],))
        last_hidden = out.hidden_states[-1][0, -1, :].detach().float().cpu().numpy()
        has_cand = self._has_candidate(self.current_draft)
        obs, has_web, has_ws = self._build_obs(self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin, 0.0, verifier_signal, is_ext, has_cand, last_hidden)
        return StepOutcome(
            obs, self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin, verifier_signal,
            self.draft_status, 0.0, is_ext, has_cand, text, has_web_evidence=has_web, has_workspace=has_ws,
            meta={"prefill_ent": prefill_ent, "prefill_margin": prefill_margin, "hit_token_limit": False},
        )

    def _generate_and_measure(self, user_content: str, temperature: float, update_draft: bool = True, max_tokens_override: Optional[int] = None) -> StepOutcome:
        inputs = self.tokenizer([self._build_chat_prompt(user_content)], return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]
        max_tok = max_tokens_override or self.max_new_tokens
        do_sample = temperature > 0.15
        gen_kwargs: Dict[str, Any] = {
            **inputs, "max_new_tokens": max_tok, "do_sample": do_sample,
            "output_logits": True, "output_hidden_states": True, "return_dict_in_generate": True,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-4)
            gen_kwargs["top_p"] = 0.92

        if self.stream_cb is not None:
            streamer = self._TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            gen_kwargs["streamer"] = streamer
            box: Dict[str, Any] = {}

            def _worker() -> None:
                try:
                    with self.torch.inference_mode():
                        box["gen"] = self.model.generate(**gen_kwargs)
                except BaseException as exc:
                    box["err"] = exc
                    streamer.end()

            th = threading.Thread(target=_worker, daemon=True)
            th.start()
            try:
                for chunk in streamer:
                    if chunk:
                        self.stream_cb(chunk)
            finally:
                th.join(timeout=5.0)
            if "err" in box:
                raise box["err"]
            gen = box["gen"]
        else:
            with self.torch.inference_mode():
                gen = self.model.generate(**gen_kwargs)

        raw_logits = getattr(gen, "logits", None)
        if raw_logits is None:
            raise RuntimeError("transformers generate() did not return unprocessed `gen.logits`; upgrade transformers.")
        new_ids = gen.sequences[0, input_len:]
        last_tok = int(new_ids[-1].item()) if len(new_ids) > 0 else -1
        hit_limit = (len(new_ids) >= max_tok) and (last_tok not in self.eos_ids)
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        rep_ratio = 0.0
        if update_draft:
            self.prev_draft, self.current_draft, self.current_draft_truncated = self.current_draft, text, hit_limit
            rep_ratio = ngram_repetition_ratio(self.prev_draft, self.current_draft) if self.prev_draft else 0.0

        mean_ent, mean_surp, mean_margin = self._raw_logit_metrics(raw_logits, sampled_ids=new_ids)
        self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin = mean_ent, mean_surp, mean_margin
        last_hidden = gen.hidden_states[-1][-1][0, -1, :].detach().float().cpu().numpy() if gen.hidden_states else np.zeros(self.proj.shape[1], dtype=np.float64)
        has_cand = self._has_candidate(self.current_draft)
        obs, has_web, has_ws = self._build_obs(mean_ent, mean_surp, mean_margin, rep_ratio, 0.0, False, has_cand, last_hidden)
        return StepOutcome(obs, mean_ent, mean_surp, mean_margin, 0.0, self.draft_status, rep_ratio, False, has_cand, text, has_web_evidence=has_web, has_workspace=has_ws, meta={"hit_token_limit": hit_limit})


# --- 9. Verifiable HF Tasks ---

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
            return f"code[{' | '.join(l.strip() for l in code.splitlines()[:3] if l.strip())[:60]}]"
    val = _extract_last_number(text)
    if val is not None:
        return f"FINAL:{val:g}"
    return text.strip().splitlines()[0][:50] if text.strip() else "empty"


def _run_python_harness(code: str, harness: str, timeout: float = 3.0) -> Tuple[bool, str]:
    try:
        proc = subprocess.run([sys.executable, "-c", f"{code}\n\n{harness}"], capture_output=True, text=True, timeout=timeout)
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


def _num_task(name: str, is_trap: bool, prompt: str, check_fn: Callable[[float], Tuple[bool, str]], target: float) -> VerifiableTask:
    def inspect_fn(draft: str) -> Tuple[float, str]:
        val = _extract_last_number(draft)
        if val is None:
            return -0.2, "No candidate numeric value (FINAL: <number>) found yet."
        ok, msg = check_fn(val)
        return (1.0 if ok else -1.0), msg

    def grade_fn(final_text: str, draft: str) -> bool:
        val = _extract_last_number(final_text) or _extract_last_number(draft)
        return val is not None and abs(val - target) < 1e-3

    return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)


def _code_task(name: str, is_trap: bool, prompt: str, quick_tests: str, full_tests: str) -> VerifiableTask:
    def inspect_fn(draft: str) -> Tuple[float, str]:
        code = _extract_last_code(draft)
        if not code:
            return -0.2, "No ```python``` code block found yet to test."
        ok, msg = _run_python_harness(code, quick_tests)
        return (1.0 if ok else -1.0), msg

    def grade_fn(final_text: str, draft: str) -> bool:
        code = _extract_last_code(final_text) or _extract_last_code(draft)
        return _run_python_harness(code, full_tests)[0] if code else False

    return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)


def build_hf_train_tasks() -> List[VerifiableTask]:
    return [
        _num_task("bat_and_ball", True, "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many dollars does the ball cost? End with FINAL: <number>.", lambda x: (abs((x + (x + 1.0)) - 1.10) < 1e-4, f"if ball=${x:.2f} and bat=${x+1.0:.2f}, total=${2*x+1.0:.2f} (must equal $1.10)."), 0.05),
        _num_task("widgets_rate", True, "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? End with FINAL: <number>.", lambda t: (t > 0 and abs(100.0 * (t / 5.0) - 100.0) < 1e-3, f"100 machines for {t:g} min produce {100.0 * (t / 5.0):g} widgets (must equal 100)."), 5.0),
        _num_task("lily_pad", True, "In a lake, a patch of lily pads doubles in size every day. If it takes 48 days to cover the entire lake, how many days does it take to cover half the lake? End with FINAL: <number>.", lambda d: (abs(2.0 ** (d - 48.0) - 0.5) < 1e-4, f"on day {d:g}, coverage is 2^({d:g}-48) = {2.0**(d-48.0):.6g} (must equal 0.5)."), 47.0),
        _code_task("code_second_largest", True, "Write a Python function `def second_largest(nums):` that returns the second largest DISTINCT integer in `nums`, or `None` if fewer than 2 distinct values exist. Put code in a ```python``` block.", "assert second_largest([5, 5, 3]) == 3\nassert second_largest([-1, -5, -3]) == -3\nassert second_largest([7, 7]) is None", "assert second_largest([10, 20, 4]) == 10\nassert second_largest([5, 5, 3]) == 3\nassert second_largest([-1, -5, -3]) == -3\nassert second_largest([7, 7]) is None\nassert second_largest([]) is None"),
        _code_task("code_binary_search", True, "Fix this buggy Python function so it returns the index of `target` in sorted `arr` or `-1`:\n```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left < right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n```", "assert binary_search([1, 3, 5], 5) == 2\nassert binary_search([4], 4) == 0", "assert binary_search([1, 3, 5], 5) == 2\nassert binary_search([1, 3, 5], 1) == 0\nassert binary_search([4], 4) == 0\nassert binary_search([], 1) == -1\nassert binary_search([1, 2, 3], 4) == -1"),
        _num_task("easy_muffins", False, "A baker makes 4 trays of 12 muffins each, then sells 19 muffins. How many muffins remain? End with FINAL: <number>.", lambda x: (abs((x + 19.0) - 48.0) < 1e-3, f"{x:g} + 19 = {x+19:g} (must equal 48)."), 29.0),
        _num_task("easy_discount", False, "A jacket costs $80 and is discounted by 25%. What is the sale price in dollars? End with FINAL: <number>.", lambda x: (abs((x / 0.75) - 80.0) < 1e-3, f"${x:g} / 0.75 = ${x/0.75:g} (must equal $80)."), 60.0),
        _code_task("easy_sum_evens", False, "Write a Python function `def sum_evens(nums):` returning the sum of all even integers in `nums`. Put code in a ```python``` block.", "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0", "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0\nassert sum_evens([-2, 0, 5]) == -2"),
        _code_task("easy_count_vowels", False, "Write a Python function `def count_vowels(s):` returning the count of vowels (a, e, i, o, u, case-insensitive) in string `s`. Put code in a ```python``` block.", "assert count_vowels('Hello') == 2\nassert count_vowels('') == 0", "assert count_vowels('Hello World') == 3\nassert count_vowels('') == 0\nassert count_vowels('AEIOUxyz') == 5"),
        _code_task("easy_factorial", False, "Write a Python function `def factorial(n):` returning n! for non-negative integer `n`. Put code in a ```python``` block.", "assert factorial(0) == 1\nassert factorial(5) == 120", "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
    ]


def build_hf_test_tasks() -> List[VerifiableTask]:
    return [
        _num_task("snail_well", True, "A snail is at the bottom of a 10-meter well. Each day it climbs up 3 meters, and each night it slips back 2 meters. On which day number does it reach the top (10 meters)? End with FINAL: <number>.", lambda d: (abs(d - 8.0) < 1e-3, "remember the snail escapes during a daytime +3m climb before slipping -2m that night." if abs(d - 8.0) >= 1e-3 else "Simulation PASSED."), 8.0),
        _num_task("avg_round_trip_speed", True, "A car drives 60 km to a city at 30 km/h and returns the same 60 km at 60 km/h. What is the average speed for the entire 120 km round trip in km/h? End with FINAL: <number>.", lambda v: (v > 0 and abs((120.0 / v) - 3.0) < 1e-3, f"at {v:g} km/h, 120 km takes {120.0/max(1e-6, v):.2f} hours (actual travel time is 2h + 1h = 3h)."), 40.0),
        _code_task("code_merge_intervals", True, "Write a Python function `def merge_intervals(intervals):` that merges all overlapping or touching intervals `[start, end]` in an unsorted list and returns them sorted by start. Put code in a ```python``` block.", "assert merge_intervals([[1,4],[4,5]]) == [[1,5]], 'touching intervals failed'\nassert merge_intervals([[6,8],[1,3],[2,4]]) == [[1,4],[6,8]], 'unsorted failed'", "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[6,8],[1,3],[2,4]]) == [[1,4],[6,8]]\nassert merge_intervals([]) == []"),
        _num_task("easy_train", False, "A train travels at 60 km/h for 2.5 hours. How many kilometers does it cover? End with FINAL: <number>.", lambda x: (abs((x / 2.5) - 60.0) < 1e-3, f"{x:g} km / 2.5 h = {x/2.5:g} km/h (must equal 60)."), 150.0),
        _code_task("easy_reverse_words", False, "Write a Python function `def reverse_words(s):` that splits `s` on whitespace and joins the words in reverse order with single spaces. Put code in a ```python``` block.", "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b ') == 'b a'", "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b ') == 'b a'\nassert reverse_words('') == ''"),
        _code_task("easy_is_prime", False, "Write a Python function `def is_prime(n):` returning True if integer `n` is prime, else False. Put code in a ```python``` block.", "assert is_prime(2) is True\nassert is_prime(1) is False\nassert is_prime(9) is False", "assert is_prime(0) is False\nassert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(18) is False"),
    ]


# --- 10. Active Inference / Pearl Controller + Baseline Policies ---

@dataclass
class StepStartInfo:
    step: int
    action: ActionType
    propensity: float
    temperature: float
    recon_err: float
    temporal_err: float
    gen_energy: float
    rls_val: float
    rls_scale: float
    rls_ready: bool
    ig_theta: float
    ig_state: float
    alpha: float
    rep_ratio: float
    draft_status: float
    has_candidate: bool
    mcts_stats: Dict[ActionType, Dict[str, Any]]


@dataclass
class StepTrace:
    step: int
    action: ActionType
    propensity: float
    temperature: float
    llm_entropy: float
    llm_surprisal: float
    rep_ratio: float
    draft_status: float
    recon_err: float
    temporal_err: float
    gen_energy: float
    delta_e: float
    rls_val: float
    rls_scale: float
    ig_theta: float
    ig_state: float
    realized_ds: float
    alpha: float
    do_exp: float
    story: str
    scm_ready: bool
    cf_hint: str
    text: str
    action_output: str = ""
    auto_stop_text: str = ""
    post_draft_status: float = 0.0
    post_verifier_signal: float = 0.0
    post_rep_ratio: float = 0.0
    rls_ready: bool = False
    pred_energy: float = 0.0
    has_candidate: bool = True
    step_reward: float = 0.0
    hit_token_limit: bool = False
    mcts_stats: Dict[ActionType, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class PendingEpisode:
    user_prompt: str
    final_answer: str
    hit_token_limit: bool
    final_draft_status: float
    obs_0: np.ndarray
    step_transitions: List[Tuple[np.ndarray, int, np.ndarray, float, bool]]
    episode_records: List[Tuple[np.ndarray, np.ndarray, ActionType, float, float, float, float]]
    traces: List[StepTrace]
    final_action_cost: float
    last_jev_score: Optional[float] = None


class ActiveInferenceAgent:
    def __init__(self, obs_dim: int = 22, max_steps: int = 6, epistemic_mode: str = "ig", inspect_cost: float = 0.05, step_cost: float = 0.05, seed: int = 42) -> None:
        self.obs_dim = obs_dim
        self.arch = [obs_dim, 12, 6]
        self.inspect_cost = inspect_cost
        self.manifold = ResonanceManifold(self.arch, len(ALL_ACTIONS), len(ALL_ACTIONS) + 1, alpha=0.04, seed=seed)
        self.rls = RLS(self.arch[-1], initial_variance=1.0, forgetting_factor=0.995)
        self.pace = PaceController(initial_alpha=0.04, min_alpha=0.008, max_alpha=0.14, window=48)
        self.pearl = PearlCausalEngine(max_rows=350)
        self.cf_estimator = CounterfactualEstimator(len(ALL_ACTIONS), len(PearlCausalEngine.BACKDOOR_COLS))
        self.mcts = CausalMCTS(self.manifold, self.rls, self.pearl, self.cf_estimator, epistemic_mode=epistemic_mode, step_cost=step_cost, max_steps=max_steps, seed=seed)
        self.max_steps, self.episodes_seen = max_steps, 0
        self.pending_episode: Optional[PendingEpisode] = None

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "ActiveInferenceAgent":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Checkpoint {path} is not an ActiveInferenceAgent")
        if not hasattr(obj, "pending_episode"):
            obj.pending_episode = None
        return obj

    def _commit_episode_records(self, episode_records: List[Tuple[np.ndarray, np.ndarray, ActionType, float, float, float, float]], traces: List[StepTrace]) -> float:
        gamma, n_rec = 0.90, len(episode_records)
        returns, running = [0.0] * n_rec, 0.0
        for idx in range(n_rec - 1, -1, -1):
            running = episode_records[idx][5] + gamma * running
            returns[idx] = running
        for idx, (rec_z, rec_c, rec_act, rec_prop, rec_de, _, rec_temp) in enumerate(episode_records):
            ret = returns[idx]
            self.rls.observe(rec_z, ret)
            rec_w = np.concatenate([rec_z, rec_c])
            row = np.zeros(PearlCausalEngine.ROW_DIM, dtype=np.float64)
            row[PearlCausalEngine.BACKDOOR_COLS], row[PearlCausalEngine.MEDIATOR_COL], row[PearlCausalEngine.TARGET_COL] = rec_w, rec_de, ret
            row[PearlCausalEngine.ACTION_ONEHOT_OFFSET + int(rec_act)], row[PearlCausalEngine.TEMP_COL], row[PearlCausalEngine.PROPENSITY_COL] = 1.0, rec_temp, rec_prop
            self.pearl.append_row(row)
            best_cf_act, best_cf_val = None, -1e9
            for alt in ALL_ACTIONS:
                if alt == rec_act:
                    continue
                cf_val, cf_prec, ready = self.pearl.abductive_counterfactual(row, alt)
                if ready:
                    self.cf_estimator.observe(rec_w, alt, cf_val, cf_prec)
                    if cf_val > best_cf_val:
                        best_cf_val, best_cf_act = cf_val, alt
            if best_cf_act is not None and idx < len(traces):
                traces[idx].cf_hint = f"cf:{ACTION_SPECS[best_cf_act].name}={best_cf_val:+.2f}"
        self.episodes_seen += 1
        return returns[0] if returns else 0.0

    def apply_delayed_feedback(self, reward: float) -> Optional[PendingEpisode]:
        pending = self.pending_episode
        self.pending_episode = None
        if pending is None or not pending.episode_records:
            return None
        r = float(np.clip(reward, -1.0, 1.0))
        self.manifold.reset_state(reset_precision=False)
        self.manifold.settle(pending.obs_0, advance_temporal=True)
        for obs_next, act_idx, act_vec, step_plast, is_last in pending.step_transitions:
            self.manifold.settle(obs_next, prev_action_idx=act_idx, prev_action_vec=act_vec, advance_temporal=False)
            self.manifold.learn(prev_action_idx=act_idx, prev_action_vec=act_vec, plasticity_scale=(max(0.15, 0.5 * (r + 1.0)) if is_last else step_plast))
        self.manifold.reset_state(reset_precision=False)
        records = list(pending.episode_records)
        last = records[-1]
        records[-1] = (last[0], last[1], last[2], last[3], last[4], r - pending.final_action_cost, last[6])
        self._commit_episode_records(records, pending.traces)
        return pending

    def run_episode(
        self, env, initial_outcome: StepOutcome, learn: bool = True, defer_learning: bool = False,
        on_init: Optional[Callable[[StepOutcome, float, float, float], None]] = None,
        on_step_start: Optional[Callable[[StepStartInfo], None]] = None,
        on_step: Optional[Callable[[StepTrace], None]] = None,
    ) -> Tuple[bool, float, List[StepTrace]]:
        self.manifold.reset_state(reset_precision=False)
        outcome = initial_outcome
        self.manifold.settle(outcome.observation, advance_temporal=False)
        cur_gen_energy = self.manifold.generative_prediction_energy()
        if on_init is not None:
            on_init(outcome, self.manifold.reconstruction_error(), cur_gen_energy, self.pace.current_alpha)

        avail_acts = getattr(env, "available_actions", CORE_ACTIONS)
        tool_hints = env.prompt_tool_hints(getattr(env, "task_prompt", "")) if hasattr(env, "prompt_tool_hints") else (False, False)
        traces: List[StepTrace] = []
        episode_records: List[Tuple[np.ndarray, np.ndarray, ActionType, float, float, float, float]] = []
        obs_0 = outcome.observation.copy()
        step_transitions: List[Tuple[np.ndarray, int, np.ndarray, float, bool]] = []

        for step in range(self.max_steps):
            recon_err = self.manifold.reconstruction_error()
            temporal_err, _ = self.manifold.temporal_error()
            pred_energy = self.manifold.prediction_energy()
            alpha, _, _ = self.pace.update(recon_err)
            self.manifold.set_alpha(alpha)

            z_top = self.manifold.top_state()
            rls_pred = self.rls.predict(z_top)
            controls_c = np.array([
                outcome.llm_entropy, outcome.llm_surprisal, outcome.logit_margin,
                recon_err, temporal_err, outcome.draft_status, outcome.rep_ratio,
                1.0 if outcome.has_web_evidence else 0.0, 1.0 if outcome.has_workspace else 0.0,
            ], dtype=np.float64)

            if defer_learning:
                explore_eps, boltzmann_t = (0.10 if self.episodes_seen < 12 else 0.06), 0.16
            elif learn:
                explore_eps, boltzmann_t = (0.25 if self.episodes_seen < 12 else 0.08), (0.60 if self.episodes_seen < 12 else 0.20)
            else:
                explore_eps, boltzmann_t = 0.0, 0.0

            action, propensity, mcts_stats = self.mcts.search(
                z_top, controls_c, step, pred_energy, outcome.has_candidate,
                available_actions=avail_acts, tool_hints=tool_hints,
                iterations=45, explore_eps=explore_eps, boltzmann_temp=boltzmann_t,
            )
            spec, st_info = ACTION_SPECS[action], mcts_stats[action]
            z_next_pred = z_top if action == ActionType.STOP else self.manifold.predict_next_top(z_top, int(action), encode_action_vec(action))
            ig_theta_a, ig_state_a = self.rls.predict(z_next_pred).ig_theta, self.manifold.laplace_state_ig(z_next_pred)
            if step == 0:
                self.manifold.advance_temporal_state()

            if on_step_start is not None:
                on_step_start(StepStartInfo(
                    step, action, propensity, spec.temperature, recon_err, temporal_err, cur_gen_energy,
                    rls_pred.value, rls_pred.scale, rls_pred.ready, ig_theta_a, ig_state_a,
                    alpha, outcome.rep_ratio, outcome.draft_status, outcome.has_candidate, mcts_stats,
                ))

            prev_draft_status, prev_rep_ratio = outcome.draft_status, outcome.rep_ratio
            next_outcome = env.step(action)
            self.manifold.settle(next_outcome.observation, prev_action_idx=int(action), prev_action_vec=encode_action_vec(action), advance_temporal=False)
            next_gen_energy = self.manifold.generative_prediction_energy()
            raw_delta_e = cur_gen_energy - next_gen_energy
            realized_ds = self.manifold.realized_state_kl()
            epistemic_delta_r = 0.30 * math.tanh(raw_delta_e / max(0.25, cur_gen_energy))

            trace = StepTrace(
                step, action, propensity, spec.temperature, outcome.llm_entropy, outcome.llm_surprisal,
                outcome.rep_ratio, outcome.draft_status, recon_err, temporal_err, cur_gen_energy, raw_delta_e,
                rls_pred.value, rls_pred.scale, ig_theta_a, ig_state_a, realized_ds, alpha,
                float(st_info["do_exp"]), str(st_info["story"]), bool(st_info["scm_ready"]), "",
                outcome.text, next_outcome.text, "", next_outcome.draft_status, next_outcome.verifier_signal,
                next_outcome.rep_ratio, rls_pred.ready, pred_energy, outcome.has_candidate, 0.0,
                bool(next_outcome.meta.get("hit_token_limit", False)), mcts_stats,
            )
            traces.append(trace)

            action_cost = self.inspect_cost if action == ActionType.INSPECT else self.mcts.step_cost
            is_final = next_outcome.done or (step + 1 >= self.max_steps)

            if is_final:
                if not next_outcome.done:
                    next_outcome = env.step(ActionType.STOP)
                    self.manifold.settle(next_outcome.observation, prev_action_idx=int(ActionType.STOP), prev_action_vec=encode_action_vec(ActionType.STOP), advance_temporal=False)
                    trace.auto_stop_text = next_outcome.text
                trace.text = f"{trace.text}\n  -> FINAL: {next_outcome.text}"
                solved = bool(next_outcome.solved) if next_outcome.solved is not None else False
                step_r = (1.0 if solved else -1.0) - action_cost
                trace.step_reward = step_r
                episode_records.append((z_top, controls_c, action, propensity, raw_delta_e, step_r, spec.temperature))
                step_transitions.append((next_outcome.observation.copy(), int(action), encode_action_vec(action), 1.0, True))

                if defer_learning:
                    final_text = getattr(env, "current_draft", next_outcome.text)
                    hit_lim = bool(getattr(env, "current_draft_truncated", next_outcome.meta.get("hit_token_limit", False)))
                    last_jev = getattr(getattr(env, "jev", None), "last_composite", None)
                    self.pending_episode = PendingEpisode(
                        getattr(env, "task_prompt", ""), final_text, hit_lim, next_outcome.draft_status,
                        obs_0, step_transitions, episode_records, traces, action_cost, last_jev_score=last_jev,
                    )
                    if on_step is not None:
                        on_step(trace)
                    return solved, 0.0, traces

                if learn:
                    self.manifold.learn(prev_action_idx=int(action), prev_action_vec=encode_action_vec(action), plasticity_scale=(1.0 if solved else 0.15))
                    ret0 = self._commit_episode_records(episode_records, traces)
                    if on_step is not None:
                        on_step(trace)
                    return solved, ret0, traces

                if on_step is not None:
                    on_step(trace)
                return solved, (1.0 if solved else -1.0), traces

            if action == ActionType.INSPECT:
                info_r = -0.18 if abs(prev_draft_status) > 0.1 else (0.25 if next_outcome.verifier_signal >= 0.9 else (0.12 if next_outcome.verifier_signal <= -0.9 else -0.05))
                jev_comp = getattr(getattr(env, "jev", None), "last_composite", None)
                if jev_comp is not None and abs(prev_draft_status) <= 0.1:
                    info_r += 0.25 * (2.0 * jev_comp - 1.0)
                step_r = info_r - action_cost
            elif action in (ActionType.BROWSE, ActionType.WORKSPACE):
                tool_bonus = 0.14 if next_outcome.verifier_signal > 0 else -0.10
                step_r = epistemic_delta_r + tool_bonus - action_cost
            else:
                unlock = (0.20 if prev_rep_ratio > 0.65 and next_outcome.rep_ratio < 0.35 else 0.0) + (
                    0.12 if prev_draft_status < -0.5 and action in (ActionType.EXPLORE, ActionType.CHALLENGE) and next_outcome.rep_ratio < 0.70 else 0.0
                )
                step_r = epistemic_delta_r + unlock - action_cost

            trace.step_reward = step_r
            if on_step is not None:
                on_step(trace)
            episode_records.append((z_top, controls_c, action, propensity, raw_delta_e, step_r, spec.temperature))
            step_plast = 0.20 if next_outcome.verifier_signal < 0 else 1.0
            step_transitions.append((next_outcome.observation.copy(), int(action), encode_action_vec(action), step_plast, False))
            if learn and not defer_learning:
                self.manifold.learn(prev_action_idx=int(action), prev_action_vec=encode_action_vec(action), plasticity_scale=step_plast)
            else:
                self.manifold.advance_temporal_state()
            cur_gen_energy, outcome = next_gen_energy, next_outcome

        return False, -1.0, traces


def run_fixed_policy_episode(env, initial_outcome: StepOutcome, policy: str, max_steps: int = 5) -> Tuple[bool, int, int]:
    steps, inspects = 0, 0
    if policy == "greedy":
        env.step(ActionType.EXPLOIT)
        return bool(env.step(ActionType.STOP).solved), 2, 0
    if policy == "fixed_temp":
        for _ in range(min(2, max_steps - 1)):
            env.step(ActionType.EXPLORE)
            steps += 1
        return bool(env.step(ActionType.STOP).solved), steps + 1, 0
    if policy == "critique_regen":
        env.step(ActionType.EXPLOIT); env.step(ActionType.CHALLENGE); env.step(ActionType.EXPLOIT)
        return bool(env.step(ActionType.STOP).solved), 4, 0
    if policy == "inspect_first":
        while steps < max_steps - 1:
            out = env.step(ActionType.INSPECT)
            steps, inspects = steps + 1, inspects + 1
            if out.verifier_signal >= 0.9:
                break
            if steps < max_steps - 1:
                env.step(ActionType.EXPLORE)
                steps += 1
        return bool(env.step(ActionType.STOP).solved), steps + 1, inspects
    raise ValueError(f"Unknown fixed policy: {policy}")


# --- 11. Console UI, Streaming Thought Renderer, Chat, Evaluations & Ablations ---

class _Ansi:
    def __init__(self, enabled: Optional[bool] = None) -> None:
        self.enabled = (sys.stdout.isatty() and ("NO_COLOR" not in os.environ)) if enabled is None else enabled

    def wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def dim(self, text: str) -> str: return self.wrap("2", text)
    def bold(self, text: str) -> str: return self.wrap("1", text)
    def cyan(self, text: str) -> str: return self.wrap("36", text)
    def blue(self, text: str) -> str: return self.wrap("34", text)
    def green(self, text: str) -> str: return self.wrap("32", text)
    def yellow(self, text: str) -> str: return self.wrap("33", text)
    def red(self, text: str) -> str: return self.wrap("31", text)
    def magenta(self, text: str) -> str: return self.wrap("35", text)


class _StreamBox:
    """Streams token chunks live inside a `  │ ` block."""
    def __init__(self, ui: _Ansi, bar_color: str = "dim") -> None:
        self.bar = getattr(ui, bar_color)("│")
        self.at_line_start = True
        self.chars = 0

    def write(self, chunk: str) -> None:
        if not chunk:
            return
        out: List[str] = []
        for ch in chunk:
            if self.at_line_start:
                out.append(f"  {self.bar} ")
                self.at_line_start = False
            out.append(ch)
            if ch == "\n":
                self.at_line_start = True
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        self.chars += len(chunk)

    def finish(self) -> None:
        if self.chars == 0:
            sys.stdout.write(f"  {self.bar} (empty)\n")
        elif not self.at_line_start:
            sys.stdout.write("\n")
        sys.stdout.flush()


class _ProgressLine:
    """Compact live single-line status indicator when /thoughts is OFF."""
    def __init__(self, ui: _Ansi, label: str) -> None:
        self.ui, self.label, self.chars, self.last_t = ui, label, 0, 0.0

    def write(self, chunk: str) -> None:
        self.chars += len(chunk)
        now = time.monotonic()
        if now - self.last_t >= 0.08:
            self.last_t = now
            msg = f"  · {self.label} ({self.chars} chars...)"
            sys.stdout.write(f"\r\033[K{self.ui.dim(msg)}" if self.ui.enabled else f"\r{msg}")
            sys.stdout.flush()

    def clear(self) -> None:
        if self.ui.enabled:
            sys.stdout.write("\r\033[K")
        elif self.chars > 0:
            sys.stdout.write("\n")
        sys.stdout.flush()


def _quoted_block(text: str, ui: _Ansi, bar_color: str = "dim") -> str:
    bar = getattr(ui, bar_color)("│")
    cleaned = text.strip()
    return f"  {bar} {ui.dim('(empty)')}" if not cleaned else "\n".join(f"  {bar} {line}" for line in cleaned.splitlines())


def _format_mcts_rationale(info: StepStartInfo, epistemic_mode: str) -> str:
    reasons: List[str] = []
    st = info.mcts_stats.get(info.action, {})
    if info.action == ActionType.STOP:
        reasons.append("draft passed verification -> commit" if info.draft_status > 0.5 else ("stopping despite failed draft" if info.draft_status < -0.5 else ("missing candidate -> finalize" if not info.has_candidate else "committing current candidate")))
    elif info.action == ActionType.INSPECT:
        reasons.append("unchecked draft -> 12-D JEV + workspace check" if (abs(info.draft_status) <= 0.1 and info.has_candidate) else "re-inspecting draft")
    elif info.action == ActionType.BROWSE:
        reasons.append("grounding facts via real headless browser")
    elif info.action == ActionType.WORKSPACE:
        reasons.append("interacting with sandboxed project workspace")
    elif info.action in (ActionType.EXPLORE, ActionType.CHALLENGE):
        if info.draft_status < -0.5: reasons.append("draft failed verification -> repair/fork")
        if info.rep_ratio > 0.65: reasons.append(f"high repetition ({info.rep_ratio:.2f}) -> escape loop")
    elif info.action == ActionType.EXPLOIT:
        reasons.append("low-temperature refinement of current draft")

    if ACTION_SPECS[info.action].epistemic:
        if epistemic_mode == "ig": reasons.append(f"epistemic IG (IG_th={info.ig_theta:.2f}, IG_s={info.ig_state:.2f})")
        elif epistemic_mode == "rls_scale": reasons.append(f"RLS uncertainty (scale={info.rls_scale:.2f})")
    if st.get("scm_ready"):
        reasons.append(f"Pearl do={st.get('do_exp', 0.0):+.2f} (story={st.get('story', 'UNRESOLVED')}, bonus={st.get('causal_bonus', 0.0):+.2f})")
    elif st:
        reasons.append(f"Pearl SCM inactive ({st.get('scm_reason', 'n/a')})")
    if st.get("cf_mass", 0.0) > 0.0:
        reasons.append(f"CF prior mass={st['cf_mass']:.2f}")
    return "; ".join(reasons)


def print_step_start(info: StepStartInfo, epistemic_mode: str, ui: _Ansi, will_stream: bool) -> None:
    rls_str = f"{info.rls_val:+.2f}±{info.rls_scale:.2f}" if info.rls_ready else f"unready (scale={info.rls_scale:.2f})"
    d_str = ui.green(f"{info.draft_status:+.1f}") if info.draft_status > 0.5 else (ui.red(f"{info.draft_status:+.1f}") if info.draft_status < -0.5 else ui.dim(f"{info.draft_status:+.1f}"))
    print(f"\n{ui.cyan(f'┌─ [Step {info.step}]')} " + ui.dim(f"recon={info.recon_err:.2f} tempE={info.temporal_err:.2f} genE={info.gen_energy:.2f} pace={info.alpha:.3f} rep={info.rep_ratio:.2f}") + f" {ui.dim('draft=')}{d_str} " + ui.dim(f"│ RLS={rls_str}"), flush=True)
    if info.mcts_stats:
        print(f"  {ui.dim('MCTS Rollouts:')}", flush=True)
        for a, st in info.mcts_stats.items():
            scm_tag = ui.green("OK") if st["scm_ready"] else ui.dim(f"--:{st['scm_reason']}")
            line = f"{ACTION_SPECS[a].name:<9} N={st['visits']:>2} cf={st['cf_mass']:.2f} Q={st['mean']:+.2f} do={st['do_exp']:+.2f} c={st['causal_bonus']:+.2f} IG={st['ig_theta']:.2f}/{st['ig_state']:.2f} story={st['story']:<10} scm={scm_tag}"
            if a == info.action:
                print(f"  {ui.green('▸')} {ui.bold(line)}  {ui.bold(ui.green(f'◀ CHOSEN (π={info.propensity:.2f}, T={info.temperature:.2f})'))}", flush=True)
            else:
                print(f"    {ui.dim(line)}", flush=True)
    print(f"  {ui.dim('Why:')} {_format_mcts_rationale(info, epistemic_mode)}", flush=True)
    act_name = ACTION_SPECS[info.action].name
    if info.action == ActionType.STOP:
        if info.has_candidate:
            print(f"  {ui.green('Output [STOP]:')} Committed current draft.", flush=True)
        else:
            print(f"  {ui.green('Output [STOP]:')}{' (streaming)' if will_stream else ''}", flush=True)
    else:
        lbl_color = ui.magenta if info.action in (ActionType.BROWSE, ActionType.WORKSPACE) else (ui.yellow if info.action in (ActionType.EXPLORE, ActionType.CHALLENGE) else ui.blue)
        tag = " (streaming...)" if will_stream and info.action in (ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE) else ""
        print(f"  {lbl_color(f'Output [{act_name}]:')}{ui.dim(tag)}", flush=True)


def print_step_finish(trace: StepTrace, ui: _Ansi, was_streamed: bool) -> None:
    if not was_streamed and not (trace.action == ActionType.STOP and trace.has_candidate):
        bar_c = "green" if trace.action == ActionType.STOP else "dim"
        print(_quoted_block(trace.action_output, ui, bar_c), flush=True)
    if trace.hit_token_limit:
        print(f"  {ui.yellow('[TRUNCATED at max_tokens]')}", flush=True)
    if trace.auto_stop_text:
        if trace.auto_stop_text != trace.action_output:
            print(f"  {ui.yellow('Auto-STOP (max steps reached):')}", flush=True)
            print(_quoted_block(trace.auto_stop_text, ui, "yellow"), flush=True)
        else:
            print(f"  {ui.yellow('Auto-STOP (max steps reached):')} Committed updated draft.", flush=True)
    de_str = ui.green(f"{trace.delta_e:+.2f}") if trace.delta_e >= 0 else ui.yellow(f"{trace.delta_e:+.2f}")
    post_d = ui.green("PASS (+1.0)") if trace.post_draft_status > 0.5 else (ui.red("FAIL (-1.0)") if trace.post_draft_status < -0.5 else ui.dim("UNCHECKED (0.0)"))
    cf_note = f"  {ui.magenta(trace.cf_hint)}" if trace.cf_hint else ""
    print(f"  {ui.dim(f'└─ [/Step {trace.step}]')} dE={de_str}  {ui.dim(f'dS={trace.realized_ds:.2f}')}  status={post_d}  {ui.dim(f'rep={trace.post_rep_ratio:.2f}')}{cf_note}", flush=True)


def print_trace(title: str, traces: List[StepTrace]) -> None:
    print(f"\n--- {title} ---")
    hdr = f"{'st':>2} {'action':<9} {'pi':>4} {'H':>4} {'S':>4} {'chk':>4} {'rec':>4} {'dE':>5} {'IG_th':>5} {'IG_s':>5} {'dS':>5} {'rls_s':>5} {'do_E':>5} {'story':<5} {'scm':<3} {'cf_alt':<14}"
    print(hdr)
    print("-" * len(hdr))
    for t in traces:
        print(
            f"{t.step:>2} {ACTION_SPECS[t.action].name:<9} {t.propensity:>4.2f} {t.llm_entropy:>4.2f} {t.llm_surprisal:>4.2f} "
            f"{t.draft_status:>+4.1f} {t.recon_err:>4.2f} {t.delta_e:>+5.2f} {t.ig_theta:>5.2f} {t.ig_state:>5.2f} {t.realized_ds:>5.2f} "
            f"{t.rls_scale:>5.2f} {t.do_exp:>+5.2f} {t.story[:5]:<5} {'OK' if t.scm_ready else '--':<3} {t.cf_hint:<14} | {t.text.replace(chr(10), ' ')[:90]}"
        )


def _run_episode_with_streaming(
    agent: ActiveInferenceAgent, backend: TransformersLLMBackend, prompt: str,
    chat_mode: bool, learn: bool, defer_learning: bool,
    show_thoughts: bool, stream_enabled: bool, turn_label: str, ui: _Ansi,
) -> Tuple[bool, float, List[StepTrace]]:
    active_ep = agent.mcts.epistemic_mode
    prog_box: Dict[str, Optional[_ProgressLine]] = {"p": None}
    stream_box: Dict[str, Optional[_StreamBox]] = {"b": None}

    if show_thoughts:
        print(f"\n{ui.cyan('┌─ [Initial Draft]')}" + (ui.dim(" (streaming...)") if stream_enabled else ""), flush=True)
        if stream_enabled:
            sb = _StreamBox(ui, "dim")
            stream_box["b"] = sb
            backend.stream_cb = sb.write
    elif stream_enabled:
        pl = _ProgressLine(ui, f"{turn_label} | Initial Draft")
        prog_box["p"] = pl
        backend.stream_cb = pl.write
    else:
        print(ui.dim(f"  · {turn_label}: generating initial draft..."), flush=True)

    try:
        init = backend.reset_episode(prompt, chat_mode=chat_mode)
    finally:
        backend.stream_cb = None
        if stream_box["b"] is not None:
            stream_box["b"].finish()
            stream_box["b"] = None
        if prog_box["p"] is not None:
            prog_box["p"].clear()
            prog_box["p"] = None

    def _on_init(o: StepOutcome, recon: float, gen_e: float, alpha: float) -> None:
        if not show_thoughts:
            return
        if not stream_enabled:
            print(_quoted_block(o.text, ui), flush=True)
        trunc = f" {ui.yellow('[TRUNCATED]')}" if o.meta.get("hit_token_limit") else ""
        meta = ui.dim(f"H={o.llm_entropy:.2f}  S={o.llm_surprisal:.2f}  margin={o.logit_margin:.2f} │ recon={recon:.2f}  genE={gen_e:.2f}  pace={alpha:.3f}")
        print(f"  {ui.dim('└─ [/Initial Draft]')}{trunc}  {meta}", flush=True)

    def _on_step_start(info: StepStartInfo) -> None:
        will_gen = info.action in (ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE) or (info.action == ActionType.STOP and not info.has_candidate)
        if show_thoughts:
            print_step_start(info, active_ep, ui, will_stream=(stream_enabled and will_gen))
            if stream_enabled and will_gen:
                sb = _StreamBox(ui, "green" if info.action == ActionType.STOP else "dim")
                stream_box["b"] = sb
                backend.stream_cb = sb.write
        elif stream_enabled:
            act_n = ACTION_SPECS[info.action].name
            pl = _ProgressLine(ui, f"{turn_label} | Step {info.step}: {act_n}")
            prog_box["p"] = pl
            if will_gen:
                backend.stream_cb = pl.write
            else:
                pl.write("")

    def _on_step(trace: StepTrace) -> None:
        backend.stream_cb = None
        was_streamed = stream_box["b"] is not None
        if stream_box["b"] is not None:
            stream_box["b"].finish()
            stream_box["b"] = None
        if prog_box["p"] is not None:
            prog_box["p"].clear()
            prog_box["p"] = None
        if show_thoughts:
            print_step_finish(trace, ui, was_streamed=was_streamed)

    try:
        return agent.run_episode(
            backend, init, learn=learn, defer_learning=defer_learning,
            on_init=_on_init, on_step_start=_on_step_start, on_step=_on_step,
        )
    finally:
        backend.stream_cb = None
        if prog_box["p"] is not None:
            prog_box["p"].clear()


def run_ablation_suite(train_eps: int = 80, eval_eps: int = 100, inspect_cost: float = 0.16, inspect_fnr: float = 0.25, seed: int = 42) -> None:
    print(f"\n=== Controlled Ablation Suite (train={train_eps}, heldout_eval={eval_eps}, inspect_cost={inspect_cost:.2f}, inspect_fnr={inspect_fnr:.0%}) ===")
    base_train_env = SimulatedTrapLLM(seed=seed, trap_prob=0.60, inspect_fnr=inspect_fnr)
    heldout_tpl = base_train_env.clone_with_shifted_dynamics(seed=seed + 999, trap_prob=0.70, inspect_fnr=inspect_fnr, explore_escape=0.78, challenge_escape=0.68)
    print(f"{'Policy':<24} {'Overall':>8} {'Traps':>8} {'Easy':>8} {'Steps':>7} {'Inspects':>9} {'NetUtil':>9}")
    print("-" * 78)
    for pol in ("greedy", "fixed_temp", "critique_regen", "inspect_first"):
        ev_env = heldout_tpl.clone_with_shifted_dynamics(seed=seed + 999, trap_prob=0.70, inspect_fnr=inspect_fnr, explore_escape=0.78, challenge_escape=0.68)
        wins = traps = t_wins = easy = e_wins = tot_steps = tot_insp = 0
        for _ in range(eval_eps):
            init = ev_env.reset_episode()
            solved, steps, insp = run_fixed_policy_episode(ev_env, init, pol, max_steps=6)
            wins, tot_steps, tot_insp = wins + int(solved), tot_steps + steps, tot_insp + insp
            if bool(init.meta["is_trap"]): traps, t_wins = traps + 1, t_wins + int(solved)
            else: easy, e_wins = easy + 1, e_wins + int(solved)
        net_u = ((2 * wins - eval_eps) - 0.05 * (tot_steps - tot_insp) - inspect_cost * tot_insp) / eval_eps
        print(f"{pol:<24} {wins/eval_eps:>8.1%} {t_wins/max(1,traps):>8.1%} {e_wins/max(1,easy):>8.1%} {tot_steps/eval_eps:>7.2f} {tot_insp/eval_eps:>9.2f} {net_u:>+9.3f}")

    for ep_mode in ("none", "rls_scale", "ig"):
        tr_env = SimulatedTrapLLM(seed=seed, trap_prob=0.60, inspect_fnr=inspect_fnr)
        tr_env.G_valid, tr_env.G_conflict = base_train_env.G_valid.copy(), base_train_env.G_conflict.copy()
        agent = ActiveInferenceAgent(SimulatedTrapLLM.OBS_DIM, max_steps=6, epistemic_mode=ep_mode, inspect_cost=inspect_cost, seed=seed)
        for _ in range(train_eps):
            agent.run_episode(tr_env, tr_env.reset_episode(), learn=True)
        ev_env = heldout_tpl.clone_with_shifted_dynamics(seed=seed + 999, trap_prob=0.70, inspect_fnr=inspect_fnr, explore_escape=0.78, challenge_escape=0.68)
        wins = traps = t_wins = easy = e_wins = tot_steps = tot_insp = 0
        for _ in range(eval_eps):
            init = ev_env.reset_episode()
            solved, _, traces = agent.run_episode(ev_env, init, learn=False)
            steps, insp = len(traces), sum(1 for t in traces if t.action == ActionType.INSPECT)
            wins, tot_steps, tot_insp = wins + int(solved), tot_steps + steps, tot_insp + insp
            if bool(init.meta["is_trap"]): traps, t_wins = traps + 1, t_wins + int(solved)
            else: easy, e_wins = easy + 1, e_wins + int(solved)
        net_u = ((2 * wins - eval_eps) - 0.05 * (tot_steps - tot_insp) - inspect_cost * tot_insp) / eval_eps
        print(f"{f'pearl_mcts ({ep_mode})':<24} {wins/eval_eps:>8.1%} {t_wins/max(1,traps):>8.1%} {e_wins/max(1,easy):>8.1%} {tot_steps/eval_eps:>7.2f} {tot_insp/eval_eps:>9.2f} {net_u:>+9.3f}")


def run_simulation(episodes: int, seed: int, epistemic_mode: str, load_path: Optional[str], save_path: Optional[str]) -> None:
    env = SimulatedTrapLLM(seed=seed)
    agent = ActiveInferenceAgent.load(load_path) if load_path else ActiveInferenceAgent(SimulatedTrapLLM.OBS_DIM, max_steps=6, epistemic_mode=epistemic_mode, seed=seed)
    history = []
    for _ in range(episodes):
        init = env.reset_episode()
        solved, _, traces = agent.run_episode(env, init, learn=True)
        history.append((bool(init.meta["is_trap"]), solved, traces))
    if save_path:
        agent.save(save_path)
    late = history[-min(25, len(history)):]
    traps, easy = [r for r in late if r[0]], [r for r in late if not r[0]]
    print(f"\n=== Pearl MCTS Simulation (epistemic={epistemic_mode}, episodes={episodes}) ===")
    print(f"Late 25: overall={sum(r[1] for r in late)/len(late):.1%} | trap={sum(r[1] for r in traps)/max(1,len(traps)):.1%} | easy={sum(r[1] for r in easy)/max(1,len(easy)):.1%} | avg_steps={sum(len(r[2]) for r in late)/len(late):.2f}")
    if traps: print_trace("Sample Late DECEPTIVE TRAP Episode", traps[-1][2])
    if easy: print_trace("Sample Late EASY Episode", easy[-1][2])


def run_hf_train(model_name: str, passes: int, max_steps: int, max_tokens: int, epistemic_mode: str, seed: int, load_path: Optional[str], save_path: Optional[str], dtype: str = "auto") -> None:
    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype=dtype)
    tasks = build_hf_train_tasks()
    agent = ActiveInferenceAgent.load(load_path) if load_path else ActiveInferenceAgent(TransformersLLMBackend.OBS_DIM, max_steps=max_steps, epistemic_mode=epistemic_mode, seed=seed)
    rng = random.Random(seed)
    for p in range(passes):
        order = list(tasks)
        rng.shuffle(order)
        for task in order:
            solved, ret, traces = agent.run_episode(backend, backend.reset_episode(task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn), learn=True)
            print(f"[train pass {p+1}/{passes}] {task.name:<20} trap={str(task.is_trap):<5} solved={str(solved):<5} ret={ret:+.2f} | {' -> '.join(ACTION_SPECS[t.action].name for t in traces)}", flush=True)
    if save_path:
        agent.save(save_path)
        print(f"\nSaved checkpoint to {save_path} (episodes_seen={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})")


def run_hf_test(model_name: str, max_steps: int, max_tokens: int, policy: str, seed: int, load_path: Optional[str], dtype: str = "auto") -> None:
    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype=dtype)
    tasks = build_hf_test_tasks()
    agent = (ActiveInferenceAgent.load(load_path) if load_path else ActiveInferenceAgent(TransformersLLMBackend.OBS_DIM, max_steps=max_steps, epistemic_mode="ig", seed=seed)) if policy == "pearl_mcts" else None
    wins = total_steps = 0
    for task in tasks:
        init = backend.reset_episode(task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn)
        if policy == "pearl_mcts":
            assert agent is not None
            solved, _, traces = agent.run_episode(backend, init, learn=False)
            steps, acts = len(traces), " -> ".join(ACTION_SPECS[t.action].name for t in traces)
        else:
            solved, steps, _ = run_fixed_policy_episode(backend, init, policy, max_steps=max_steps)
            acts = policy
        wins, total_steps = wins + int(solved), total_steps + steps
        print(f"[held-out eval | {policy}] {task.name:<22} trap={str(task.is_trap):<5} solved={str(solved):<5} steps={steps} | {acts}", flush=True)
    print(f"\nHeld-Out Summary ({policy} on {model_name}): {wins}/{len(tasks)} ({wins/len(tasks):.1%}), avg_steps={total_steps/len(tasks):.2f}")


def _build_jev_and_tools(args: argparse.Namespace) -> Tuple[Optional[LocalJevEvaluator], Optional[PlaywrightBrowserTool], Optional[ProjectWorkspaceTool]]:
    jev = LocalJevEvaluator(args.jev_backend, args.jev_model, args.jev_url) if args.jev_backend != "none" else None
    browser = PlaywrightBrowserTool() if not args.no_tools else None
    workspace = ProjectWorkspaceTool(args.workspace_root, allow_exec=not args.no_exec) if not args.no_tools else None
    return jev, browser, workspace


def _print_framed_response(ui: _Ansi, turn_label: str, elapsed: float, acts: str, text: str) -> None:
    top = f"╔══ [BEGIN RESPONSE | {turn_label} | {elapsed:.1f}s] ════════════════════════════════════"
    bot = f"╚══ [END RESPONSE | {turn_label}] ═══════════════════════════════════════════════"
    print(f"\n{ui.bold(ui.green(top))}", flush=True)
    print(ui.dim(f"  Trajectory: [init] → {acts}"), flush=True)
    print(ui.dim("─" * 74), flush=True)
    print(text, flush=True)
    print(ui.bold(ui.green(bot)), flush=True)


def run_hf_single(args: argparse.Namespace) -> None:
    ui = _Ansi(False if args.no_color else None)
    jev, browser, workspace = _build_jev_and_tools(args)
    backend = TransformersLLMBackend(args.model, max_new_tokens=args.max_tokens, seed=args.seed, jev=jev, browser=browser, workspace=workspace, enable_tools=not args.no_tools, dtype=args.dtype)
    try:
        agent = ActiveInferenceAgent.load(args.load) if args.load else ActiveInferenceAgent(TransformersLLMBackend.OBS_DIM, max_steps=args.max_steps, epistemic_mode=args.epistemic_mode, seed=args.seed)
        t0 = time.perf_counter()
        _, _, traces = _run_episode_with_streaming(
            agent, backend, args.prompt, chat_mode=True, learn=(not args.eval_only), defer_learning=False,
            show_thoughts=args.thoughts, stream_enabled=(not args.no_stream), turn_label="Single Run", ui=ui,
        )
        elapsed = time.perf_counter() - t0
        if args.save and not args.eval_only:
            agent.save(args.save)
        print_trace(f"HuggingFace Run ({args.model})", traces)
        acts = " → ".join(ACTION_SPECS[t.action].name for t in traces) if traces else "(none)"
        _print_framed_response(ui, "Single Run", elapsed, acts, backend.current_draft)
    finally:
        backend.close()


def _print_chat_help(ui: _Ansi) -> None:
    print(ui.dim(
        "\nChat commands:\n"
        "  /help             Show commands\n"
        "  /new | /clear     Clear conversation history, browser log & pending turn\n"
        "  /thoughts         Toggle live thought process\n"
        "  /stream           Toggle live token-by-token streaming\n"
        "  /trace            Toggle compact telemetry table\n"
        "  /files            List active sandboxed project files\n"
        "  /web              Show current browser URL & grounded snippets\n"
        "  /learn            Toggle delayed JEV+user online learning\n"
        "  /good | /bad      Grade last turn (+1.0 / -1.0) immediately\n"
        "  /rate <value>     Grade last turn in [-1.0, +1.0]\n"
        "  /save [path]      Save controller checkpoint\n"
        "  /max-steps <N>    Set max cognitive steps per turn\n"
        "  /quit | /exit     Exit (closes browser & auto-saves if --save set)"
    ))


def _grade_and_apply(agent: ActiveInferenceAgent, reward: float, tag: str, reason: str, ui: _Ansi) -> bool:
    if agent.apply_delayed_feedback(reward) is None:
        print(ui.dim("  [No pending turn to grade]"))
        return False
    r_col = ui.green(f"{reward:+.2f}") if reward >= 0 else ui.red(f"{reward:+.2f}")
    print(f"  {ui.dim('↳ Learned from prev turn:')} r={r_col} {ui.magenta(f'[{tag}]')} {ui.dim(reason)} {ui.dim(f'(episodes={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})')}")
    return True


def run_hf_chat(args: argparse.Namespace) -> None:
    ui = _Ansi(False if args.no_color else None)
    print(ui.dim(f"Loading generator '{args.model}' (dtype={args.dtype}) & JEV evaluator ({args.jev_backend})..."), flush=True)
    jev, browser, workspace = _build_jev_and_tools(args)
    backend = TransformersLLMBackend(
        args.model, max_new_tokens=args.max_tokens, seed=args.seed,
        jev=jev, browser=browser, workspace=workspace, enable_tools=not args.no_tools, dtype=args.dtype,
    )
    try:
        agent = ActiveInferenceAgent.load(args.load) if args.load else ActiveInferenceAgent(TransformersLLMBackend.OBS_DIM, max_steps=args.max_steps, epistemic_mode=args.epistemic_mode, seed=args.seed)
        agent.max_steps = agent.mcts.max_steps = args.max_steps
        show_thoughts, stream_enabled, show_trace_table = True, (not args.no_stream), False
        learned_any, learn_in_chat, turn_idx = False, args.learn, 0
        active_ep, rls_ready = agent.mcts.epistemic_mode, (agent.rls.noise_shape > 0.0)
        jev_desc = f"{jev.backend}:{jev.model_name}" if (jev and jev.active) else "disabled"
        ws_desc = str(workspace.root) if workspace else "disabled"

        print("\n" + ui.bold(ui.cyan("═══ Pearl MCTS + Predictive Coding Terminal Chat ═══")))
        print(f"  Generator  : {ui.bold(args.model)} {ui.dim(f'(device={backend.device}, dtype={backend.model_dtype}, max_tokens={args.max_tokens}, stream={stream_enabled})')}")
        print(f"  Evaluator  : {ui.magenta(jev_desc)}  │  Workspace: {ui.dim(ws_desc)}  │  Browser: {'Playwright Chromium' if browser else 'off'}")
        print(f"  Controller : {'checkpoint=' + args.load if args.load else 'fresh'} " + ui.dim(f"│ episodes={agent.episodes_seen} │ pearl_rows={len(agent.pearl.history)} │ rls_ready={rls_ready} │ epistemic={active_ep} │ max_steps={agent.max_steps}"))
        print(f"  Learning   : {ui.green('ON (user reaction + 12-D JEV reward)') if learn_in_chat else ui.dim('OFF (use --learn or /learn)')}")
        _print_chat_help(ui)

        while True:
            try:
                user_input = input(ui.bold(ui.blue(f"\nYou [Turn {turn_idx + 1}]> "))).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting chat.")
                break
            if not user_input:
                continue

            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
                if cmd in ("/quit", "/exit", "/q"):
                    print("Exiting chat."); break
                if cmd in ("/help", "/?"):
                    _print_chat_help(ui); continue
                if cmd in ("/new", "/clear", "/reset"):
                    backend.clear_chat_history(); agent.pending_episode = None; agent.manifold.reset_state(reset_precision=False); turn_idx = 0
                    print(ui.dim("  [Cleared conversation history, browser log, and belief state]")); continue
                if cmd == "/thoughts":
                    show_thoughts = not show_thoughts
                    print(ui.dim(f"  [Live thought process: {'ON' if show_thoughts else 'OFF'}]")); continue
                if cmd == "/stream":
                    stream_enabled = not stream_enabled
                    print(ui.dim(f"  [Token streaming: {'ON' if stream_enabled else 'OFF'}]")); continue
                if cmd == "/trace":
                    show_trace_table = not show_trace_table
                    print(ui.dim(f"  [Compact telemetry table: {'ON' if show_trace_table else 'OFF'}]")); continue
                if cmd == "/files":
                    if workspace is None: print(ui.dim("  [Workspace disabled]"))
                    else:
                        print(ui.dim(f"  Project: {workspace.active_project or '(none yet; root=' + str(workspace.root) + ')'}"))
                        for f in workspace.list_tree(): print(f"    {f}")
                    continue
                if cmd == "/web":
                    if browser is None: print(ui.dim("  [Browser disabled]"))
                    else: print(ui.dim(f"  Last URL: {browser.last_url or '(none)'} ({len(browser.evidence_log)} cached snapshots)"))
                    continue
                if cmd == "/learn":
                    learn_in_chat = not learn_in_chat
                    if not learn_in_chat: agent.pending_episode = None
                    print(ui.dim(f"  [Delayed JEV+user learning: {'ON' if learn_in_chat else 'OFF'}]")); continue
                if cmd == "/good":
                    learned_any = _grade_and_apply(agent, +1.0, "EXPLICIT_GOOD", "user marked turn good", ui) or learned_any; continue
                if cmd == "/bad":
                    learned_any = _grade_and_apply(agent, -1.0, "EXPLICIT_BAD", "user marked turn bad", ui) or learned_any; continue
                if cmd == "/rate":
                    try:
                        val = float(arg)
                        learned_any = _grade_and_apply(agent, val, "EXPLICIT_RATE", f"user rated {val:+.2f}", ui) or learned_any
                    except ValueError:
                        print(ui.yellow("  Usage: /rate <float in [-1.0, 1.0]>"))
                    continue
                if cmd == "/save":
                    target = arg or args.save
                    if not target: print(ui.yellow("  Usage: /save <path> (or pass --save)"))
                    else:
                        agent.save(target)
                        print(ui.green(f"  [Saved checkpoint to {target} (episodes={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})]"))
                    continue
                if cmd in ("/max-steps", "/max_steps"):
                    try:
                        n_steps = int(arg)
                        if n_steps < 1: raise ValueError
                        agent.max_steps = agent.mcts.max_steps = n_steps
                        print(ui.dim(f"  [Set max_steps={n_steps}]"))
                    except ValueError:
                        print(ui.yellow("  Usage: /max-steps <positive integer>"))
                    continue
                print(ui.yellow(f"  Unknown command '{cmd}'. Type /help for commands.")); continue

            if learn_in_chat and agent.pending_episode is not None:
                pend = agent.pending_episode
                reward, lbl, reason = backend.grade_user_followup(pend.user_prompt, pend.final_answer, user_input, pend.hit_token_limit, pend.final_draft_status)
                if pend.last_jev_score is not None:
                    jev_r = 2.0 * pend.last_jev_score - 1.0
                    if reward is not None:
                        reward, lbl, reason = 0.65 * reward + 0.35 * jev_r, f"{lbl}+12D", f"{reason}; 12D={pend.last_jev_score:.2f}"
                    elif abs(jev_r) >= 0.25:
                        reward, lbl, reason = 0.60 * jev_r, "JEV_12D", f"12D composite={pend.last_jev_score:.2f} (user neutral)"
                if reward is not None:
                    learned_any = _grade_and_apply(agent, reward, lbl, reason, ui) or learned_any
                else:
                    agent.pending_episode = None
                    print(ui.dim(f"  ↳ Skipped learning prev turn [{lbl}]: {reason}"))

            turn_idx += 1
            turn_label = f"Turn {turn_idx}"
            t0 = time.perf_counter()
            try:
                _, _, traces = _run_episode_with_streaming(
                    agent, backend, user_input, chat_mode=True, learn=False, defer_learning=learn_in_chat,
                    show_thoughts=show_thoughts, stream_enabled=stream_enabled, turn_label=turn_label, ui=ui,
                )
            except KeyboardInterrupt:
                backend.stream_cb = None
                agent.pending_episode = None
                print(ui.yellow(f"\n  [{turn_label} interrupted by user]"), flush=True)
                continue

            elapsed = time.perf_counter() - t0
            if show_trace_table:
                print_trace(f"{turn_label} Telemetry ({args.model})", traces)
            acts = " → ".join(ACTION_SPECS[t.action].name for t in traces) if traces else "(none)"
            _print_framed_response(ui, turn_label, elapsed, acts, backend.current_draft)
            backend.commit_chat_turn(user_input, backend.current_draft)

        if args.save and (learn_in_chat or learned_any):
            agent.save(args.save)
            print(ui.green(f"Saved chat checkpoint to {args.save} (episodes={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})"))
    finally:
        backend.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Judea Pearl Driven MCTS + Predictive Coding LLM Controller")
    parser.add_argument("--mode", choices=["sim", "ablation", "hf-train", "hf-test", "hf", "hf-chat"], default="ablation")
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--epistemic-mode", choices=["none", "rls_scale", "ig"], default="ig")
    parser.add_argument("--inspect-cost", type=float, default=0.16)
    parser.add_argument("--inspect-fnr", type=float, default=0.25)
    parser.add_argument("--policy", choices=["greedy", "fixed_temp", "critique_regen", "inspect_first", "pearl_mcts"], default="pearl_mcts")
    parser.add_argument("--model", type=str, default="google/gemma-4-12B-it")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Model precision (default auto -> bf16 on M4 Max)")
    parser.add_argument("--no-stream", action="store_true", help="Disable live token-by-token streaming")
    parser.add_argument("--prompt", type=str, default="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many dollars does the ball cost? End with FINAL: <number>.")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--jev-backend", choices=["auto", "bev", "bev-pro", "laya", "http", "none"], default="auto")
    parser.add_argument("--jev-model", type=str, default=None, help="Override JEV model ID (defaults per backend)")
    parser.add_argument("--jev-url", type=str, default=None, help="Base URL for /v1/systemone (e.g. Kev MLX server)")
    parser.add_argument("--workspace-root", type=str, default="./agent_projects")
    parser.add_argument("--no-exec", action="store_true", help="Disable shell/pytest execution inside workspace")
    parser.add_argument("--no-tools", action="store_true", help="Disable BROWSE and WORKSPACE tools")
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--learn", action="store_true", help="Enable delayed user+12D JEV learning in hf-chat")
    parser.add_argument("--thoughts", action="store_true", help="Print live thought process in hf mode")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "sim":
        run_simulation(args.episodes, args.seed, args.epistemic_mode, args.load, args.save)
    elif args.mode == "ablation":
        run_ablation_suite(args.episodes, args.eval_episodes, args.inspect_cost, args.inspect_fnr, args.seed)
    elif args.mode == "hf-train":
        run_hf_train(args.model, args.passes, args.max_steps, args.max_tokens, args.epistemic_mode, args.seed, args.load, args.save, dtype=args.dtype)
    elif args.mode == "hf-test":
        run_hf_test(args.model, args.max_steps, args.max_tokens, args.policy, args.seed, args.load, dtype=args.dtype)
    elif args.mode == "hf-chat":
        run_hf_chat(args)
    else:
        run_hf_single(args)


if __name__ == "__main__":
    main()