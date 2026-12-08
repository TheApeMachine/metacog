from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import pickle
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

import numpy as np

from action import ActionType, ACTION_SPECS, ALL_ACTIONS, CORE_ACTIONS, encode_action_vec
from backends import StepOutcome
from causal import CausalCategory, CounterfactualEstimator, PearlCausalEngine
from mcts import CausalMCTS, build_q_features, build_v_features
from pace import PaceController
from resonance import ResonanceManifold
from rls import ActionRLS, DualHiddenErrorRLS, RLS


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
    policy_mass: float = 1.0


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
    critique: str = ""
    restored_best: str = ""
    jev_composite: Optional[float] = None
    jev_delta: Optional[float] = None
    mcts_stats: Dict[ActionType, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class PendingEpisode:
    user_prompt: str
    final_answer: str
    hit_token_limit: bool
    final_draft_status: float
    obs_0: np.ndarray
    step_transitions: List[Tuple[np.ndarray, int, np.ndarray, float, bool]]
    episode_records: List[Tuple[np.ndarray, np.ndarray, ActionType, float, float, float, float, float]]
    traces: List[StepTrace]
    final_action_cost: float
    last_jev_score: Optional[float] = None
    probe_observations: List[Tuple[np.ndarray, float]] = field(default_factory=list)
    modality: str = "general"


@dataclass
class FailureDossierEntry:
    dossier_id: str
    timestamp: str
    weight_commit_id: str
    prompt: str
    modality: str
    step0_draft: str
    final_draft: str
    solved: bool
    chi_0: float
    ent_0: float
    max_rep_ratio: float
    verifier_blind_warning: bool
    prompt_do_estimates: Dict[str, float]
    causal_substrate_defect: bool
    h0_unit: Optional[List[float]] = None
    trajectory: List[str] = field(default_factory=list)


class ActiveInferenceAgent:
    SCHEMA_VERSION = 7

    def __init__(self, obs_dim: int = 23, max_steps: int = 6, epistemic_mode: str = "ig", inspect_cost: float = 0.05, step_cost: float = 0.05, seed: int = 42, use_hidden_probe: bool = False) -> None:
        self.schema_version = self.SCHEMA_VERSION
        self.obs_dim = obs_dim
        self.arch = [obs_dim, max(12, obs_dim // 2), 6]
        self.inspect_cost = inspect_cost
        self.use_hidden_probe = bool(use_hidden_probe)
        self.proj_matrix: Optional[np.ndarray] = None
        self.proj_hidden_size: Optional[int] = None
        self.h_mean: Optional[np.ndarray] = None
        self.h_count: int = 0
        self.manifold = ResonanceManifold(self.arch, len(ALL_ACTIONS), len(ALL_ACTIONS) + 1, alpha=0.04, seed=seed)
        self.rls = RLS(self.arch[-1] + 2, initial_variance=1.0, forgetting_factor=0.995)
        self.action_rls = ActionRLS(len(ALL_ACTIONS), dimension=12, initial_variance=1.0, forgetting_factor=0.992)
        self.conflict_rls = ActionRLS(len(ALL_ACTIONS), dimension=self.arch[-1] + 2, initial_variance=1.0, forgetting_factor=0.99)
        self.hidden_probe = DualHiddenErrorRLS(prior_variance=2.0, forgetting_factor=0.992, max_window=256)
        self.pace = PaceController(initial_alpha=0.04, min_alpha=0.008, max_alpha=0.14, window=48)
        self.pearl = PearlCausalEngine(max_rows=350)
        self.cf_estimator = CounterfactualEstimator(len(ALL_ACTIONS), len(PearlCausalEngine.BACKDOOR_COLS))
        self.mcts = CausalMCTS(
            self.manifold, self.rls, self.pearl, self.cf_estimator,
            epistemic_mode=epistemic_mode, step_cost=step_cost, max_steps=max_steps, seed=seed,
            action_rls=self.action_rls, conflict_rls=self.conflict_rls,
        )
        self.max_steps, self.episodes_seen = max_steps, 0
        self.pending_episode: Optional[PendingEpisode] = None
        self.weight_commit_id: str = "base"
        self.weight_commit_history: List[Dict[str, Any]] = []
        self.failure_dossiers: List[FailureDossierEntry] = []

    def _ensure_wsp_fields(self) -> None:
        if not hasattr(self, "weight_commit_id"):
            self.weight_commit_id = "base"
        if not hasattr(self, "weight_commit_history"):
            self.weight_commit_history = []
        if not hasattr(self, "failure_dossiers"):
            self.failure_dossiers = []
        if hasattr(self, "pearl") and hasattr(self.pearl, "_ensure_commit_tracking"):
            self.pearl._ensure_commit_tracking()
        if hasattr(self, "hidden_probe") and not hasattr(self.hidden_probe, "active_commit_id"):
            self.hidden_probe.active_commit_id = self.weight_commit_id
            self.hidden_probe.commit_ids = [self.weight_commit_id] * len(self.hidden_probe.y_buf)
            self.hidden_probe.commit_weights = [1.0] * len(self.hidden_probe.y_buf)

    def save(self, path: str) -> None:
        # Never persist an unresolved conversational pending_episode across restarts
        saved_pending = self.pending_episode
        self.pending_episode = None
        try:
            with open(path, "wb") as f:
                pickle.dump(self, f)
        finally:
            self.pending_episode = saved_pending

    @classmethod
    def load(cls, path: str) -> "ActiveInferenceAgent":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Checkpoint {path} is not an ActiveInferenceAgent")
        obj.pending_episode = None
        obj._ensure_wsp_fields()
        return obj

    def _commit_episode_records(self, episode_records: List[Tuple[np.ndarray, np.ndarray, ActionType, float, float, float, float, float]], traces: List[StepTrace]) -> float:
        gamma, n_rec = 0.90, len(episode_records)
        returns, running = [0.0] * n_rec, 0.0
        for idx in range(n_rec - 1, -1, -1):
            running = episode_records[idx][5] + gamma * running
            returns[idx] = running
        for idx, (rec_z, rec_c, rec_act, rec_prop, rec_de, step_r_idx, rec_temp, rec_conflict) in enumerate(episode_records):
            ret = returns[idx]
            rec_v = build_v_features(rec_z, rec_conflict, float(rec_c[5]))
            self.rls.observe(rec_v, ret)
            self.action_rls.observe(int(rec_act), build_q_features(rec_z, rec_c, conflict_sig=rec_conflict), ret)
            if idx == n_rec - 1:
                td_target = step_r_idx
            else:
                next_rec = episode_records[idx + 1]
                self.conflict_rls.observe(int(rec_act), rec_v, float(next_rec[7]))
                if self.rls.noise_shape >= 3.0:
                    next_v_feat = build_v_features(next_rec[0], next_rec[7], float(next_rec[1][5]))
                    next_v = float(np.clip(self.rls.predict(next_v_feat).value, -1.5, 1.5))
                    td_target = float(np.clip(step_r_idx + gamma * next_v, -2.0, 2.0))
                else:
                    td_target = ret
            rec_w = np.concatenate([rec_z, rec_c])
            row = np.zeros(PearlCausalEngine.ROW_DIM, dtype=np.float64)
            row[PearlCausalEngine.BACKDOOR_COLS], row[PearlCausalEngine.MEDIATOR_COL], row[PearlCausalEngine.TARGET_COL] = rec_w, rec_de, td_target
            row[PearlCausalEngine.ACTION_ONEHOT_OFFSET + int(rec_act)], row[PearlCausalEngine.TEMP_COL], row[PearlCausalEngine.PROPENSITY_COL] = 1.0, rec_temp, rec_prop
            self.pearl.append_row(row, commit_id=getattr(self, "weight_commit_id", "base"))
            best_cf_act, best_cf_val = None, -1e9
            alts = [alt for alt in ALL_ACTIONS if alt != rec_act]
            cf_batch = self.pearl.abductive_counterfactual_batch(row, alts)
            for alt, (cf_val, cf_prec) in cf_batch.items():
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
        gen_plast = max(0.05, 0.5 * (r + 1.0))
        self.manifold.reset_state(reset_precision=False)
        self.manifold.settle(pending.obs_0, advance_temporal=True)
        for obs_next, act_idx, act_vec, step_plast, is_last in pending.step_transitions:
            self.manifold.settle(obs_next, prev_action_idx=act_idx, prev_action_vec=act_vec, advance_temporal=False)
            eff_plast = gen_plast if is_last else min(gen_plast, step_plast)
            self.manifold.learn(prev_action_idx=act_idx, prev_action_vec=act_vec, plasticity_scale=eff_plast)
        self.manifold.reset_state(reset_precision=False)
        records = list(pending.episode_records)
        last = records[-1]
        records[-1] = (last[0], last[1], last[2], last[3], last[4], r - pending.final_action_cost, last[6], last[7])
        self._commit_episode_records(records, pending.traces)
        if self.use_hidden_probe and pending.probe_observations:
            fb_y = -1.0 if r > 0.0 else 1.0
            obs_list = list(pending.probe_observations)
            h_last, _ = obs_list[-1]
            obs_list[-1] = (h_last, fb_y)
            ep_mod = getattr(pending, "modality", None)
            for h_obs, y_obs in obs_list:
                self.hidden_probe.observe(
                    h_obs,
                    y_obs,
                    update_mean=False,
                    commit_id=getattr(self, "weight_commit_id", "base"),
                    modality=ep_mod,
                )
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
        chat_mode = bool(getattr(env, "chat_mode", False))
        ep_modality = str(
            getattr(env, "current_task_kind", None)
            or (env._infer_task_kind(getattr(env, "task_prompt", ""), chat_mode=chat_mode) if hasattr(env, "_infer_task_kind") else "general")
        )
        eval_mode = (not learn) and (not defer_learning)
        traces: List[StepTrace] = []
        episode_records: List[Tuple[np.ndarray, np.ndarray, ActionType, float, float, float, float, float]] = []
        obs_0 = outcome.observation.copy()
        step_transitions: List[Tuple[np.ndarray, int, np.ndarray, float, bool]] = []
        draft_id: int = 0
        probe_obs_by_draft: Dict[int, Tuple[np.ndarray, float]] = {}
        init_h = outcome.meta.get("hidden_state")
        active_draft_h: Optional[np.ndarray] = None if init_h is None else np.asarray(init_h, dtype=np.float64).copy()
        if self.use_hidden_probe and not eval_mode and active_draft_h is not None:
            self.hidden_probe.observe_unlabeled(active_draft_h)

        for step in range(self.max_steps):
            recon_err = self.manifold.reconstruction_error()
            temporal_err, _ = self.manifold.temporal_error()
            pred_energy = self.manifold.prediction_energy()
            if not eval_mode:
                alpha, _, _ = self.pace.update(recon_err)
                self.manifold.set_alpha(alpha)
            else:
                alpha = self.pace.current_alpha
            if self.use_hidden_probe and active_draft_h is not None:
                probe_pred = self.hidden_probe.predict(active_draft_h)
                conflict_sig = float(math.tanh(probe_pred.value)) if probe_pred.ready else 0.0
                ctrl_conflict = conflict_sig
            else:
                conflict_sig = self.pace.standardized_surprise(recon_err)
                ctrl_conflict = recon_err

            z_top = self.manifold.top_state()
            rls_pred = self.rls.predict(build_v_features(z_top, conflict_sig, outcome.draft_status))
            jev_comp_cur = float(getattr(outcome, "jev_composite", 0.0))
            controls_c = np.array([
                outcome.llm_entropy, outcome.llm_surprisal, outcome.logit_margin,
                ctrl_conflict, temporal_err, outcome.draft_status, outcome.rep_ratio,
                1.0 if outcome.has_web_evidence else 0.0, 1.0 if outcome.has_workspace else 0.0,
                1.0 if outcome.has_memory_evidence else 0.0,
                1.0 if outcome.has_candidate else 0.0, jev_comp_cur,
            ], dtype=np.float64)

            if defer_learning:
                explore_eps, boltzmann_t = (0.05 if self.episodes_seen < 12 else 0.03), 0.14
            elif learn:
                explore_eps, boltzmann_t = (0.25 if self.episodes_seen < 12 else 0.08), (0.60 if self.episodes_seen < 12 else 0.20)
            else:
                explore_eps, boltzmann_t = 0.0, 0.0

            if hasattr(env, "legal_actions"):
                legal_acts = env.legal_actions(step, self.max_steps)
            else:
                legal_acts = [
                    a for a in avail_acts
                    if (outcome.has_candidate or a not in (ActionType.STOP, ActionType.INSPECT, ActionType.CHALLENGE))
                    and (a != ActionType.INSPECT or (abs(outcome.draft_status) <= 0.1 and step < self.max_steps - 1))
                ]
                if not legal_acts:
                    legal_acts = list(avail_acts)

            if hasattr(env, "compute_action_priors"):
                action_priors, _ = env.compute_action_priors(legal_acts)
            else:
                action_priors = None
            policy_mass = float(getattr(env, "last_policy_mass", 1.0))

            action, propensity, mcts_stats = self.mcts.search(
                z_top, controls_c, step, pred_energy, outcome.has_candidate,
                available_actions=legal_acts,
                iterations=45, explore_eps=explore_eps, boltzmann_temp=boltzmann_t,
                action_priors=action_priors, eval_mode=eval_mode,
                inspect_cost=self.inspect_cost, episodes_seen=self.episodes_seen,
                all_available_actions=list(avail_acts),
                root_inspected=(abs(outcome.draft_status) > 0.1),
                conflict_sig=conflict_sig,
                root_draft_status=outcome.draft_status,
            )
            spec, st_info = ACTION_SPECS[action], mcts_stats[action]
            q_feat = build_q_features(z_top, controls_c, conflict_sig=conflict_sig)
            z_next_pred = z_top if action == ActionType.STOP else self.manifold.predict_next_top(z_top, int(action), encode_action_vec(action))
            ig_theta_a = self.action_rls.predict(int(action), q_feat).ig_theta
            ig_state_a = self.manifold.laplace_state_ig(z_next_pred)
            if step == 0:
                self.manifold.advance_temporal_state()

            if on_step_start is not None:
                on_step_start(StepStartInfo(
                    step, action, propensity, spec.temperature, recon_err, temporal_err, cur_gen_energy,
                    rls_pred.value, rls_pred.scale, rls_pred.ready, ig_theta_a, ig_state_a,
                    alpha, outcome.rep_ratio, outcome.draft_status, outcome.has_candidate, mcts_stats,
                    policy_mass=policy_mass,
                ))

            next_outcome = env.step(action)
            pre_stop_is_ext = bool(next_outcome.is_external_obs)
            pre_stop_h = next_outcome.meta.get("hidden_state")
            if self.use_hidden_probe and action == ActionType.INSPECT and active_draft_h is not None:
                if next_outcome.verifier_signal >= 0.9:
                    probe_obs_by_draft[draft_id] = (active_draft_h.copy(), -1.0)
                elif next_outcome.verifier_signal <= -0.9:
                    probe_obs_by_draft[draft_id] = (active_draft_h.copy(), 1.0)
            self.manifold.settle(next_outcome.observation, prev_action_idx=int(action), prev_action_vec=encode_action_vec(action), advance_temporal=False)
            next_gen_energy = self.manifold.generative_prediction_energy()
            raw_delta_e = cur_gen_energy - next_gen_energy
            realized_ds = self.manifold.realized_state_kl()

            trace = StepTrace(
                step, action, propensity, spec.temperature, outcome.llm_entropy, outcome.llm_surprisal,
                outcome.rep_ratio, outcome.draft_status, recon_err, temporal_err, cur_gen_energy, raw_delta_e,
                rls_pred.value, rls_pred.scale, ig_theta_a, ig_state_a, realized_ds, alpha,
                float(st_info["do_exp"]), str(st_info["story"]), bool(st_info["scm_ready"]), "",
                outcome.text, next_outcome.text, "", next_outcome.draft_status, next_outcome.verifier_signal,
                next_outcome.rep_ratio, rls_pred.ready, pred_energy, outcome.has_candidate, 0.0,
                bool(next_outcome.meta.get("hit_token_limit", False)),
                str(next_outcome.meta.get("critique", "")),
                str(next_outcome.meta.get("restored_best", "")),
                next_outcome.meta.get("jev_composite"),
                next_outcome.meta.get("jev_delta"),
                mcts_stats,
            )
            traces.append(trace)

            action_cost = self.inspect_cost if action == ActionType.INSPECT else self.mcts.step_cost
            is_final = next_outcome.done or (step + 1 >= self.max_steps)

            if is_final:
                if not next_outcome.done:
                    step_plast_cur = 0.20 if next_outcome.verifier_signal < 0 else 1.0
                    step_transitions.append((next_outcome.observation.copy(), int(action), encode_action_vec(action), step_plast_cur, False))
                    self.manifold.advance_temporal_state()
                    stop_outcome = env.step(ActionType.STOP)
                    self.manifold.settle(stop_outcome.observation, prev_action_idx=int(ActionType.STOP), prev_action_vec=encode_action_vec(ActionType.STOP), advance_temporal=False)
                    trace.auto_stop_text = stop_outcome.text
                    trace.post_draft_status = stop_outcome.draft_status
                    trace.post_verifier_signal = stop_outcome.verifier_signal
                    if stop_outcome.meta.get("restored_best"):
                        trace.restored_best = str(stop_outcome.meta["restored_best"])
                    next_outcome = stop_outcome
                    step_transitions.append((next_outcome.observation.copy(), int(ActionType.STOP), encode_action_vec(ActionType.STOP), 1.0, True))
                else:
                    step_transitions.append((next_outcome.observation.copy(), int(action), encode_action_vec(action), 1.0, True))

                trace.text = f"{trace.text}\n  -> FINAL: {next_outcome.text}"
                if next_outcome.solved is not None:
                    solved = bool(next_outcome.solved)
                    terminal_r = 1.0 if solved else -1.0
                else:
                    jev_c = getattr(getattr(env, "jev", None), "last_composite", None)
                    if not defer_learning and jev_c is None and hasattr(env, "evaluate_final_draft_for_learning"):
                        jev_c = env.evaluate_final_draft_for_learning()
                    if jev_c is not None:
                        terminal_r = float(np.clip(2.0 * float(jev_c) - 1.0, -1.0, 1.0))
                        solved = float(jev_c) >= 0.60
                    else:
                        terminal_r = float(np.clip(next_outcome.draft_status, -1.0, 1.0))
                        solved = next_outcome.draft_status > 0.0
                step_r = terminal_r - action_cost
                trace.step_reward = step_r
                episode_records.append((z_top, controls_c, action, propensity, raw_delta_e, step_r, spec.temperature, conflict_sig))
                if self.use_hidden_probe:
                    final_is_new_gen = (
                        action != ActionType.STOP
                        and not pre_stop_is_ext
                        and pre_stop_h is not None
                    )
                    final_id = (draft_id + 1) if final_is_new_gen else draft_id
                    final_draft_h = (
                        np.asarray(pre_stop_h, dtype=np.float64)
                        if final_is_new_gen
                        else active_draft_h
                    )
                    if final_draft_h is not None:
                        probe_obs_by_draft[final_id] = (final_draft_h.copy(), -1.0 if solved else 1.0)
                probe_observations = list(probe_obs_by_draft.values())

                if defer_learning:
                    final_text = getattr(env, "current_draft", next_outcome.text)
                    hit_lim = bool(getattr(env, "current_draft_truncated", next_outcome.meta.get("hit_token_limit", False)))
                    last_jev = getattr(getattr(env, "jev", None), "last_composite", None)
                    self.pending_episode = PendingEpisode(
                        getattr(env, "task_prompt", ""), final_text, hit_lim, next_outcome.draft_status,
                        obs_0, step_transitions, episode_records, traces, action_cost, last_jev_score=last_jev,
                        probe_observations=probe_observations, modality=ep_modality,
                    )
                    if on_step is not None:
                        on_step(trace)
                    return solved, 0.0, traces

                if learn:
                    # Replay transitions with outcome-gated generative plasticity (W, R)
                    # while keeping transition model (A, B) learning across all steps.
                    gen_plast = 1.0 if solved else 0.05
                    self.manifold.reset_state(reset_precision=False)
                    self.manifold.settle(obs_0, advance_temporal=True)
                    for obs_next, act_idx, act_vec, step_plast, is_last in step_transitions:
                        self.manifold.settle(obs_next, prev_action_idx=act_idx, prev_action_vec=act_vec, advance_temporal=False)
                        eff_plast = (gen_plast if is_last else min(gen_plast, step_plast))
                        self.manifold.learn(prev_action_idx=act_idx, prev_action_vec=act_vec, plasticity_scale=eff_plast)
                    self.manifold.reset_state(reset_precision=False)
                    ret0 = self._commit_episode_records(episode_records, traces)
                    if self.use_hidden_probe:
                        cid = getattr(self, "weight_commit_id", "base")
                        for h_obs, y_obs in probe_observations:
                            self.hidden_probe.observe(h_obs, y_obs, update_mean=False, commit_id=cid, modality=ep_modality)
                    if on_step is not None:
                        on_step(trace)
                    return solved, ret0, traces

                if on_step is not None:
                    on_step(trace)
                return solved, terminal_r, traces

            if action == ActionType.INSPECT:
                jev_delta = next_outcome.meta.get("jev_delta")
                if chat_mode and jev_delta is not None and float(jev_delta) > 0.02:
                    info_r = 0.12 * float(jev_delta)
                else:
                    info_r = 0.0
                step_r = info_r - action_cost
            elif action in (ActionType.BROWSE, ActionType.WORKSPACE, ActionType.MEMORY):
                tool_bonus = 0.06 if next_outcome.verifier_signal > 0 else -0.15
                step_r = tool_bonus - action_cost
            else:
                rep_pen = -0.22 if next_outcome.rep_ratio >= 0.70 else 0.0
                step_r = rep_pen - action_cost

            trace.step_reward = step_r
            if on_step is not None:
                on_step(trace)
            episode_records.append((z_top, controls_c, action, propensity, raw_delta_e, step_r, spec.temperature, conflict_sig))
            step_plast = 0.20 if next_outcome.verifier_signal < 0 else 1.0
            step_transitions.append((next_outcome.observation.copy(), int(action), encode_action_vec(action), step_plast, False))
            if not pre_stop_is_ext and pre_stop_h is not None:
                active_draft_h = np.asarray(pre_stop_h, dtype=np.float64).copy()
                draft_id += 1
                if self.use_hidden_probe and not eval_mode:
                    self.hidden_probe.observe_unlabeled(active_draft_h)
            self.manifold.advance_temporal_state()
            cur_gen_energy, outcome = next_gen_energy, next_outcome

        return False, -1.0, traces

    def evaluate_substrate_defect_trigger(
        self,
        prompt: str,
        modality: str,
        step0_draft: str,
        final_draft: str,
        solved: bool,
        w_0: np.ndarray,
        chi_0: float,
        ent_0: float,
        traces: List[StepTrace],
        h0_unit: Optional[np.ndarray] = None,
        defect_threshold: float = 0.0,
    ) -> Optional[FailureDossierEntry]:
        """Emit a Sleep-phase failure dossier only when evidence points to a substrate circuit defect."""
        self._ensure_wsp_fields()
        max_rep = max(
            [float(getattr(t, "post_rep_ratio", 0.0)) for t in traces]
            + [float(getattr(t, "rep_ratio", 0.0)) for t in traces],
            default=0.0,
        )
        failed_or_loop = (not solved) or (max_rep >= 0.70)
        probe_flag = (chi_0 > 0.0) if self.hidden_probe.ready else (max_rep >= 0.70 or not solved)
        prompt_actions = [ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE]
        ladders = self.pearl.evaluate_ladders_batch(np.asarray(w_0, dtype=np.float64), prompt_actions)
        ready_prompt = [
            res for res, _ in ladders.values()
            if res.scm_ready and res.story_category != CausalCategory.SHOCK
        ]
        prompt_do_estimates = {
            ACTION_SPECS[act].name: float(res.do_expectation)
            for act, (res, _) in ladders.items()
            if res.scm_ready and res.story_category != CausalCategory.SHOCK
        }
        causal_ceiling = bool(ready_prompt) and (max(r.do_expectation for r in ready_prompt) < defect_threshold)
        verifier_blind_warning = (
            any(t.action == ActionType.INSPECT and t.post_verifier_signal >= 0.9 for t in traces)
            and (not solved)
        )
        if not (failed_or_loop and probe_flag and (causal_ceiling or max_rep >= 0.70)):
            return None
        entry = FailureDossierEntry(
            dossier_id=f"dos-{uuid.uuid4().hex[:10]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            weight_commit_id=self.weight_commit_id,
            prompt=prompt,
            modality=modality,
            step0_draft=step0_draft,
            final_draft=final_draft,
            solved=bool(solved),
            chi_0=float(chi_0),
            ent_0=float(ent_0),
            max_rep_ratio=float(max_rep),
            verifier_blind_warning=bool(verifier_blind_warning),
            prompt_do_estimates=prompt_do_estimates,
            causal_substrate_defect=True,
            h0_unit=(None if h0_unit is None else np.asarray(h0_unit, dtype=np.float64).tolist()),
            trajectory=[ACTION_SPECS[t.action].name for t in traces],
        )
        self.failure_dossiers.append(entry)
        return entry

    def on_weight_commit(
        self,
        new_commit_id: str,
        backend: Optional[Any] = None,
        flush_probe: bool = True,
        flush_causal: bool = False,
        gamma_shock: float = 0.20,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Invalidate or discount pre-edit probe, centering, and causal buffers after a weight commit."""
        self._ensure_wsp_fields()
        prev_commit = self.weight_commit_id
        self.weight_commit_id = str(new_commit_id)
        self.pending_episode = None
        self.hidden_probe.on_weight_commit(new_commit_id, flush=flush_probe, gamma_shock=gamma_shock)
        self.pearl.on_weight_commit(new_commit_id, flush=flush_causal, gamma_shock=gamma_shock)
        self.cf_estimator.on_weight_commit(flush=flush_causal, gamma_shock=gamma_shock)
        self.rls.apply_weight_shift(gamma_shock)
        self.action_rls.apply_weight_shift(gamma_shock)
        self.conflict_rls.apply_weight_shift(gamma_shock)
        if flush_probe:
            self.h_mean = None
            self.h_count = 0
            if backend is not None and hasattr(backend, "reset_hidden_centering"):
                backend.reset_hidden_centering(new_commit_id)
        elif backend is not None and hasattr(backend, "weight_commit_id"):
            backend.weight_commit_id = new_commit_id
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prev_commit_id": prev_commit,
            "new_commit_id": new_commit_id,
            "flush_probe": bool(flush_probe),
            "flush_causal": bool(flush_causal),
            "gamma_shock": float(gamma_shock),
            "metadata": dict(metadata or {}),
        }
        self.weight_commit_history.append(event)
        return event


def run_fixed_policy_episode(env, initial_outcome: StepOutcome, policy: str, max_steps: int = 5) -> Tuple[bool, int, int]:
    steps, inspects = 0, 0
    if policy == "greedy":
        return bool(env.step(ActionType.STOP).solved), 1, 0
    if policy == "fixed_temp":
        for _ in range(min(2, max_steps - 1)):
            env.step(ActionType.EXPLORE)
            steps += 1
        return bool(env.step(ActionType.STOP).solved), steps + 1, 0
    if policy == "challenge_only":
        for _ in range(min(2, max_steps - 1)):
            env.step(ActionType.CHALLENGE)
            steps += 1
        return bool(env.step(ActionType.STOP).solved), steps + 1, 0
    if policy == "critique_regen":
        env.step(ActionType.EXPLOIT)
        env.step(ActionType.CHALLENGE)
        env.step(ActionType.EXPLOIT)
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
