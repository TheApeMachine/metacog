from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from action import ActionType, ACTION_SPECS, ALL_ACTIONS, encode_action_vec
from causal import CausalCategory, CounterfactualEstimator, PearlCausalEngine, PearlLadderResult
from resonance import ResonanceManifold
from rls import ActionRLS, RLS


def _legal_from_symbolic(
    full_avail: List[ActionType], has_cand: bool, inspected: bool, step: int, max_steps: int,
    last_action: Optional[ActionType] = None,
) -> List[ActionType]:
    legal: List[ActionType] = []
    for a in full_avail:
        if not has_cand and a in (ActionType.STOP, ActionType.INSPECT, ActionType.CHALLENGE):
            continue
        if a == ActionType.INSPECT and (inspected or step >= max_steps - 1):
            continue
        if a == ActionType.EXPLOIT and has_cand and last_action == ActionType.EXPLOIT:
            continue
        legal.append(a)
    return legal or list(full_avail)


def build_v_features(z_top: np.ndarray, conflict_sig: float, draft_status: float) -> np.ndarray:
    """Conflict-aware state critic features: top latent + standardized surprise + draft status."""
    return np.concatenate([z_top, np.array([float(conflict_sig), float(draft_status)], dtype=np.float64)])


def build_q_features(z_top: np.ndarray, controls_c: np.ndarray, conflict_sig: Optional[float] = None) -> np.ndarray:
    """12-D joint state+control feature vector for per-action Q-value RLS heads."""
    recon_feat = float(conflict_sig) if conflict_sig is not None else math.tanh(float(controls_c[3]))
    draft_status = float(controls_c[5])
    rep_ratio = float(controls_c[6])
    has_cand = float(controls_c[10]) if len(controls_c) > 10 else 1.0
    jev_comp = float(controls_c[11]) if len(controls_c) > 11 else 0.0
    has_any_tool = 1.0 if (
        float(controls_c[7]) > 0.5
        or float(controls_c[8]) > 0.5
        or (len(controls_c) > 9 and float(controls_c[9]) > 0.5)
    ) else 0.0
    return np.concatenate([
        z_top,
        np.array([recon_feat, draft_status, rep_ratio, has_cand, jev_comp, has_any_tool], dtype=np.float64),
    ])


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
    prior_prob: float = 1.0
    root_q_val: Optional[float] = None
    has_candidate: bool = True
    inspected: bool = False
    depth_from_root: int = 0
    conflict_sig: float = 0.0
    draft_status: float = 0.0
    step_cost_paid: float = 0.0

    def effective_visits(self) -> float:
        return float(self.visits) + self.counterfactual_mass

    def mean_reward(self) -> float:
        eff = self.effective_visits()
        return self.total_reward / eff if eff > 0.0 else 0.0


class CausalMCTS:
    def __init__(
        self, manifold: ResonanceManifold, rls: RLS, pearl: PearlCausalEngine, cf_estimator: CounterfactualEstimator,
        epistemic_mode: str = "ig", c_uct: float = 1.25, causal_alpha: float = 0.45,
        epistemic_weight: float = 0.35, step_cost: float = 0.05, max_steps: int = 6, seed: int = 42,
        action_rls: Optional[ActionRLS] = None,
        conflict_rls: Optional[ActionRLS] = None,
    ) -> None:
        self.manifold, self.rls, self.pearl, self.cf_estimator = manifold, rls, pearl, cf_estimator
        self.action_rls = action_rls if action_rls is not None else ActionRLS(len(ALL_ACTIONS), 12)
        self.conflict_rls = conflict_rls if conflict_rls is not None else ActionRLS(
            len(ALL_ACTIONS), self.manifold.arch[-1] + 2, initial_variance=1.0, forgetting_factor=0.99,
        )
        self.epistemic_mode, self.c_uct, self.causal_alpha = epistemic_mode, c_uct, causal_alpha
        self.epistemic_weight, self.step_cost, self.max_steps = epistemic_weight, step_cost, max_steps
        self._has_neural_prior = False
        self.rng = random.Random(seed)

    def search(
        self, root_z: np.ndarray, controls_c: np.ndarray, cur_step: int, cur_pred_energy: float,
        has_candidate: bool, available_actions: Optional[List[ActionType]] = None,
        iterations: int = 45, explore_eps: float = 0.08, boltzmann_temp: float = 0.25,
        action_priors: Optional[Dict[ActionType, float]] = None,
        eval_mode: bool = False, inspect_cost: Optional[float] = None,
        episodes_seen: int = 0,
        all_available_actions: Optional[List[ActionType]] = None,
        root_inspected: bool = False,
        conflict_sig: float = 0.0,
        root_draft_status: float = 0.0,
    ) -> Tuple[ActionType, float, Dict[ActionType, Dict[str, Any]]]:
        act_list = list(available_actions) if available_actions else list(ALL_ACTIONS)
        full_avail = list(all_available_actions) if all_available_actions else list(act_list)
        root_w = np.concatenate([root_z, controls_c])
        q_feat = build_q_features(root_z, controls_c, conflict_sig=conflict_sig)
        eff_inspect_cost = self.step_cost if inspect_cost is None else inspect_cost

        has_neural_prior = False
        if action_priors:
            raw_p = {a: max(0.0, float(action_priors.get(a, 0.0))) for a in act_list}
            tot_p = sum(raw_p.values())
            if tot_p > 1e-9:
                priors = {a: raw_p[a] / tot_p for a in act_list}
                has_neural_prior = True
            else:
                priors = {a: 1.0 / len(act_list) for a in act_list}
        else:
            priors = {a: 1.0 / len(act_list) for a in act_list}
        self._has_neural_prior = has_neural_prior

        ladder_evals = self.pearl.evaluate_ladders_batch(root_w, act_list)
        ladder_cache: Dict[ActionType, PearlLadderResult] = {a: res[0] for a, res in ladder_evals.items()}

        shuffled = list(act_list)
        self.rng.shuffle(shuffled)
        root = MCTSNode(
            z_top=root_z.copy(), step=cur_step, untaken_actions=shuffled,
            has_candidate=has_candidate, inspected=root_inspected, depth_from_root=0,
            conflict_sig=float(conflict_sig), draft_status=float(root_draft_status), step_cost_paid=0.0,
        )

        for _ in range(iterations):
            node = self._select(root)
            if not node.is_terminal and node.untaken_actions:
                node = self._expand(
                    node,
                    root_w if node is root else None,
                    ladder_cache if node is root else None,
                    act_list,
                    full_avail,
                    eff_inspect_cost,
                    priors if node is root else None,
                )
            leaf_ret = self._simulate(
                node, controls_c, q_feat, cur_pred_energy, len(act_list),
                has_neural_prior, eval_mode, eff_inspect_cost, episodes_seen, full_avail,
            )
            self._backpropagate(node, leaf_ret)

        children_by_act = {ch.action: ch for ch in root.children if ch.action is not None}
        n_act = len(act_list)
        if explore_eps > 0.0:
            scores = np.array([children_by_act[a].visits if a in children_by_act else 1.0 for a in act_list], dtype=np.float64)
            q_vals = np.array([children_by_act[a].mean_reward() + self._causal_bonus(children_by_act[a]) if a in children_by_act else -1.0 for a in act_list], dtype=np.float64)
            logits = np.log(np.maximum(1.0, scores)) / max(0.05, boltzmann_temp)
            soft = np.exp(logits - np.max(logits))
            soft /= np.sum(soft)
            plausible = q_vals >= (float(np.max(q_vals)) - 0.35)
            unif = plausible.astype(np.float64)
            unif_sum = float(np.sum(unif))
            unif = (unif / unif_sum) if unif_sum > 0.0 else (np.ones(n_act, dtype=np.float64) / n_act)
            probs = (1.0 - explore_eps) * soft + explore_eps * unif
            probs /= np.sum(probs)
            chosen_idx = self.rng.choices(range(n_act), weights=probs.tolist(), k=1)[0]
            chosen, propensity = act_list[chosen_idx], float(probs[chosen_idx])
        else:
            best_ch = max(root.children, key=lambda c: (c.visits, c.mean_reward() + self._causal_bonus(c)))
            chosen, propensity = best_ch.action, 1.0  # type: ignore[assignment]

        stats: Dict[ActionType, Dict[str, Any]] = {}
        for a in act_list:
            ch, lad = children_by_act.get(a), ladder_cache[a]
            z_a = root_z if a == ActionType.STOP else self.manifold.predict_next_top(root_z, int(a), encode_action_vec(a))
            q_a = self.action_rls.predict(int(a), q_feat)
            stats[a] = {
                "visits": ch.visits if ch else 0, "cf_mass": ch.counterfactual_mass if ch else 0.0,
                "mean": ch.mean_reward() if ch else 0.0, "do_exp": lad.do_expectation,
                "causal_bonus": self._causal_bonus_from_ladder(lad), "scm_ready": lad.scm_ready,
                "scm_reason": lad.scm_reason, "story": lad.story_category.name,
                "ig_theta": q_a.ig_theta if ACTION_SPECS[a].epistemic else 0.0,
                "ig_state": self.manifold.laplace_state_ig(z_a) if ACTION_SPECS[a].epistemic else 0.0,
                "q_val": q_a.value if q_a.ready else 0.0,
                "prior": priors[a],
            }
        return chosen, propensity, stats

    def _causal_bonus_from_ladder(self, lad: PearlLadderResult) -> float:
        if not lad.scm_ready:
            return 0.0
        gate = 0.25 if lad.story_category == CausalCategory.BETA else (0.35 if lad.story_category == CausalCategory.SHOCK else 1.0)
        warmup = 0.50 if lad.scm_reason == "ok_ridge" else 1.0
        return self.causal_alpha * gate * warmup * lad.do_expectation

    def _causal_bonus(self, node: MCTSNode) -> float:
        if not node.scm_ready:
            return 0.0
        gate = 0.25 if node.causal_story == CausalCategory.BETA else (0.35 if node.causal_story == CausalCategory.SHOCK else 1.0)
        warmup = 0.50 if node.scm_reason == "ok_ridge" else 1.0
        return self.causal_alpha * gate * warmup * node.causal_expectation

    def _select(self, node: MCTSNode) -> MCTSNode:
        curr = node
        while not curr.is_terminal and not curr.untaken_actions and curr.children:
            curr = self._best_child(curr)
        return curr

    def _best_child(self, node: MCTSNode) -> MCTSNode:
        best_child, best_score, pv = node.children[0], -1e18, max(1, node.visits)
        is_root = node.parent is None
        c_eff = self.c_uct * (
            math.sqrt(max(1, len(node.children))) if (is_root and not self._has_neural_prior) else (1.5 if is_root else 1.0)
        )
        for ch in node.children:
            if ch.visits == 0:
                return ch
            if is_root:
                score = (
                    ch.mean_reward()
                    + c_eff * ch.prior_prob * (math.sqrt(pv) / (1.0 + ch.visits))
                    + self._causal_bonus(ch)
                )
            else:
                score = ch.mean_reward() + 0.75 * math.sqrt(math.log(pv) / ch.visits)
            if score > best_score:
                best_score, best_child = score, ch
        return best_child

    def _predict_transition_conflict(self, z_top: np.ndarray, conflict_sig: float, draft_status: float, action: ActionType) -> Tuple[float, float]:
        if action == ActionType.STOP:
            return conflict_sig, draft_status
        v_cur = build_v_features(z_top, conflict_sig, draft_status)
        if self.conflict_rls.count(int(action)) >= 2:
            next_conf = float(np.clip(self.conflict_rls.predict(int(action), v_cur).value, -1.5, 1.5))
        else:
            next_conf = conflict_sig
        if action in (ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE):
            next_ds = 0.0
        elif action == ActionType.INSPECT and abs(draft_status) <= 0.1:
            next_ds = float(-np.clip(conflict_sig, -1.0, 1.0))
        else:
            next_ds = draft_status
        return next_conf, next_ds

    def _expand(
        self, node: MCTSNode, root_w: Optional[np.ndarray],
        ladder_cache: Optional[Dict[ActionType, PearlLadderResult]], act_list: List[ActionType],
        full_avail: List[ActionType], inspect_cost: float,
        priors: Optional[Dict[ActionType, float]] = None,
    ) -> MCTSNode:
        action = node.untaken_actions.pop()
        cf_val, cf_mass = self.cf_estimator.predict(root_w, action) if root_w is not None else (0.0, 0.0)
        lad = ladder_cache[action] if ladder_cache is not None else None
        scm_ready, scm_reason = (lad.scm_ready, lad.scm_reason) if lad is not None else (False, "non_root")
        do_exp, story = (lad.do_expectation, lad.story_category) if lad is not None else (0.0, CausalCategory.UNRESOLVED)
        prior_p = priors.get(action, 1.0 / len(act_list)) if priors is not None else 1.0
        act_cost = inspect_cost if action == ActionType.INSPECT else self.step_cost
        child_depth = node.depth_from_root + 1
        child_conflict, child_draft = self._predict_transition_conflict(node.z_top, node.conflict_sig, node.draft_status, action)

        if action == ActionType.STOP:
            child = MCTSNode(
                node.z_top.copy(), node.step + 1, action, node, True,
                total_reward=cf_val * cf_mass, counterfactual_mass=cf_mass,
                causal_expectation=do_exp, causal_story=story, scm_ready=scm_ready,
                scm_reason=scm_reason, prior_prob=prior_p,
                has_candidate=node.has_candidate, inspected=node.inspected,
                depth_from_root=child_depth, conflict_sig=child_conflict,
                draft_status=child_draft, step_cost_paid=act_cost,
            )
            node.children.append(child)
            return child

        if action in (ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE):
            child_has_cand, child_inspected = True, False
        elif action == ActionType.INSPECT:
            child_has_cand, child_inspected = node.has_candidate, True
        else:
            child_has_cand, child_inspected = node.has_candidate, False

        next_z = self.manifold.predict_next_top(node.z_top, int(action), encode_action_vec(action))
        next_step = node.step + 1
        terminal = next_step >= self.max_steps
        next_acts = [] if terminal else _legal_from_symbolic(
            full_avail, child_has_cand, child_inspected, next_step, self.max_steps, last_action=action,
        )
        if next_acts:
            self.rng.shuffle(next_acts)
        child = MCTSNode(
            next_z, next_step, action, node, terminal, untaken_actions=next_acts,
            total_reward=cf_val * cf_mass, counterfactual_mass=cf_mass,
            causal_expectation=do_exp, causal_story=story, scm_ready=scm_ready,
            scm_reason=scm_reason, prior_prob=prior_p,
            has_candidate=child_has_cand, inspected=child_inspected,
            depth_from_root=child_depth, conflict_sig=child_conflict,
            draft_status=child_draft, step_cost_paid=act_cost,
        )
        node.children.append(child)
        return child

    def _simulate(
        self, node: MCTSNode, controls_c: np.ndarray, q_feat: np.ndarray,
        cur_pred_energy: float, num_legal_acts: int,
        has_neural_prior: bool, eval_mode: bool, inspect_cost: float, episodes_seen: int,
        full_avail: Optional[List[ActionType]] = None,
    ) -> float:
        s_pred = self.rls.predict(build_v_features(node.z_top, node.conflict_sig, node.draft_status))
        s_val = s_pred.value if s_pred.ready else 0.0
        at_root = (node.parent is not None and node.parent.parent is None)
        gamma = 0.90

        if at_root and node.action is not None:
            q_pred = self.action_rls.predict(int(node.action), q_feat)
            q_cnt = self.action_rls.count(int(node.action))
            q_ready_eff = q_pred.ready and q_cnt >= 2
            q_clamped = float(np.clip(q_pred.value, -1.5, 1.5)) if q_ready_eff else 0.0
            if q_ready_eff:
                node.root_q_val = q_clamped
            w_q = min(0.85, 0.45 + 0.05 * q_cnt) if q_ready_eff else 0.0
        else:
            q_pred = s_pred
            q_ready_eff = False
            q_clamped = 0.0
            w_q = 0.0

        act_cost = inspect_cost if node.action == ActionType.INSPECT else self.step_cost

        if node.action == ActionType.STOP:
            is_last_step = node.step >= self.max_steps
            if at_root:
                pred_e_pen = 0.0 if is_last_step else (0.10 * min(cur_pred_energy, 3.0))
                stop_cost = 0.0 if (q_ready_eff or is_last_step) else self.step_cost
                return (w_q * q_clamped + (1.0 - w_q) * (s_val - stop_cost)) if q_ready_eff else (s_val - stop_cost - pred_e_pen)
            return s_val - (0.0 if is_last_step else self.step_cost)

        epistemic_bonus = 0.0
        if not eval_mode and node.action is not None and ACTION_SPECS[node.action].epistemic:
            if self.epistemic_mode == "rls_scale":
                epistemic_bonus = self.epistemic_weight * (q_pred.scale if q_pred.ready else 0.15)
            elif self.epistemic_mode == "ig":
                ig_th = 0.45 * math.tanh((q_pred.ig_theta if at_root else s_pred.ig_theta) / 2.0)
                state_ig_decay = 1.0 / (1.0 + 0.10 * max(0, episodes_seen))
                ig_s_scale = max(6.0, 0.35 * float(self.manifold.arch[0]))
                epistemic_bonus = self.epistemic_weight * (
                    ig_th + state_ig_decay * 0.25 * math.tanh(self.manifold.laplace_state_ig(node.z_top) / ig_s_scale)
                )

        s_cur = s_val
        if not node.is_terminal:
            lookahead_acts = _legal_from_symbolic(
                full_avail if full_avail is not None else list(ALL_ACTIONS),
                node.has_candidate, node.inspected, node.step, self.max_steps, last_action=node.action,
            )
            best_future = s_cur
            for a in lookahead_acts:
                if a == ActionType.STOP:
                    cand = s_cur - (0.0 if node.step >= self.max_steps - 1 else self.step_cost)
                else:
                    c_cost = inspect_cost if a == ActionType.INSPECT else self.step_cost
                    if s_pred.ready:
                        next_z = self.manifold.predict_next_top(node.z_top, int(a), encode_action_vec(a))
                        next_conf, next_ds = self._predict_transition_conflict(node.z_top, node.conflict_sig, node.draft_status, a)
                        next_v = self.rls.predict(build_v_features(next_z, next_conf, next_ds)).value
                    else:
                        next_v = 0.0
                    cand = gamma * next_v - c_cost
                if cand > best_future:
                    best_future = cand
            s_cur = 0.5 * s_cur + 0.5 * best_future
        s_leaf = gamma * s_cur - act_cost

        if at_root:
            base_ret = (w_q * q_clamped + (1.0 - w_q) * s_leaf) if q_ready_eff else s_leaf
            return base_ret + epistemic_bonus
        return s_leaf + epistemic_bonus

    def _backpropagate(self, leaf: MCTSNode, leaf_ret: float) -> None:
        gamma = 0.90
        from_deeper = leaf.depth_from_root >= 2
        curr: Optional[MCTSNode] = leaf
        ret = leaf_ret
        while curr is not None:
            curr.visits += 1
            if curr is leaf:
                curr.total_reward += ret
            elif curr.depth_from_root >= 2:
                ret = -curr.step_cost_paid + gamma * ret
                curr.total_reward += ret
            elif curr.depth_from_root == 1:
                ret = -curr.step_cost_paid + gamma * ret
                if from_deeper and curr.root_q_val is not None:
                    curr.total_reward += 0.60 * curr.root_q_val + 0.40 * ret
                else:
                    curr.total_reward += ret
            else:
                curr.total_reward += ret
            curr = curr.parent
