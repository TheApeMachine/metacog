from dataclasses import dataclass
from typing import List, Set, Optional, Tuple
import math
import numpy as np
from enum import IntEnum
from collections import deque
from action import ActionType, ALL_ACTIONS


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


def ols_fit_svd(target: np.ndarray, predictors: np.ndarray, weights: Optional[np.ndarray] = None, ridge: float = 0.0) -> Optional[np.ndarray]:
    n, p = len(target), predictors.shape[1]
    min_n = 6 if ridge > 0.0 else (p + 2)
    if n < min_n or float(np.std(target)) <= 1e-12:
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
    if ridge > 0.0:
        # Tikhonov-damped SVD so early small-sample SCMs (8 <= n < p + 2) stay well-conditioned
        inv_s = np.divide(s, s * s + ridge, out=np.zeros_like(s), where=s > tol)
    else:
        inv_s = np.divide(1.0, s, out=np.zeros_like(s), where=s > tol)
    sol = (Vt.T * inv_s) @ (U.T @ yw)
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


def fit_nonlinear_scm(data: np.ndarray, predictors: List[int], target_col: int, weights: Optional[np.ndarray] = None, max_stumps: int = 8, ridge: float = 0.0) -> Optional[NonLinearSCM]:
    X, y = data[:, predictors], data[:, target_col]
    w = np.ones(len(data), dtype=np.float64) if weights is None else np.maximum(weights, 0.0)
    coeffs = ols_fit_svd(y, X, weights=w, ridge=ridge)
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
    if not inverted and uplift > 0.0 and interv > 0.0:
        confound_ratio = max(0.0, assoc - interv) / (assoc + 1e-9) if assoc > 1e-9 else 0.0
        alpha_sc = (0.5 * (interv + uplift)) * (1.0 - 0.8 * min(1.0, confound_ratio))
    else:
        alpha_sc = 0.0
    beta_sc = _competition_margin(assoc, interv) * (assoc - interv) if (not inverted and assoc > interv) else 0.0
    shock_sc = cond / (cond + rung_total) if (inverted and cond > 0.0 and rung_total > 0.0) else 0.0
    res = rung_total - max(assoc, interv, uplift)
    noise_sc = 0.35 * _competition_margin(res, rung_total) if (rung_total > 0.0 and res > 0.0) else 0.0
    scores = [alpha_sc, beta_sc, shock_sc, noise_sc]
    best = max(scores)
    if best <= 0.0 or scores.count(best) != 1:
        return CausalCategory.UNRESOLVED, 0.0, alpha_sc, beta_sc, shock_sc, noise_sc
    return CausalCategory(scores.index(best) + 1), best, alpha_sc, beta_sc, shock_sc, noise_sc


class PearlCausalEngine:
    Z_COLS = list(range(0, 6))
    C_COLS = list(range(6, 18))
    BACKDOOR_COLS = list(range(0, 18))
    TREATMENT_COL = 18
    MEDIATOR_COL = 19
    TARGET_COL = 20
    ACTION_ONEHOT_OFFSET = 21
    TEMP_COL = ACTION_ONEHOT_OFFSET + len(ALL_ACTIONS)
    PROPENSITY_COL = TEMP_COL + 1
    ROW_DIM = PROPENSITY_COL + 1

    def __init__(self, max_rows: int = 350, condition_switch: float = 25.0) -> None:
        self.history: deque[np.ndarray] = deque(maxlen=max_rows)
        self.condition_switch = condition_switch
        parents: List[List[int]] = [[] for _ in range(self.TARGET_COL + 1)]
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
        d = int(np.sum(active))
        if d > 0:
            diffs = (W_mat[:, active] - current_w[active]) / stds[active]
            # Normalize squared distance by active dimensionality d to avoid
            # 15-D Gaussian kernel collapse (n_eff -> 1).
            mean_sq_dist = np.mean(diffs ** 2, axis=1)
            bw = max(0.75, float(n) ** (-1.0 / (d + 4.0)))
            k_w = np.exp(-mean_sq_dist / (2.0 * bw * bw))
        else:
            mean_sq_dist = None
            bw = 1.0
            k_w = np.ones(n, dtype=np.float64)

        prop = np.clip(tbl[:, self.PROPENSITY_COL], 0.015, 1.0)
        t_col = tbl[:, self.TREATMENT_COL]
        p_t1 = float(np.mean(t_col))
        # PROPENSITY_COL stores P(A_taken | W), which is exact for T == 1 rows.
        # For T == 0 rows (other actions), keep stabilized weight 1.0 rather than
        # dividing (1 - p_t1) by the unrelated action's propensity.
        ipw = np.where(t_col > 0.5, np.clip(max(0.02, p_t1) / prop, 0.25, 4.0), 1.0)

        def _normalize(k_vec: np.ndarray) -> Tuple[np.ndarray, float]:
            w = k_vec * ipw
            w_sum = float(np.sum(w))
            if w_sum <= 1e-12:
                return np.zeros(n), 0.0
            return w / w_sum, (w_sum * w_sum) / float(np.sum(w ** 2) + 1e-12)

        weights, n_eff = _normalize(k_w)
        # If query point is far out-of-distribution, smoothly widen bandwidth
        # up to a bounded cap so local estimation degrades gracefully instead of collapsing.
        if mean_sq_dist is not None and n_eff < 6.0 and n >= self.MIN_EARLY_ROWS:
            for mult in (1.5, 2.25, 3.5):
                bw_w = bw * mult
                weights, n_eff = _normalize(np.exp(-mean_sq_dist / (2.0 * bw_w * bw_w)))
                if n_eff >= 6.0:
                    break
        return weights, n_eff

    MIN_EARLY_ROWS = 8

    def evaluate_ladder(self, current_w: np.ndarray, action: ActionType) -> Tuple[PearlLadderResult, Optional[NonLinearSCM]]:
        n_rows = len(self.history)
        full_rank_rows = len(self.BACKDOOR_COLS) + 5
        if n_rows < self.MIN_EARLY_ROWS:
            return PearlLadderResult(False, f"insufficient_rows({n_rows}/{self.MIN_EARLY_ROWS})"), None
        if not self.dag.backdoor_admissible(self.TREATMENT_COL, self.TARGET_COL, self.BACKDOOR_COLS):
            return PearlLadderResult(False, "backdoor_inadmissible"), None
        early_mode = n_rows < full_rank_rows
        ridge = 0.50 if early_mode else 1e-3
        tbl = np.asarray(self.history, dtype=np.float64).copy()
        tbl[:, self.TREATMENT_COL] = tbl[:, self.ACTION_ONEHOT_OFFSET + int(action)]
        t_col, y_col = tbl[:, self.TREATMENT_COL], tbl[:, self.TARGET_COL]
        t_scale, y_scale = float(np.std(t_col)), float(np.std(y_col))
        if t_scale <= 1e-9 or y_scale <= 1e-9:
            return PearlLadderResult(False, "zero_treatment_or_target_var"), None
        W_mat = tbl[:, self.BACKDOOR_COLS]
        if not early_mode:
            var_ctrls = W_mat[:, np.std(W_mat, axis=0) > 1e-9]
            if standardized_rank(np.hstack([var_ctrls, ((t_col - float(np.mean(t_col))) / t_scale)[:, None]])) <= standardized_rank(var_ctrls):
                return PearlLadderResult(False, "collinear_with_controls"), None
        weights, n_eff = self._propensity_kernel_weights(tbl, current_w)
        min_neff = min(6.0, 0.55 * n_rows) if early_mode else 6.0
        if n_eff < min_neff:
            return PearlLadderResult(False, "low_effective_sample_size"), None
        if float(np.sum(weights * (t_col - float(np.sum(weights * t_col))) ** 2)) <= 1e-4:
            return PearlLadderResult(False, "no_local_positivity"), None

        corr = float(np.corrcoef(t_col, y_col)[0, 1])
        corr = corr if math.isfinite(corr) else 0.0
        abs_r = abs(corr)
        condition = float("inf") if abs_r >= 1.0 else (1.0 + abs_r) / (1.0 - abs_r)
        inverted = math.isinf(condition) or condition >= self.condition_switch
        y_fit = ols_fit_svd(y_col, W_mat, weights=weights, ridge=ridge)
        t_fit = ols_fit_svd(t_col, W_mat, weights=weights, ridge=ridge)
        if y_fit is None or t_fit is None:
            return PearlLadderResult(False, "residualization_failed", association=corr, condition=condition, inverted=inverted), None
        res_y, res_t = y_col - (y_fit[0] + W_mat @ y_fit[1:]), t_col - (t_fit[0] + W_mat @ t_fit[1:])
        denom = float(np.sum(weights * res_t * res_t))
        if denom <= 1e-9:
            return PearlLadderResult(False, "zero_residual_treatment_var", association=corr, condition=condition, inverted=inverted), None
        intervention = float(np.sum(weights * res_y * res_t) / denom)
        intervention_score = intervention * t_scale / y_scale
        scm = fit_nonlinear_scm(
            tbl, list(self.BACKDOOR_COLS) + [self.TREATMENT_COL], self.TARGET_COL,
            weights=weights, max_stumps=(3 if early_mode else 8), ridge=ridge,
        )
        if scm is None:
            return PearlLadderResult(False, "nonlinear_scm_failed", corr, intervention, intervention_score, condition=condition, inverted=inverted), None
        cur_row = np.zeros(self.ROW_DIM, dtype=np.float64)
        cur_row[self.BACKDOOR_COLS] = current_w
        do_exp = float(np.clip(scm.predict(cur_row, override_col=self.TREATMENT_COL, override_val=1.0), -2.0, 2.0))
        do_zero = float(np.clip(scm.predict(cur_row, override_col=self.TREATMENT_COL, override_val=0.0), -2.0, 2.0))
        uplift = do_exp - do_zero
        cat, strength, a_sc, b_sc, s_sc, n_sc = evaluate_causal_story(corr, intervention, intervention_score, uplift / y_scale, condition, inverted)
        return PearlLadderResult(True, "ok_ridge" if early_mode else "ok", corr, intervention, intervention_score, do_exp, uplift, uplift / y_scale, condition, inverted, cat, strength, a_sc, b_sc, s_sc, n_sc), scm

    def abductive_counterfactual_with_scm(self, observed_row: np.ndarray, alt_action: ActionType, scm: NonLinearSCM) -> Tuple[float, float, bool]:
        obs_t = float(observed_row[self.ACTION_ONEHOT_OFFSET + int(alt_action)])
        noise_u = float(observed_row[self.TARGET_COL] - scm.predict(observed_row, override_col=self.TREATMENT_COL, override_val=obs_t))
        cf_reward = float(np.clip(scm.predict(observed_row, override_col=self.TREATMENT_COL, override_val=1.0) + noise_u, -2.0, 2.0))
        return cf_reward, 1.0 / (1.0 + abs(noise_u)), True

    def abductive_counterfactual(self, observed_row: np.ndarray, alt_action: ActionType) -> Tuple[float, float, bool]:
        ladder, scm = self.evaluate_ladder(observed_row[self.BACKDOOR_COLS], alt_action)
        if not ladder.scm_ready or scm is None:
            return 0.0, 0.0, False
        return self.abductive_counterfactual_with_scm(observed_row, alt_action, scm)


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
