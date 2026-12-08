from dataclasses import dataclass
from typing import Dict, List, Set, Optional, Tuple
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


def fit_nonlinear_scm(
    data: np.ndarray, predictors: List[int], target_col: int,
    weights: Optional[np.ndarray] = None, max_stumps: int = 8, ridge: float = 0.0,
    lr: float = 0.65, min_leaf_count: int = 3, min_leaf_frac: float = 0.12,
) -> Optional[NonLinearSCM]:
    X, y = data[:, predictors], data[:, target_col]
    n = len(data)
    w = np.ones(n, dtype=np.float64) if weights is None else np.maximum(weights, 0.0)
    coeffs = ols_fit_svd(y, X, weights=w, ridge=ridge)
    if coeffs is None:
        return None
    residuals, stumps = y - (coeffs[0] + X @ coeffs[1:]), []
    w_tot = float(np.sum(w))
    if w_tot <= 1e-12 or n < 2 * min_leaf_count:
        return NonLinearSCM(predictors, coeffs, stumps)
    min_leaf_w = max(1e-9, min_leaf_frac * w_tot)
    count_idx = np.arange(n - 1)
    cnt_ok = (count_idx >= (min_leaf_count - 1)) & ((n - 1 - count_idx) >= min_leaf_count)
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
            ok = valid & cnt_ok & (wl >= min_leaf_w) & (wr >= min_leaf_w)
            if not np.any(ok):
                continue
            scores = np.zeros_like(wl)
            scores[ok] = (sl[ok] ** 2) / wl[ok] + (sr_sum[ok] ** 2) / wr[ok] - base
            idx = int(np.argmax(scores))
            if float(scores[idx]) > best_gain:
                best_gain = float(scores[idx])
                best_split = StumpSplit(
                    col, 0.5 * float(sv[idx] + sv[idx + 1]),
                    lr * float(sl[idx] / wl[idx]), lr * float(sr_sum[idx] / wr[idx]),
                )
        if best_split is None or best_gain <= 0.01 * w_var:
            break
        stumps.append(best_split)
        mask_l = X[:, predictors.index(best_split.feature_idx)] <= best_split.threshold
        residuals = residuals - np.where(mask_l, best_split.left_mean, best_split.right_mean)
    return NonLinearSCM(predictors, coeffs, stumps)


def _propensity_overlap_condition(
    W_mat: np.ndarray, t_col: np.ndarray, weights: np.ndarray,
    l2: float = 0.01, n_folds: int = 3,
) -> float:
    """Out-of-fold L2 logistic overlap diagnostic (linear + quadratic) catching nonlinear positivity violations."""
    n = len(t_col)
    if n < 12:
        return 1.0
    stds = np.std(W_mat, axis=0)
    active = stds > 1e-9
    if not np.any(active):
        return 1.0
    W_std = (W_mat[:, active] - np.mean(W_mat[:, active], axis=0)) / stds[active]
    W_sq = W_std * W_std
    sq_stds = np.std(W_sq, axis=0)
    W_sq_std = np.where(sq_stds > 1e-9, (W_sq - np.mean(W_sq, axis=0)) / np.where(sq_stds > 1e-9, sq_stds, 1.0), 0.0)
    Z_all = np.hstack([W_std, W_sq_std])

    folds = np.arange(n) % n_folds
    e_oof = np.full(n, float(np.clip(np.mean(t_col), 0.05, 0.95)), dtype=np.float64)

    for k in range(n_folds):
        val_m = folds == k
        tr_m = ~val_m
        n_tr = int(np.sum(tr_m))
        if not np.any(val_m) or n_tr < 8:
            continue
        y_tr = t_col[tr_m]
        if float(np.std(y_tr)) <= 1e-9:
            continue
        w_raw = np.maximum(weights[tr_m], 0.0)
        w_mean = float(np.mean(w_raw))
        w_tr = (w_raw / w_mean) if w_mean > 1e-12 else np.ones(n_tr, dtype=np.float64)

        # Fold-local correlation screening (prevents 18-D noise dilution at small n)
        max_k = max(1, min(2, n_tr // 12, Z_all.shape[1]))
        corrs = np.array([abs(_weighted_corr(Z_all[tr_m, j], y_tr, w_tr)) for j in range(Z_all.shape[1])])
        top_idx = np.argsort(-corrs)[:max_k]

        X_tr = np.hstack([np.ones((n_tr, 1), dtype=np.float64), Z_all[tr_m][:, top_idx]])
        X_val = np.hstack([np.ones((int(np.sum(val_m)), 1), dtype=np.float64), Z_all[val_m][:, top_idx]])
        p = X_tr.shape[1]
        reg_mat = np.diag([0.0] + [l2] * (p - 1))
        theta = np.zeros(p, dtype=np.float64)
        for _ in range(12):
            eta = np.clip(X_tr @ theta, -12.0, 12.0)
            prob = 1.0 / (1.0 + np.exp(-eta))
            sw = w_tr * np.maximum(prob * (1.0 - prob), 1e-4)
            H = X_tr.T @ (X_tr * sw[:, None]) + reg_mat
            g = X_tr.T @ (w_tr * (prob - y_tr)) + reg_mat @ theta
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            theta -= step
            if float(np.max(np.abs(step))) < 1e-4:
                break
        e_oof[val_m] = 1.0 / (1.0 + np.exp(-np.clip(X_val @ theta, -12.0, 12.0)))

    w_norm = np.maximum(weights, 0.0)
    w_sum = float(np.sum(w_norm))
    if w_sum > 1e-12:
        w_prob = w_norm / w_sum
        p_bar = float(np.clip(np.sum(w_prob * t_col), 1e-4, 1.0 - 1e-4))
        cond_var = float(np.sum(w_prob * (e_oof * (1.0 - e_oof))))
    else:
        p_bar = float(np.clip(np.mean(t_col), 1e-4, 1.0 - 1e-4))
        cond_var = float(np.mean(e_oof * (1.0 - e_oof)))
    marginal_var = p_bar * (1.0 - p_bar)
    return marginal_var / max(1e-6, cond_var)


def _weighted_corr(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        return 0.0
    w = weights / w_sum
    mx = float(np.sum(w * x))
    my = float(np.sum(w * y))
    dx = x - mx
    dy = y - my
    vx = float(np.sum(w * dx * dx))
    vy = float(np.sum(w * dy * dy))
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    c = float(np.sum(w * dx * dy)) / math.sqrt(vx * vy)
    return float(np.clip(c, -1.0, 1.0)) if math.isfinite(c) else 0.0


def _weighted_std(x: np.ndarray, weights: np.ndarray) -> float:
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        return 0.0
    w = weights / w_sum
    m = float(np.sum(w * x))
    return math.sqrt(max(0.0, float(np.sum(w * ((x - m) ** 2)))))


class MultiActionSCM:
    """Multi-action structural outcome model supporting per-action T-learner + joint fallback."""

    def __init__(
        self,
        action_models: Dict[int, NonLinearSCM],
        joint_model: Optional[NonLinearSCM],
        action_offset: int,
        num_actions: int,
    ) -> None:
        self.action_models = action_models
        self.joint_model = joint_model
        self.action_offset = action_offset
        self.num_actions = num_actions

    def predict_action(self, row: np.ndarray, action_idx: int) -> float:
        mod = self.action_models.get(action_idx)
        if mod is not None:
            return mod.predict(row)
        if self.joint_model is not None:
            r = row.copy()
            r[self.action_offset : self.action_offset + self.num_actions] = 0.0
            r[self.action_offset + action_idx] = 1.0
            return self.joint_model.predict(r)
        return 0.0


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

    def __init__(self, max_rows: int = 350, condition_switch: float = 6.0) -> None:
        self.history: deque[np.ndarray] = deque(maxlen=max_rows)
        self.active_commit_id: str = "base"
        self.row_commits: deque[str] = deque(maxlen=max_rows)
        self.row_base_weights: deque[float] = deque(maxlen=max_rows)
        self.condition_switch = condition_switch
        parents: List[List[int]] = [[] for _ in range(self.TARGET_COL + 1)]
        for c in self.C_COLS:
            parents[c] = list(self.Z_COLS)
        parents[self.TREATMENT_COL] = list(self.BACKDOOR_COLS)
        parents[self.MEDIATOR_COL] = list(self.BACKDOOR_COLS) + [self.TREATMENT_COL]
        parents[self.TARGET_COL] = list(self.BACKDOOR_COLS) + [self.TREATMENT_COL, self.MEDIATOR_COL]
        self.dag = CausalDAG(parents)
        self._backdoor_ok = self.dag.backdoor_admissible(self.TREATMENT_COL, self.TARGET_COL, self.BACKDOOR_COLS)

    def _ensure_commit_tracking(self) -> None:
        maxlen = self.history.maxlen
        if not hasattr(self, "active_commit_id"):
            self.active_commit_id = "base"
        if not hasattr(self, "row_commits") or len(self.row_commits) != len(self.history):
            self.row_commits = deque([self.active_commit_id] * len(self.history), maxlen=maxlen)
        if not hasattr(self, "row_base_weights") or len(self.row_base_weights) != len(self.history):
            self.row_base_weights = deque([1.0] * len(self.history), maxlen=maxlen)

    def append_row(self, row: np.ndarray, commit_id: Optional[str] = None) -> None:
        self._ensure_commit_tracking()
        if row.shape == (self.ROW_DIM,) and np.all(np.isfinite(row)):
            self.history.append(row.copy())
            self.row_commits.append(commit_id or self.active_commit_id)
            self.row_base_weights.append(1.0)

    def on_weight_commit(self, new_commit_id: str, flush: bool = False, gamma_shock: float = 0.20) -> None:
        """Isolate pre-commit causal transition rows upon a substrate weight commit."""
        self._ensure_commit_tracking()
        self.active_commit_id = new_commit_id
        if flush:
            self.history.clear()
            self.row_commits.clear()
            self.row_base_weights.clear()
            return
        g = float(np.clip(gamma_shock, 1e-4, 1.0))
        maxlen = self.history.maxlen
        kept_rows: List[np.ndarray] = []
        kept_commits: List[str] = []
        kept_weights: List[float] = []
        for r, c, w in zip(self.history, self.row_commits, self.row_base_weights):
            nw = float(w) * g
            if nw >= 1e-4:
                kept_rows.append(r)
                kept_commits.append(c)
                kept_weights.append(nw)
        self.history = deque(kept_rows, maxlen=maxlen)
        self.row_commits = deque(kept_commits, maxlen=maxlen)
        self.row_base_weights = deque(kept_weights, maxlen=maxlen)

    def _local_kernel_weights(self, tbl: np.ndarray, current_w: np.ndarray) -> Tuple[np.ndarray, float]:
        n = len(tbl)
        W_mat = tbl[:, self.BACKDOOR_COLS]
        stds = np.std(W_mat, axis=0)
        active = stds > 1e-9
        d = int(np.sum(active))
        if d > 0:
            diffs = (W_mat[:, active] - current_w[active]) / stds[active]
            mean_sq_dist = np.mean(diffs ** 2, axis=1)
            bw = max(0.75, float(n) ** (-1.0 / (d + 4.0)))
            k_w = np.exp(-mean_sq_dist / (2.0 * bw * bw))
        else:
            mean_sq_dist = None
            bw = 1.0
            k_w = np.ones(n, dtype=np.float64)

        raw_base = getattr(self, "row_base_weights", None)
        base_w = np.asarray(raw_base, dtype=np.float64) if (raw_base is not None and len(raw_base) == n) else None
        if base_w is not None:
            k_w = k_w * base_w

        def _normalize(k_vec: np.ndarray) -> Tuple[np.ndarray, float]:
            w_sum = float(np.sum(k_vec))
            if w_sum <= 1e-12:
                return np.zeros(n), 0.0
            return k_vec / w_sum, (w_sum * w_sum) / float(np.sum(k_vec ** 2) + 1e-12)

        weights, n_eff = _normalize(k_w)
        if mean_sq_dist is not None and n_eff < 6.0 and n >= self.MIN_EARLY_ROWS:
            for mult in (1.5, 2.25, 3.5):
                bw_w = bw * mult
                k_try = np.exp(-mean_sq_dist / (2.0 * bw_w * bw_w))
                if base_w is not None:
                    k_try = k_try * base_w
                weights, n_eff = _normalize(k_try)
                if n_eff >= 6.0:
                    break
        return weights, n_eff

    def _fit_multi_action_scm(self, tbl: np.ndarray, weights: np.ndarray, early_mode: bool) -> Optional[MultiActionSCM]:
        num_acts = len(ALL_ACTIONS)
        action_models: Dict[int, NonLinearSCM] = {}
        act_cols = list(range(self.ACTION_ONEHOT_OFFSET, self.ACTION_ONEHOT_OFFSET + num_acts))
        ridge_a = 0.50 if early_mode else 1e-2
        max_stumps_a = 2 if early_mode else 4

        for a_idx in range(num_acts):
            mask = tbl[:, self.ACTION_ONEHOT_OFFSET + a_idx] > 0.5
            n_a = int(np.sum(mask))
            if n_a >= 6 and float(np.std(tbl[mask, self.TARGET_COL])) > 1e-9:
                w_a = weights[mask]
                w_a_sum = float(np.sum(w_a))
                n_eff_a = (w_a_sum * w_a_sum) / float(np.sum(w_a ** 2) + 1e-12) if w_a_sum > 1e-12 else 0.0
                if n_eff_a >= 3.0:
                    mod = fit_nonlinear_scm(
                        tbl[mask], list(self.BACKDOOR_COLS), self.TARGET_COL,
                        weights=w_a, max_stumps=max_stumps_a, ridge=ridge_a,
                    )
                    if mod is not None:
                        action_models[a_idx] = mod

        joint_model = fit_nonlinear_scm(
            tbl, list(self.BACKDOOR_COLS) + act_cols, self.TARGET_COL,
            weights=weights, max_stumps=(3 if early_mode else 6), ridge=(0.50 if early_mode else 1e-2),
        )
        if not action_models and joint_model is None:
            return None
        return MultiActionSCM(action_models, joint_model, self.ACTION_ONEHOT_OFFSET, num_acts)

    MIN_EARLY_ROWS = 8

    def evaluate_ladders_batch(
        self, current_w: np.ndarray, actions: List[ActionType],
    ) -> Dict[ActionType, Tuple[PearlLadderResult, Optional[MultiActionSCM]]]:
        n_rows = len(self.history)
        full_rank_rows = len(self.BACKDOOR_COLS) + 5
        if n_rows < self.MIN_EARLY_ROWS:
            msg = f"insufficient_rows({n_rows}/{self.MIN_EARLY_ROWS})"
            return {a: (PearlLadderResult(False, msg), None) for a in actions}
        if not self._backdoor_ok:
            return {a: (PearlLadderResult(False, "backdoor_inadmissible"), None) for a in actions}

        early_mode = n_rows < full_rank_rows
        ridge = 0.50 if early_mode else 1e-3
        tbl = np.asarray(self.history, dtype=np.float64)
        y_col = tbl[:, self.TARGET_COL]
        y_scale = float(np.std(y_col))
        if y_scale <= 1e-9:
            return {a: (PearlLadderResult(False, "zero_treatment_or_target_var"), None) for a in actions}

        W_mat = tbl[:, self.BACKDOOR_COLS]
        var_ctrls = W_mat[:, np.std(W_mat, axis=0) > 1e-9] if not early_mode else None
        base_rank = standardized_rank(var_ctrls) if var_ctrls is not None else 0

        weights, n_eff = self._local_kernel_weights(tbl, current_w)
        min_neff = min(6.0, 0.55 * n_rows) if early_mode else 6.0
        if n_eff < min_neff:
            return {a: (PearlLadderResult(False, "low_effective_sample_size"), None) for a in actions}
        y_w_scale = _weighted_std(y_col, weights)
        if y_w_scale <= 1e-9:
            return {a: (PearlLadderResult(False, "no_local_positivity"), None) for a in actions}

        y_fit = ols_fit_svd(y_col, W_mat, weights=weights, ridge=ridge)
        res_y = (y_col - (y_fit[0] + W_mat @ y_fit[1:])) if y_fit is not None else None
        scm = self._fit_multi_action_scm(tbl, weights, early_mode)

        taken_actions = np.argmax(tbl[:, self.ACTION_ONEHOT_OFFSET : self.ACTION_ONEHOT_OFFSET + len(ALL_ACTIONS)], axis=1)
        cur_row = np.zeros(self.ROW_DIM, dtype=np.float64)
        cur_row[self.BACKDOOR_COLS] = current_w
        cur_preds = {a_i: scm.predict_action(cur_row, a_i) for a_i in range(len(ALL_ACTIONS))} if scm is not None else {}

        out: Dict[ActionType, Tuple[PearlLadderResult, Optional[MultiActionSCM]]] = {}
        for action in actions:
            a_idx = int(action)
            t_col = tbl[:, self.ACTION_ONEHOT_OFFSET + a_idx]
            t_scale = float(np.std(t_col))
            if t_scale <= 1e-9:
                out[action] = (PearlLadderResult(False, "zero_treatment_or_target_var"), None)
                continue
            if var_ctrls is not None:
                if standardized_rank(np.hstack([var_ctrls, ((t_col - float(np.mean(t_col))) / t_scale)[:, None]])) <= base_rank:
                    out[action] = (PearlLadderResult(False, "collinear_with_controls"), None)
                    continue
            t_w_scale = _weighted_std(t_col, weights)
            if t_w_scale <= 1e-2:
                out[action] = (PearlLadderResult(False, "no_local_positivity"), None)
                continue

            corr = _weighted_corr(t_col, y_col, weights)
            t_fit = ols_fit_svd(t_col, W_mat, weights=weights, ridge=ridge)
            if res_y is None or t_fit is None:
                out[action] = (PearlLadderResult(False, "residualization_failed", association=corr), None)
                continue
            res_t = t_col - (t_fit[0] + W_mat @ t_fit[1:])
            denom = float(np.sum(weights * res_t * res_t))
            if denom <= 1e-9:
                out[action] = (PearlLadderResult(False, "zero_residual_treatment_var", association=corr), None)
                continue

            t_var_w = max(1e-9, t_w_scale * t_w_scale)
            r2_tw = float(np.clip(1.0 - denom / t_var_w, 0.0, 1.0))
            linear_vif = float("inf") if r2_tw >= 1.0 - 1e-6 else 1.0 / (1.0 - r2_tw)
            prop_cond = _propensity_overlap_condition(W_mat, t_col, weights)
            condition = max(linear_vif, prop_cond)
            inverted = math.isinf(condition) or condition >= self.condition_switch

            intervention = float(np.sum(weights * res_y * res_t) / denom)
            intervention_score = intervention * t_w_scale / y_w_scale

            if scm is None:
                out[action] = (
                    PearlLadderResult(False, "nonlinear_scm_failed", corr, intervention, intervention_score, condition=condition, inverted=inverted),
                    None,
                )
                continue

            mu_cur = cur_preds[a_idx]
            idx_a = np.flatnonzero(t_col > 0.5)
            n_a = len(idx_a)
            if n_a >= 4:
                prop_a = np.clip(tbl[idx_a, self.PROPENSITY_COL], 0.10, 1.0)
                ipw_a = weights[idx_a] / prop_a
                ipw_sum = float(np.sum(ipw_a))
                if ipw_sum > 1e-12:
                    preds_oof = np.empty(n_a, dtype=np.float64)
                    k_cv = min(5, max(2, n_a // 2))
                    folds_a = np.arange(n_a) % k_cv
                    tbl_a = tbl[idx_a]
                    w_a = weights[idx_a]
                    ridge_a = 0.50 if early_mode else 1e-2
                    stumps_a = 2 if early_mode else 4
                    for kf in range(k_cv):
                        val_f = folds_a == kf
                        tr_f = ~val_f
                        if int(np.sum(tr_f)) >= 4 and float(np.std(tbl_a[tr_f, self.TARGET_COL])) > 1e-9:
                            fold_mod = fit_nonlinear_scm(
                                tbl_a[tr_f], list(self.BACKDOOR_COLS), self.TARGET_COL,
                                weights=w_a[tr_f], max_stumps=stumps_a, ridge=ridge_a,
                            )
                            if fold_mod is not None:
                                preds_oof[val_f] = [fold_mod.predict(tbl_a[vi]) for vi in np.flatnonzero(val_f)]
                                continue
                        preds_oof[val_f] = [scm.predict_action(tbl_a[vi], a_idx) for vi in np.flatnonzero(val_f)]
                    dr_resid = float(np.sum(ipw_a * (y_col[idx_a] - preds_oof)) / ipw_sum)
                else:
                    dr_resid = 0.0
            else:
                dr_resid = 0.0
            do_exp = float(np.clip(mu_cur + dr_resid, -2.0, 2.0))

            alt_counts: Dict[int, float] = {}
            for i in range(len(tbl)):
                if t_col[i] <= 0.5:
                    taken_i = int(taken_actions[i])
                    alt_counts[taken_i] = alt_counts.get(taken_i, 0.0) + float(weights[i])
            tot_alt_w = sum(alt_counts.values())
            if tot_alt_w > 1e-12:
                do_base = sum((w_alt / tot_alt_w) * cur_preds[alt_i] for alt_i, w_alt in alt_counts.items())
                do_base = float(np.clip(do_base, -2.0, 2.0))
            else:
                do_base = 0.0

            uplift = do_exp - do_base
            cat, strength, a_sc, b_sc, s_sc, n_sc = evaluate_causal_story(corr, intervention, intervention_score, uplift / y_w_scale, condition, inverted)
            out[action] = (
                PearlLadderResult(
                    True, "ok_ridge" if early_mode else "ok", corr, intervention, intervention_score,
                    do_exp, uplift, uplift / y_w_scale, condition, inverted, cat, strength, a_sc, b_sc, s_sc, n_sc,
                ),
                scm,
            )
        return out

    def evaluate_ladder(self, current_w: np.ndarray, action: ActionType) -> Tuple[PearlLadderResult, Optional[MultiActionSCM]]:
        return self.evaluate_ladders_batch(current_w, [action])[action]

    def abductive_counterfactual_with_scm(self, observed_row: np.ndarray, alt_action: ActionType, scm: MultiActionSCM) -> Tuple[float, float, bool]:
        taken_act = int(np.argmax(observed_row[self.ACTION_ONEHOT_OFFSET : self.ACTION_ONEHOT_OFFSET + len(ALL_ACTIONS)]))
        y_fact = scm.predict_action(observed_row, taken_act)
        noise_u = float(observed_row[self.TARGET_COL] - y_fact)
        cf_reward = float(np.clip(scm.predict_action(observed_row, int(alt_action)) + noise_u, -2.0, 2.0))
        return cf_reward, 1.0 / (1.0 + abs(noise_u)), True

    def abductive_counterfactual_batch(self, observed_row: np.ndarray, alt_actions: List[ActionType]) -> Dict[ActionType, Tuple[float, float]]:
        n_rows = len(self.history)
        if n_rows < self.MIN_EARLY_ROWS or not self._backdoor_ok:
            return {}
        early_mode = n_rows < (len(self.BACKDOOR_COLS) + 5)
        tbl = np.asarray(self.history, dtype=np.float64)
        weights, n_eff = self._local_kernel_weights(tbl, observed_row[self.BACKDOOR_COLS])
        min_neff = min(6.0, 0.55 * n_rows) if early_mode else 6.0
        if n_eff < min_neff:
            return {}
        scm = self._fit_multi_action_scm(tbl, weights, early_mode)
        if scm is None:
            return {}
        res: Dict[ActionType, Tuple[float, float]] = {}
        taken_counts = np.sum(tbl[:, self.ACTION_ONEHOT_OFFSET : self.ACTION_ONEHOT_OFFSET + len(ALL_ACTIONS)] > 0.5, axis=0)
        taken_act = int(np.argmax(observed_row[self.ACTION_ONEHOT_OFFSET : self.ACTION_ONEHOT_OFFSET + len(ALL_ACTIONS)]))
        if int(taken_counts[taken_act]) == 0:
            return {}
        for alt in alt_actions:
            if int(taken_counts[int(alt)]) == 0:
                continue
            cf_val, cf_prec, ready = self.abductive_counterfactual_with_scm(observed_row, alt, scm)
            if ready:
                res[alt] = (cf_val, cf_prec)
        return res

    def abductive_counterfactual(self, observed_row: np.ndarray, alt_action: ActionType) -> Tuple[float, float, bool]:
        batch = self.abductive_counterfactual_batch(observed_row, [alt_action])
        if alt_action not in batch:
            return 0.0, 0.0, False
        val, prec = batch[alt_action]
        return val, prec, True


class CounterfactualEstimator:
    def __init__(self, num_actions: int, w_dim: int, decay: float = 0.985, prior_reg: float = 0.5) -> None:
        self.num_actions, self.size, self.decay, self.prior_reg = num_actions, w_dim + 1, decay, prior_reg
        self.xtx = [np.eye(self.size, dtype=np.float64) * prior_reg for _ in range(num_actions)]
        self.xty = [np.zeros(self.size, dtype=np.float64) for _ in range(num_actions)]
        self.mass = [0.0 for _ in range(num_actions)]

    def observe(self, backdoor_w: np.ndarray, action: ActionType, cf_val: float, weight: float) -> None:
        if weight <= 0.0 or not math.isfinite(cf_val) or not np.all(np.isfinite(backdoor_w)):
            return
        a, x = int(action), np.concatenate([[1.0], backdoor_w])
        reg = getattr(self, "prior_reg", 0.5)
        self.xtx[a] = self.decay * self.xtx[a] + (1.0 - self.decay) * reg * np.eye(self.size, dtype=np.float64) + weight * np.outer(x, x)
        self.xty[a] = self.decay * self.xty[a] + (weight * cf_val) * x
        self.mass[a] = self.decay * self.mass[a] + weight

    def predict(self, backdoor_w: np.ndarray, action: ActionType) -> Tuple[float, float]:
        a = int(action)
        if self.mass[a] < 0.5:
            return 0.0, 0.0
        x = np.concatenate([[1.0], backdoor_w])
        return float(np.clip(np.dot(np.linalg.solve(self.xtx[a], self.xty[a]), x), -1.5, 1.5)), min(0.75, 0.15 * self.mass[a])

    def on_weight_commit(self, flush: bool = False, gamma_shock: float = 0.20) -> None:
        """Reset or symmetrically revert pre-commit counterfactual ridge statistics."""
        reg = getattr(self, "prior_reg", 0.5)
        if flush or gamma_shock <= 0.0:
            self.xtx = [np.eye(self.size, dtype=np.float64) * reg for _ in range(self.num_actions)]
            self.xty = [np.zeros(self.size, dtype=np.float64) for _ in range(self.num_actions)]
            self.mass = [0.0 for _ in range(self.num_actions)]
            return
        g = float(np.clip(gamma_shock, 1e-4, 1.0))
        eye_reg = np.eye(self.size, dtype=np.float64) * reg
        for a in range(self.num_actions):
            self.xtx[a] = g * self.xtx[a] + (1.0 - g) * eye_reg
            self.xty[a] = g * self.xty[a]
            self.mass[a] = g * self.mass[a]
