from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from action import ActionType, ACTION_SPECS, ALL_ACTIONS, CORE_ACTIONS
from hindsight import HindsightMCPTool
from jev import LocalJevEvaluator
from prompts import PromptStore, get_default_prompts
from tasks import extract_last_code, extract_last_number, summarize_candidate
from tools import PlaywrightBrowserTool, ProjectWorkspaceTool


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
    has_memory_evidence: bool = False
    jev_composite: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DraftCandidate:
    text: str
    step: int
    action: str
    jev_composite: Optional[float] = None
    jev_min_core: Optional[float] = None
    jev_scores: Dict[str, float] = field(default_factory=dict)
    jev_report: str = ""
    draft_status: float = 0.0
    verifier_signal: float = 0.0
    hit_token_limit: bool = False
    workspace_ok: Optional[bool] = None
    entropy: float = 0.0
    margin: float = 1.0


@dataclass
class CognitiveWorkspace:
    """Persistent structured working memory across steps of an episode."""
    critiques: List[str] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    tool_trace: List[str] = field(default_factory=list)

    def summary(self, candidates: List[DraftCandidate]) -> str:
        parts: List[str] = []
        if candidates:
            c_lines = []
            for idx, c in enumerate(candidates[-4:]):
                jev_s = f"JEV={c.jev_composite:.2f}" if c.jev_composite is not None else "uninspected"
                trunc_s = ", TRUNCATED" if c.hit_token_limit else ""
                c_lines.append(f"  - #{idx} ({c.action}@step{c.step}: {jev_s}, status={c.draft_status:+.2f}{trunc_s})")
            parts.append("Candidates:\n" + "\n".join(c_lines))
        else:
            parts.append("Candidates: (none generated yet)")
        if self.tool_trace:
            parts.append("Tool trace:\n  " + "\n  ".join(self.tool_trace[-4:]))
        if self.hypotheses:
            parts.append("Explored angles:\n  " + "\n  ".join(self.hypotheses[-3:]))
        if self.critiques:
            parts.append("Recent surgical critiques:\n  " + "\n  ".join(c.replace("\n", " ")[:180] for c in self.critiques[-2:]))
        return "\n".join(parts)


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
    OBS_DIM = 23
    available_actions = CORE_ACTIONS

    def __init__(self, seed: int = 123, trap_prob: float = 0.60, inspect_fnr: float = 0.0, explore_escape: float = 0.85, challenge_escape: float = 0.70, challenge_regress: float = 0.12) -> None:
        self.rng = np.random.default_rng(seed)
        self.trap_prob, self.inspect_fnr, self.explore_escape, self.challenge_escape, self.challenge_regress = (
            trap_prob, inspect_fnr, explore_escape, challenge_escape, challenge_regress
        )
        q, _ = np.linalg.qr(self.rng.normal(size=(12, 12)))
        self.G_valid, self.G_conflict = q[:, :6] * 1.4, q[:, 6:10] * 1.2
        self.reset_episode()

    def clone_with_shifted_dynamics(self, seed: int, trap_prob: float = 0.72, inspect_fnr: float = 0.25, explore_escape: float = 0.75, challenge_escape: float = 0.65, challenge_regress: Optional[float] = None) -> "SimulatedTrapLLM":
        reg = self.challenge_regress if challenge_regress is None else challenge_regress
        env = SimulatedTrapLLM(seed, trap_prob, inspect_fnr, explore_escape, challenge_escape, reg)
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

    def legal_actions(self, step: int, max_steps: int) -> List[ActionType]:
        return [
            a for a in self.available_actions
            if a != ActionType.INSPECT or (abs(self.draft_status) <= 0.1 and step < max_steps - 1)
        ]

    def _emit_obs(self, prev_action: Optional[ActionType], verifier: float, rep_ratio: float, is_ext: bool, text: str, done: bool = False, solved: Optional[bool] = None) -> StepOutcome:
        consistent = (self.cur_mode == self.true_mode)
        if not is_ext:
            self.last_ent = float(np.clip((0.22 if consistent else 0.24) + self.rng.normal(0.0, 0.04), 0.05, 1.5))
            self.last_surp = float(np.clip(self.last_ent + (0.35 if prev_action == ActionType.EXPLORE else 0.02) + self.rng.normal(0, 0.05), 0.05, 2.5))
            self.last_margin = float(np.clip((0.68 if consistent else 0.65) + self.rng.normal(0.0, 0.05), 0.10, 0.98))
        sem = self.G_valid @ self.true_latent + self.rng.normal(0.0, 0.03, size=12) + (0.0 if consistent else self.G_conflict @ self.conflict_latent)
        telemetry = np.array([
            math.tanh(self.last_ent / 2.0), math.tanh(self.last_surp / 2.0), self.last_margin,
            rep_ratio, verifier, self.draft_status, 1.0 if is_ext else 0.0, min(1.0, self.step_count / 6.0), 0.0, 0.0, 0.0,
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
            self.draft_status = 0.0
            if self.cur_mode != self.true_mode:
                if self.rng.random() < self.challenge_escape:
                    self.cur_mode = self.true_mode
                return self._emit_obs(action, 0.0, 0.20, False, f"[CHALLENGE] revised -> mode={self.cur_mode}")
            if self.rng.random() < self.challenge_regress:
                self.cur_mode = 1 - self.cur_mode
            return self._emit_obs(action, 0.0, 0.20, False, f"[CHALLENGE] revised -> mode={self.cur_mode}")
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
    JEV_DIM = 12
    OBS_DIM = 36

    _POLICY_SPECS: Dict[ActionType, Tuple[str, str]] = {
        ActionType.EXPLOIT:   ("A", "EXPLOIT — write, ground, synthesize, or tighten the direct response"),
        ActionType.EXPLORE:   ("B", "EXPLORE — generate a fresh draft from a genuinely orthogonal angle"),
        ActionType.CHALLENGE: ("C", "CHALLENGE — diagnose flaws and substantially rewrite the draft"),
        ActionType.INSPECT:   ("D", "INSPECT — evaluate draft via 12-D JEV & workspace tests"),
        ActionType.STOP:      ("E", "STOP — commit the current verified/best candidate as final"),
        ActionType.BROWSE:    ("F", "BROWSE — search or open web pages via headless Chromium"),
        ActionType.WORKSPACE: ("G", "WORKSPACE — create/read/edit/run code in sandboxed workspace"),
        ActionType.MEMORY:    ("H", "MEMORY — recall/reflect/retain in Hindsight long-term memory"),
    }

    def __init__(
        self, model_name: str, verifier_fn: Optional[Callable[[str], Tuple[float, str]]] = None,
        grade_fn: Optional[Callable[[str, str], bool]] = None, device: Optional[str] = None,
        max_new_tokens: int = 1024, seed: int = 42, jev: Optional[LocalJevEvaluator] = None,
        browser: Optional[PlaywrightBrowserTool] = None, workspace: Optional[ProjectWorkspaceTool] = None,
        hindsight: Optional[HindsightMCPTool] = None, enable_tools: bool = False, dtype: str = "auto",
        prompts: Optional[PromptStore] = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, TextIteratorStreamer

        self.prompts = prompts or get_default_prompts()

        self.torch = torch
        self._LogitsProcessor = LogitsProcessor
        self._LogitsProcessorList = LogitsProcessorList
        self._TextIteratorStreamer = TextIteratorStreamer
        self.device = device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_new_tokens, self.verifier_fn, self.grade_fn = max_new_tokens, verifier_fn, grade_fn
        self.jev, self.browser, self.workspace, self.hindsight = jev, browser, workspace, hindsight
        self.enable_tools = enable_tools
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
        self.proj = np.random.default_rng(seed).normal(0.0, 1.0 / math.sqrt(int(hidden_size)), size=(8, int(hidden_size))).astype(np.float64)

        self._final_norm = self._find_final_norm_module()
        if self._final_norm is None:
            raise RuntimeError(
                f"Unsupported CausalLM architecture '{type(self.model).__name__}': "
                "could not locate final layer norm module for zero-overhead hidden-state hook."
            )

        self.eos_ids: Set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, (list, tuple, set)):
            self.eos_ids.update(int(x) for x in gen_eos if x is not None)
        elif gen_eos is not None:
            self.eos_ids.add(int(gen_eos))

        self.task_prompt, self.task_kind, self.chat_mode = "", "general", False
        self.weight_commit_id: str = "base"
        self.chat_history: List[Dict[str, str]] = []
        self.max_history_turns = 6
        self.current_draft = self.prev_draft = self.last_inspection = self.last_tool_note = self.last_critique = ""
        self.current_draft_truncated = False
        self.failed_attempts: List[str] = []
        self.candidates: List[DraftCandidate] = []
        self.active_candidate_idx: Optional[int] = None
        self.best_candidate_idx: Optional[int] = None
        self.cog_ws = CognitiveWorkspace()
        self._h_prompt: Optional[np.ndarray] = None
        self._h_prev: Optional[np.ndarray] = None
        self._h_mean: Optional[np.ndarray] = None
        self._h_count: int = 0
        self._last_prior_entropy: float = 0.5
        self.last_policy_mass: float = 1.0
        self.last_jev_delta: Optional[float] = None
        self.draft_status, self.step_count, self.last_rep_ratio = 0.0, 0, 0.0
        self.last_action: Optional[ActionType] = None
        self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin = 0.0, 0.0, 1.0

    @property
    def available_actions(self) -> List[ActionType]:
        can_inspect = (
            self.verifier_fn is not None
            or (self.jev is not None and self.jev.active)
            or (self.workspace is not None and self.workspace.active_project is not None)
        )
        avail = [ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE]
        if can_inspect:
            avail.append(ActionType.INSPECT)
        avail.append(ActionType.STOP)
        if self.enable_tools:
            if self.browser is not None:
                avail.append(ActionType.BROWSE)
            if self.workspace is not None:
                avail.append(ActionType.WORKSPACE)
        if self.hindsight is not None and self.hindsight.is_connected:
            avail.append(ActionType.MEMORY)
        return avail

    def legal_actions(self, step: int, max_steps: int) -> List[ActionType]:
        has_cand = self._has_candidate(self.current_draft)
        legal: List[ActionType] = []
        for a in self.available_actions:
            if not has_cand and a in (ActionType.STOP, ActionType.INSPECT, ActionType.CHALLENGE):
                continue
            if a == ActionType.INSPECT and (abs(self.draft_status) > 0.1 or step >= max_steps - 1):
                continue
            if a == ActionType.EXPLOIT and has_cand and self.last_action == ActionType.EXPLOIT:
                continue
            if a == ActionType.EXPLOIT and has_cand and self.draft_status <= -0.5:
                continue
            legal.append(a)
        return legal or list(self.available_actions)

    def reset_hidden_centering(self, new_commit_id: Optional[str] = None) -> None:
        """Reset online hidden-state centering buffers when weights change coordinate frames."""
        self._h_mean = None
        self._h_count = 0
        self._h_prev = None
        self._h_prompt = None
        if new_commit_id is not None:
            self.weight_commit_id = new_commit_id

    def sync_projection(self, agent: Any) -> None:
        """Persist/restore the hidden-state projection matrix and running centering state on the agent checkpoint."""
        if getattr(agent, "weight_commit_id", None):
            self.weight_commit_id = str(agent.weight_commit_id)
        hidden_dim = int(self.proj.shape[1])
        if getattr(agent, "proj_matrix", None) is not None:
            if getattr(agent, "proj_hidden_size", None) != hidden_dim or agent.proj_matrix.shape != self.proj.shape:
                raise ValueError(
                    f"Checkpoint projection mismatch: agent has shape {agent.proj_matrix.shape} "
                    f"(hidden={agent.proj_hidden_size}), model expects {self.proj.shape} (hidden={hidden_dim})."
                )
            self.proj = agent.proj_matrix.copy()
            h_mean = getattr(agent, "h_mean", None)
            if h_mean is not None and h_mean.shape == (hidden_dim,):
                self._h_mean = h_mean.copy()
                self._h_count = int(getattr(agent, "h_count", 0))
            else:
                self._h_mean = None
                self._h_count = 0
        else:
            self.sync_to_agent(agent)

    def sync_to_agent(self, agent: Any) -> None:
        """Write current projection matrix and Welford hidden-state centering statistics onto agent before saving."""
        agent.proj_matrix = self.proj.copy()
        agent.proj_hidden_size = int(self.proj.shape[1])
        agent.h_mean = self._h_mean.copy() if self._h_mean is not None else None
        agent.h_count = int(self._h_count)
        agent.weight_commit_id = getattr(self, "weight_commit_id", "base")

    def compute_action_priors(self, legal_acts: List[ActionType]) -> Tuple[Dict[ActionType, float], float]:
        if len(legal_acts) <= 1:
            priors = {a: 1.0 for a in legal_acts}
            self._last_prior_entropy = 0.0
            self.last_policy_mass = 1.0
            return priors, 0.0

        legal_lines = [f"{self._POLICY_SPECS[a][0]}: {self._POLICY_SPECS[a][1]}" for a in legal_acts]
        legal_letters = "/".join(self._POLICY_SPECS[a][0] for a in legal_acts)
        has_cand = self._has_candidate(self.current_draft)
        last_act_name = ACTION_SPECS[self.last_action].name if self.last_action is not None else "NONE"
        draft_meta = (
            f"step={self.step_count}, last_action={last_act_name}, status={self.draft_status:+.2f}, rep={self.last_rep_ratio:.2f}, truncated={self.current_draft_truncated}"
            if has_cand else f"no candidate draft yet (last_action={last_act_name})"
        )
        policy_prompt = self.prompts.render(
            "policy.select_action",
            task_prompt=self.task_prompt[:1200],
            working_state=self.cog_ws.summary(self.candidates),
            draft_meta=draft_meta,
            draft_excerpt=(self.current_draft[:1200] if has_cand else "(none)"),
            inspection_excerpt=(self.last_inspection[:900] if self.last_inspection else "(none yet)"),
            legal_actions_list="\n".join(legal_lines),
            legal_letters=legal_letters,
        )
        # Clean policy prompt without code/numeric formatting instructions that conflict with single-letter output
        grd = self._grounding_context()
        policy_sys = "You are a metacognitive action selector. Respond with ONLY one uppercase action letter." + grd
        policy_msgs = [
            {"role": "system", "content": policy_sys},
            *self.chat_history,
            {"role": "user", "content": policy_prompt},
        ]
        prompt_str = self._format_chat_messages(policy_msgs, fallback_suffix="Action:")
        inputs = self.tokenizer([prompt_str], return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs)
        last_logits = self.torch.nan_to_num(out.logits[0, -1, :].float(), nan=-1e4, posinf=1e4, neginf=-1e4)

        action_logits: List[float] = []
        tids_per_act: List[List[int]] = []
        for a in legal_acts:
            letter = self._POLICY_SPECS[a][0]
            cand_ids: List[int] = []
            for tok_str in (letter, " " + letter):
                ids = self.tokenizer.encode(tok_str, add_special_tokens=False)
                if len(ids) == 1:
                    cand_ids.append(int(ids[0]))
            if not cand_ids:
                ids = self.tokenizer.encode(letter, add_special_tokens=False)
                if ids:
                    cand_ids.append(int(ids[-1]))
            if not cand_ids:
                raise RuntimeError(f"Could not map policy letter '{letter}' to a vocabulary token ID.")
            tids_per_act.append(cand_ids)
            action_logits.append(max(float(last_logits[tid].item()) for tid in cand_ids))

        full_probs = self.torch.softmax(last_logits, dim=-1)
        all_tids = sorted({tid for tids in tids_per_act for tid in tids})
        self.last_policy_mass = float(self.torch.sum(full_probs[all_tids]).item()) if all_tids else 0.0

        policy_temp = 2.75
        arr = np.asarray(action_logits, dtype=np.float64) / policy_temp
        arr -= np.max(arr)
        exp_arr = np.exp(arr)
        probs_arr = exp_arr / np.sum(exp_arr)
        floor_alpha = 0.15
        probs_arr = (1.0 - floor_alpha) * probs_arr + floor_alpha / float(len(legal_acts))
        if self.last_policy_mass < 0.05:
            # Guard against off-distribution / <think> tail noise by smoothing toward uniform prior
            eff_w = max(0.0, self.last_policy_mass) / 0.05
            probs_arr = eff_w * probs_arr + (1.0 - eff_w) * (1.0 / float(len(legal_acts)))
        probs_arr /= np.sum(probs_arr)
        ent = -float(np.sum(probs_arr * np.log(np.maximum(probs_arr, 1e-12))))
        norm_ent = ent / math.log(float(len(legal_acts)))
        self._last_prior_entropy = norm_ent
        return {a: float(probs_arr[i]) for i, a in enumerate(legal_acts)}, norm_ent

    def close(self) -> None:
        if self.browser is not None:
            self.browser.close()
        if self.workspace is not None:
            self.workspace.close()

    def clear_chat_history(self) -> None:
        self.chat_history = []
        if self.browser is not None:
            self.browser.evidence_log = []
            self.browser.visited_urls = []
        if self.hindsight is not None:
            self.hindsight.reset_session()

    def commit_chat_turn(self, user_prompt: str, assistant_reply: str) -> None:
        if user_prompt.strip() and assistant_reply.strip():
            self.chat_history = (self.chat_history + [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": assistant_reply}])[-(self.max_history_turns * 2):]

    @staticmethod
    def _candidate_rank_key(cand: DraftCandidate) -> Tuple[int, int, float, float]:
        not_trunc = 0 if cand.hit_token_limit else 1
        status_tier = 2 if cand.draft_status > 0.5 else (0 if cand.draft_status < -0.5 else 1)
        jev_val = cand.jev_composite if cand.jev_composite is not None else -1.0
        return (not_trunc, status_tier, jev_val, cand.verifier_signal)

    def _register_candidate(
        self, text: str, step: int, action: str, hit_token_limit: bool, entropy: float, margin: float,
    ) -> DraftCandidate:
        cand = DraftCandidate(
            text=text, step=step, action=action, hit_token_limit=hit_token_limit,
            entropy=entropy, margin=margin,
        )
        self.candidates.append(cand)
        self.active_candidate_idx = len(self.candidates) - 1
        if self.best_candidate_idx is None:
            self.best_candidate_idx = self.active_candidate_idx
        return cand

    def _select_best_candidate(self) -> Optional[DraftCandidate]:
        if not self.candidates:
            return None
        best_idx = max(range(len(self.candidates)), key=lambda i: self._candidate_rank_key(self.candidates[i]))
        self.best_candidate_idx = best_idx
        return self.candidates[best_idx]

    @staticmethod
    def _summarize_thesis(text: str, max_len: int = 160) -> str:
        for line in text.splitlines():
            clean = re.sub(r"^[#*\-\d.\s]+", "", line).strip()
            if len(clean) >= 24:
                return clean[:max_len]
        return text.strip().replace("\n", " ")[:max_len]

    def _generate_tool_json(self, tool_prompt: str, max_tokens: int = 220) -> str:
        messages = [
            {"role": "system", "content": self.prompts.render("system.tool_json_emitter")},
            {"role": "user", "content": tool_prompt},
        ]
        base = self._format_chat_messages(messages, fallback_suffix="JSON:")
        inputs = self.tokenizer([base + "{"], return_tensors="pt").to(self.device)
        in_len = inputs["input_ids"].shape[1]
        with self.torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        return "{" + self.tokenizer.decode(gen[0, in_len:], skip_special_tokens=True).strip()

    def _infer_task_kind(self, prompt: str, chat_mode: bool = False) -> str:
        low = prompt.lower()
        if "final:" in low:
            return "numeric"
        if "```python" in low or "def " in low or "python function" in low or "python class" in low or "class " in low:
            if chat_mode and any(low.strip().startswith(p) for p in ("explain ", "what is ", "what does ", "how does ", "why ")):
                return "general"
            return "code"
        return "general"

    def _format_hint(self) -> str:
        return self.prompts.render(f"format_hints.{self.task_kind}")

    def _has_candidate(self, text: str) -> bool:
        if not text.strip():
            return False
        if self.task_kind == "code":
            return extract_last_code(text) is not None
        if self.task_kind == "numeric":
            return extract_last_number(text) is not None
        return len(text.strip()) > 0

    def _grounding_context(self) -> str:
        chunks = []
        if self.hindsight is not None and self.hindsight.evidence_log:
            chunks.append(f"Retrieved Long-Term Memory:\n{self.hindsight.evidence_summary()[:2400]}")
        if self.browser is not None and self.browser.evidence_log:
            chunks.append(f"Retrieved Web Evidence:\n{self.browser.evidence_summary()[:2400]}")
        if self.workspace is not None and self.workspace.active_project is not None:
            tree = self.workspace.list_tree()
            if tree or self.workspace.last_report:
                chunks.append(f"Active Workspace ({self.workspace.active_project}, exec={self.workspace.exec_mode_label}): files={tree[:20]}\n{self.workspace.last_report[:800]}")
        if not chunks:
            return ""
        header = self.prompts.render("grounding.header")
        return f"\n\n{header}\n" + "\n\n".join(chunks)

    def _format_chat_messages(self, messages: List[Dict[str, str]], fallback_suffix: str = "Response:") -> str:
        """Format chat messages cleanly across tokenizers, folding system prompts when unsupported."""
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                # Fold leading system message(s) into the first user turn for Mistral/legacy templates
                sys_chunks = [m["content"].strip() for m in messages if m.get("role") == "system" and m.get("content", "").strip()]
                non_sys = [dict(m) for m in messages if m.get("role") != "system"]
                if sys_chunks and non_sys and non_sys[0].get("role") == "user":
                    non_sys[0]["content"] = "\n\n".join(sys_chunks) + "\n\n" + non_sys[0]["content"]
                elif sys_chunks:
                    non_sys.insert(0, {"role": "user", "content": "\n\n".join(sys_chunks)})
                return self.tokenizer.apply_chat_template(non_sys, tokenize=False, add_generation_prompt=True)
        return "".join(f"\n\n{m['role'].capitalize()}: {m['content']}" for m in messages).lstrip() + f"\n\n{fallback_suffix}"

    def _build_chat_prompt(self, user_content: str, include_history: bool = True, include_grounding: bool = True) -> str:
        sys_intro = self.prompts.render("system.general_intro" if self.task_kind == "general" else "system.task_intro")
        include_code_rule = (
            self.task_kind == "code"
            or (self.workspace is not None and self.workspace.active_project is not None)
        )
        code_rule = self.prompts.render("system.code_rule") if include_code_rule else ""
        no_repeat = self.prompts.render("system.no_repeat_rule")
        grd = self._grounding_context() if include_grounding else ""
        history = self.chat_history if include_history else []
        cap_intro = ""
        if self.chat_mode:
            caps: List[str] = []
            if self.enable_tools and self.browser is not None:
                caps.append("live web browsing & page inspection via Playwright Chromium")
            if self.enable_tools and self.workspace is not None:
                caps.append(f"a sandboxed project workspace ({self.workspace.exec_mode_label}) for creating, editing, and running code & tests")
            if self.hindsight is not None and self.hindsight.is_connected:
                caps.append("persistent cross-session Hindsight long-term memory (recall, reflect, mental models, directives)")
            if self.jev is not None and self.jev.active:
                caps.append("12-dimension System-1 draft evaluation and iterative self-challenge")
            if caps:
                cap_intro = self.prompts.render("system.capabilities_intro", capabilities="; ".join(caps))
        sys_parts = [p for p in (sys_intro, cap_intro, code_rule, no_repeat, self._format_hint()) if p]
        messages = [
            {"role": "system", "content": " ".join(sys_parts) + grd},
            *history,
            {"role": "user", "content": user_content},
        ]
        return self._format_chat_messages(messages, fallback_suffix="Response:")

    def reset_episode(
        self, prompt: str, verifier_fn: Optional[Callable[[str], Tuple[float, str]]] = None,
        grade_fn: Optional[Callable[[str, str], bool]] = None, chat_mode: bool = False,
        init_temperature: float = 0.0, direct_step0: bool = False,
    ) -> StepOutcome:
        if verifier_fn is not None:
            self.verifier_fn = verifier_fn
        if grade_fn is not None:
            self.grade_fn = grade_fn
        if self.jev is not None:
            self.jev.reset_episode_state()
        if self.workspace is not None:
            self.workspace.reset_turn_tracking()
        self.task_prompt, self.chat_mode = prompt, chat_mode
        if self.chat_mode and self.verifier_fn is None and self.grade_fn is None:
            self.task_kind = "general"
        else:
            self.task_kind = self._infer_task_kind(prompt, chat_mode=chat_mode)
        self.current_draft = self.prev_draft = self.last_inspection = self.last_tool_note = self.last_critique = ""
        self.current_draft_truncated = False
        self.failed_attempts = []
        self.candidates = []
        self.active_candidate_idx = self.best_candidate_idx = None
        self.cog_ws = CognitiveWorkspace()
        self._h_prompt = None
        self._h_prev = None
        self._last_prior_entropy = 0.5
        self.last_jev_delta = None
        self.draft_status, self.step_count, self.last_rep_ratio = 0.0, 0, 0.0
        self.last_action = None
        self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin = 0.0, 0.0, 1.0

        # Collect relevant long-term context from Hindsight before Step 0
        if self.chat_mode and self.hindsight is not None:
            self.hindsight.collect_context(prompt)

        if self.chat_mode:
            out = self._prefill_measure(prompt, 0.0, "[Ready: controller selecting Step 0 action]", is_ext=False)
            if self._h_prev is not None:
                self._h_prompt = self._h_prev.copy()
            out.meta["unified_start"] = True
            return out

        if direct_step0 and self.task_kind == "numeric":
            out = self._generate_and_measure(
                self.task_prompt, temperature=init_temperature, update_draft=True,
                max_tokens_override=20, action_label="init",
                assistant_prefix="FINAL: ",
                system_override="Answer the problem directly with ONLY a single number after FINAL: and nothing else.",
            )
        elif direct_step0 and self.task_kind == "code":
            out = self._generate_and_measure(
                self.task_prompt, temperature=init_temperature, update_draft=True,
                max_tokens_override=512, action_label="init",
                system_override="Write ONLY the requested Python function directly inside a ```python``` block with no explanation or commentary.",
            )
        else:
            user_msg = self.prompts.render("initial_draft.task", task_prompt=self.task_prompt, format_hint=self._format_hint())
            max_ov = 320 if direct_step0 else None
            out = self._generate_and_measure(user_msg, temperature=init_temperature, update_draft=True, max_tokens_override=max_ov, action_label="init")
        if self._h_prev is not None and self._h_prompt is None:
            self._h_prompt = self._h_prev.copy()
        return out

    def step(self, action: ActionType) -> StepOutcome:
        self.step_count += 1
        self.last_action = action
        spec = ACTION_SPECS[action]

        if action == ActionType.STOP:
            if not self._has_candidate(self.current_draft):
                user_msg = self.prompts.render(
                    "actions.stop_finalize",
                    task_prompt=self.task_prompt,
                    current_draft=self.current_draft,
                    format_hint=self._format_hint(),
                )
                out = self._generate_and_measure(user_msg, temperature=0.10, update_draft=True, action_label="STOP")
            else:
                restored_note = ""
                if self.chat_mode and self.jev is not None and self.jev.active and self.active_candidate_idx is not None:
                    active_cand = self.candidates[self.active_candidate_idx]
                    if active_cand.jev_composite is None:
                        ws_ok, ws_rep = self.workspace.verify_project() if self.workspace is not None else (None, "")
                        web_ev = self.browser.evidence_summary() if self.browser is not None else ""
                        v_sig, d_stat, report, _ = self.jev.evaluate_draft(
                            self.task_prompt, active_cand.text, web_evidence=web_ev, workspace_report=ws_rep,
                            hit_token_limit=active_cand.hit_token_limit, workspace_tests_ok=ws_ok,
                        )
                        active_cand.jev_composite = self.jev.last_composite
                        active_cand.jev_min_core = self.jev.last_min_core
                        active_cand.jev_scores = dict(self.jev.last_scores)
                        active_cand.jev_report = report
                        active_cand.draft_status = d_stat
                        active_cand.verifier_signal = v_sig
                        active_cand.workspace_ok = ws_ok
                        self.draft_status = d_stat
                        self.last_inspection = report
                best_cand = self._select_best_candidate()
                if best_cand is not None and self.active_candidate_idx is not None:
                    active_cand = self.candidates[self.active_candidate_idx]
                    if best_cand is not active_cand and self._candidate_rank_key(best_cand) > self._candidate_rank_key(active_cand):
                        best_score = best_cand.jev_composite if best_cand.jev_composite is not None else 0.0
                        act_score = active_cand.jev_composite if active_cand.jev_composite is not None else 0.0
                        if active_cand.hit_token_limit or best_cand.draft_status > active_cand.draft_status or best_score >= act_score + 0.04:
                            self.current_draft = best_cand.text
                            self.draft_status = best_cand.draft_status
                            self.current_draft_truncated = best_cand.hit_token_limit
                            self.best_candidate_idx = self.candidates.index(best_cand)
                            self.active_candidate_idx = self.best_candidate_idx
                            if self.jev is not None and best_cand.jev_composite is not None:
                                self.jev.last_composite = best_cand.jev_composite
                            restored_note = f"Step {best_cand.step} ({best_cand.action}, JEV={best_score:.2f})"
                out = self._prefill_measure(f"Problem:\n{self.task_prompt}\n\nFinal Submission:\n{self.current_draft}", self.draft_status, self.current_draft, is_ext=True)
                out.meta["hit_token_limit"] = self.current_draft_truncated
                if restored_note:
                    out.meta["restored_best"] = restored_note
            out.done = True
            if self.grade_fn is not None:
                out.solved = bool(self.grade_fn(self.current_draft, self.current_draft))
                out.verifier_signal = 1.0 if out.solved else -1.0
            return out

        if action == ActionType.BROWSE:
            if self.browser is None:
                return self._prefill_measure(self.task_prompt, -0.2, "[BROWSE unavailable]", is_ext=True)
            has_page = bool(self.browser.last_url and not self.browser.last_url.startswith("about:"))
            cur_b = f"Current URL: {self.browser.last_url or '(none)'}\nPrevious evidence:\n{self.browser.evidence_summary()[:1000]}"
            ops = self.prompts.render("tools.browse.base_ops") + (self.prompts.render("tools.browse.page_ops") if has_page else "")
            tool_prompt = self.prompts.render("tools.browse.prompt", task_prompt=self.task_prompt, browser_state=cur_b, ops=ops)
            cmd_text = self._generate_tool_json(tool_prompt, max_tokens=120)
            result = self.browser.execute_json(cmd_text)
            self.last_tool_note = result
            self.cog_ws.tool_trace.append(f"BROWSE({cmd_text[:60]}): {result.splitlines()[0][:120]}")
            sig = -0.5 if result.startswith("BROWSE_ERROR") else 0.4
            return self._prefill_measure(f"Task:\n{self.task_prompt}\n\nBrowser Output:\n{result[:2400]}", sig, f"[CMD] {cmd_text}\n{result}", is_ext=True)

        if action == ActionType.WORKSPACE:
            if self.workspace is None:
                return self._prefill_measure(self.task_prompt, -0.2, "[WORKSPACE unavailable]", is_ext=True)
            projs = self.workspace.list_projects()
            proj_info = (
                f"Shared workspace root: {self.workspace.root} (exec={self.workspace.exec_mode_label})\n"
                f"Existing projects: {projs}\n"
                f"Active project: {self.workspace.active_project or '(none)'}\n"
                f"Files: {self.workspace.list_tree()}"
            )
            tool_prompt = self.prompts.render(
                "tools.workspace.prompt",
                task_prompt=self.task_prompt,
                current_draft_excerpt=self.current_draft[:1800],
                project_info=proj_info,
            )
            cmd_text = self._generate_tool_json(tool_prompt, max_tokens=2048)
            result = self.workspace.execute_json(cmd_text)
            self.last_tool_note = result
            self.cog_ws.tool_trace.append(f"WORKSPACE({cmd_text[:60]}): {result.splitlines()[0][:120]}")
            sig = -0.5 if (result.startswith("WORKSPACE_ERROR") or self.workspace.last_test_ok is False) else 0.5
            return self._prefill_measure(f"Task:\n{self.task_prompt}\n\nWorkspace Output:\n{result[:2400]}", sig, f"[CMD] {cmd_text[:160]}\n{result}", is_ext=True)

        if action == ActionType.MEMORY:
            if self.hindsight is None:
                return self._prefill_measure(self.task_prompt, -0.2, "[MEMORY unavailable]", is_ext=True)
            mem_info = f"Hindsight MCP: {self.hindsight.url} ({self.hindsight.last_status})\nAvailable tools: {', '.join(self.hindsight.available_tools)}\nRecent memory evidence:\n{self.hindsight.evidence_summary()[:1200]}"
            tool_prompt = self.prompts.render("tools.memory.prompt", task_prompt=self.task_prompt, memory_info=mem_info)
            cmd_text = self._generate_tool_json(tool_prompt, max_tokens=240)
            result = self.hindsight.execute_json(cmd_text)
            self.last_tool_note = result
            self.cog_ws.tool_trace.append(f"MEMORY({cmd_text[:60]}): {result.splitlines()[0][:120]}")
            sig = -0.5 if result.startswith("MEMORY_ERROR") else 0.45
            return self._prefill_measure(f"Task:\n{self.task_prompt}\n\nHindsight Memory Output:\n{result[:2400]}", sig, f"[CMD] {cmd_text[:160]}\n{result}", is_ext=True)

        if action == ActionType.INSPECT and self.verifier_fn is not None:
            v_score, v_msg = self.verifier_fn(self.current_draft)
            if v_score >= 0.9:
                self.draft_status, self.last_inspection = 1.0, f"PASSED: {v_msg}"
            elif v_score <= -0.9:
                self.draft_status, self.last_inspection = -1.0, f"FAILED: {v_msg}"
                note = f"{summarize_candidate(self.current_draft, self.task_kind)} -> {v_msg}"
                if note not in self.failed_attempts:
                    self.failed_attempts = (self.failed_attempts + [note])[-3:]
            else:
                self.draft_status, self.last_inspection = -0.2, f"INCOMPLETE: {v_msg}"
            if self.active_candidate_idx is not None:
                c = self.candidates[self.active_candidate_idx]
                c.draft_status, c.verifier_signal = self.draft_status, v_score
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
                self.last_jev_delta = self.jev.last_delta
                if self.active_candidate_idx is not None:
                    c = self.candidates[self.active_candidate_idx]
                    c.jev_composite = self.jev.last_composite
                    c.jev_min_core = self.jev.last_min_core
                    c.jev_scores = dict(self.jev.last_scores)
                    c.jev_report = report
                    c.draft_status = d_stat
                    c.verifier_signal = v_sig
                    c.workspace_ok = ws_ok
                if self.draft_status <= -0.9:
                    note = f"{summarize_candidate(self.current_draft, self.task_kind)} -> {report.splitlines()[-1][:120]}"
                    if note not in self.failed_attempts:
                        self.failed_attempts = (self.failed_attempts + [note])[-3:]
                out = self._prefill_measure(f"Task:\n{self.task_prompt}\n\nDraft:\n{self.current_draft}\n\nExternal Eval:\n{report}", v_sig, report, is_ext=True)
                out.meta["jev_composite"] = self.jev.last_composite
                out.meta["jev_delta"] = self.jev.last_delta
                return out
            if ws_ok is None:
                raise RuntimeError("INSPECT called with no active external verifier, JEV evaluator, or workspace checks.")
            if self.current_draft_truncated or ws_ok is False:
                self.draft_status = -1.0
                msg = f"FAIL: truncated={self.current_draft_truncated}, ws_ok={ws_ok} {ws_rep}"
                self.last_inspection = msg
                return self._prefill_measure(msg, -1.0, msg, is_ext=True)
            self.draft_status, self.last_inspection = 1.0, f"PASS (workspace checks: {ws_rep})"
            return self._prefill_measure(self.last_inspection, 1.0, self.last_inspection, is_ext=True)

        is_general_chat = self.chat_mode and self.task_kind == "general"
        if action == ActionType.EXPLORE:
            neg = (self.prompts.render("actions.explore.failed_attempts_header") + "\n- ".join(self.failed_attempts)) if self.failed_attempts else ""
            theses = [
                f"{c.action}@step{c.step}: {self._summarize_thesis(c.text)}"
                for c in self.candidates[-3:] if c.text.strip()
            ]
            if not theses and self.current_draft:
                theses = [self._summarize_thesis(self.current_draft)]
            prior_angle = (
                self.prompts.render("actions.explore.prior_angle_template", prior_theses="\n- ".join(theses))
                if theses else ""
            )
            user_msg = self.prompts.render(
                "actions.explore.general" if is_general_chat else "actions.explore.task",
                task_prompt=self.task_prompt,
                failed_attempts=neg,
                prior_angle=prior_angle,
                format_hint=self._format_hint(),
            )
            self.draft_status, self.last_inspection, self.last_critique = 0.0, "", ""
            out = self._generate_and_measure(
                user_msg, temperature=spec.temperature, update_draft=True, repetition_penalty=1.08, top_p=0.95, action_label="EXPLORE",
            )
            self.cog_ws.hypotheses.append(self._summarize_thesis(out.text))
            return out

        if action == ActionType.CHALLENGE:
            base_draft = self.current_draft
            base_inspection = self.last_inspection
            best_cand = self._select_best_candidate()
            if best_cand is not None and best_cand.text.strip() and self.active_candidate_idx is not None:
                active_cand = self.candidates[self.active_candidate_idx]
                if self._candidate_rank_key(best_cand) > self._candidate_rank_key(active_cand) and best_cand.jev_composite is not None:
                    base_draft = best_cand.text
                    base_inspection = best_cand.jev_report or self.last_inspection
            critique_text = ""
            if self.chat_mode and base_draft.strip():
                diag_prompt = self.prompts.render(
                    "actions.challenge.diagnose",
                    task_prompt=self.task_prompt,
                    current_draft=base_draft[:2600],
                    last_inspection=base_inspection or "No external evaluation yet; identify structural, empirical, or logical gaps.",
                )
                saved_cb = self.stream_cb
                self.stream_cb = None
                try:
                    diag_out = self._generate_and_measure(
                        diag_prompt, temperature=0.45, update_draft=False, max_tokens_override=220, action_label="DIAGNOSE",
                    )
                    critique_text = diag_out.text.strip()
                finally:
                    self.stream_cb = saved_cb
                self.last_critique = critique_text
                if critique_text:
                    self.cog_ws.critiques.append(critique_text)

            if critique_text:
                critique_dir = self.prompts.render(
                    "actions.challenge.with_critique",
                    last_inspection=base_inspection or "Self-diagnosis mode",
                    surgical_critique=critique_text,
                )
            elif base_inspection:
                critique_dir = self.prompts.render("actions.challenge.with_inspection", last_inspection=base_inspection)
            else:
                critique_dir = self.prompts.render("actions.challenge.self_critique")
            user_msg = self.prompts.render(
                "actions.challenge.general" if is_general_chat else "actions.challenge.task",
                task_prompt=self.task_prompt,
                current_draft=base_draft,
                critique_dir=critique_dir,
                format_hint=self._format_hint(),
            )
            self.draft_status, self.last_inspection = 0.0, ""
            out = self._generate_and_measure(user_msg, temperature=spec.temperature, update_draft=True, repetition_penalty=1.08, action_label="CHALLENGE")
            if critique_text:
                out.meta["critique"] = critique_text
            return out

        if not self._has_candidate(self.current_draft):
            has_grounding = bool(self._grounding_context())
            if is_general_chat and not has_grounding:
                user_msg = self.task_prompt
                action_label = "EXPLOIT(direct)"
            else:
                user_msg = self.prompts.render(
                    "initial_draft.grounded" if is_general_chat else "initial_draft.task",
                    task_prompt=self.task_prompt,
                    format_hint=self._format_hint(),
                )
                action_label = "EXPLOIT(grounded)"
            self.draft_status, self.last_inspection = 0.0, ""
            return self._generate_and_measure(user_msg, temperature=spec.temperature, update_draft=True, repetition_penalty=1.04, action_label=action_label)

        if self.chat_mode and len(self.candidates) >= 2:
            ranked = sorted(self.candidates, key=self._candidate_rank_key, reverse=True)
            cand_a = ranked[0]
            if cand_a.draft_status >= -0.5 and not cand_a.hit_token_limit:
                cand_b = next(
                    (
                        c for c in ranked[1:]
                        if c.draft_status >= -0.5 and not c.hit_token_limit and ngram_repetition_ratio(cand_a.text, c.text) < 0.50
                    ),
                    None,
                )
                if cand_b is not None:
                    user_msg = self.prompts.render(
                        "actions.exploit.synthesize",
                        task_prompt=self.task_prompt,
                        candidate_a=cand_a.text[:2200],
                        candidate_b=cand_b.text[:2200],
                    )
                    self.draft_status, self.last_inspection = 0.0, ""
                    return self._generate_and_measure(user_msg, temperature=spec.temperature, update_draft=True, repetition_penalty=1.05, action_label="EXPLOIT(synth)")

        best_cand = self._select_best_candidate()
        base_draft = best_cand.text if (best_cand is not None and best_cand.text.strip()) else self.current_draft
        user_msg = self.prompts.render(
            "actions.exploit.general" if is_general_chat else "actions.exploit.task",
            task_prompt=self.task_prompt,
            current_draft=base_draft,
            format_hint=self._format_hint(),
        )
        self.draft_status, self.last_inspection = 0.0, ""
        return self._generate_and_measure(user_msg, temperature=spec.temperature, update_draft=True, repetition_penalty=1.05, action_label="EXPLOIT")

    def evaluate_final_draft_for_learning(self) -> Optional[float]:
        """Run a fast System-1 JEV evaluation on the final draft if INSPECT didn't run on it."""
        if self.jev is None or not self.jev.active or not self.current_draft.strip():
            return None
        ws_ok, ws_rep = self.workspace.verify_project() if self.workspace is not None else (None, "")
        web_ev = self.browser.evidence_summary() if self.browser is not None else ""
        self.jev.evaluate_draft(
            self.task_prompt, self.current_draft, web_evidence=web_ev, workspace_report=ws_rep,
            hit_token_limit=self.current_draft_truncated, workspace_tests_ok=ws_ok,
        )
        return self.jev.last_composite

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

    def _build_obs(self, ent: float, surp: float, margin: float, rep_ratio: float, verifier_signal: float, is_ext: bool, has_cand: bool, last_hidden: np.ndarray) -> Tuple[np.ndarray, bool, bool, bool]:
        norm = float(np.linalg.norm(last_hidden))
        h_cur = (last_hidden / norm) if norm > 1e-9 else np.zeros_like(last_hidden)
        neural_drift = float(1.0 - np.dot(h_cur, self._h_prev)) if self._h_prev is not None else 0.0
        prompt_align = float(np.dot(h_cur, self._h_prompt)) if self._h_prompt is not None else 0.0
        if self._h_mean is None:
            h_centered = h_cur
            self._h_mean = h_cur.copy()
            self._h_count = 1
        else:
            h_centered = h_cur - self._h_mean
            self._h_count += 1
            self._h_mean += (h_cur - self._h_mean) / float(self._h_count)
        sem = np.tanh(self.proj @ h_centered * math.sqrt(len(h_centered)) * 0.35)
        self._h_prev = h_cur.copy()

        has_web = bool(self.browser is not None and len(self.browser.evidence_log) > 0)
        has_ws = bool(self.workspace is not None and self.workspace.active_project is not None and len(self.workspace.list_tree()) > 0)
        has_mem = bool(self.hindsight is not None and len(self.hindsight.evidence_log) > 0)
        jev_comp = float(self.jev.last_composite) if (self.jev is not None and self.jev.last_composite is not None) else 0.0

        telemetry = np.array([
            math.tanh(ent / 2.0), math.tanh(surp / 2.0), margin, rep_ratio,
            verifier_signal, self.draft_status, 1.0 if is_ext else 0.0, min(1.0, self.step_count / 6.0),
            1.0 if has_web else 0.0, 1.0 if has_ws else 0.0, 1.0 if has_mem else 0.0,
            1.0 if has_cand else 0.0, jev_comp, math.tanh(neural_drift), prompt_align, self._last_prior_entropy,
        ], dtype=np.float64)

        dims = self.prompts.jev_dimensions()
        raw_jev = [
            (2.0 * float(self.jev.last_scores[k]) - 1.0) if (self.jev is not None and k in self.jev.last_scores) else 0.0
            for k, _, _ in dims
        ]
        if len(raw_jev) < self.JEV_DIM:
            raw_jev.extend([0.0] * (self.JEV_DIM - len(raw_jev)))
        jev_vec = np.array(raw_jev[:self.JEV_DIM], dtype=np.float64)
        return np.concatenate([telemetry, jev_vec, sem]), has_web, has_ws, has_mem

    def _find_final_norm_module(self) -> Optional[Any]:
        candidates = [
            getattr(getattr(self.model, "model", None), "norm", None),
            getattr(getattr(getattr(self.model, "model", None), "language_model", None), "norm", None),
            getattr(getattr(getattr(self.model, "language_model", None), "model", None), "norm", None),
            getattr(getattr(self.model, "language_model", None), "norm", None),
            getattr(getattr(self.model, "transformer", None), "ln_f", None),
            getattr(getattr(self.model, "gpt_neox", None), "final_layer_norm", None),
            getattr(self.model, "norm", None),
        ]
        for mod in candidates:
            if mod is not None and hasattr(mod, "register_forward_hook"):
                return mod
        return None

    def _prefill_measure(self, user_content: str, verifier_signal: float, text: str, is_ext: bool = True) -> StepOutcome:
        inputs = self.tokenizer([self._build_chat_prompt(user_content)], return_tensors="pt").to(self.device)
        captured_hidden: List[Any] = []

        def _cap_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured_hidden.clear()
            captured_hidden.append(h[:, -1, :].detach().float().cpu())

        hook_handle = self._final_norm.register_forward_hook(_cap_hook)
        try:
            with self.torch.inference_mode():
                out = self.model(**inputs)
        finally:
            hook_handle.remove()
        if not captured_hidden:
            raise RuntimeError("Final norm hook failed to capture hidden state during prefill.")
        prefill_ent, _, prefill_margin = self._raw_logit_metrics((out.logits[:, -1, :],))
        last_hidden = captured_hidden[0][0].numpy()
        has_cand = self._has_candidate(self.current_draft)
        if self.step_count == 0 and not has_cand:
            obs_ent, obs_surp, obs_margin = prefill_ent, prefill_ent, prefill_margin
        else:
            obs_ent, obs_surp, obs_margin = self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin
        jev_comp = float(self.jev.last_composite) if (self.jev is not None and self.jev.last_composite is not None) else 0.0
        obs, has_web, has_ws, has_mem = self._build_obs(obs_ent, obs_surp, obs_margin, self.last_rep_ratio, verifier_signal, is_ext, has_cand, last_hidden)
        norm_h = float(np.linalg.norm(last_hidden))
        h_unit = (last_hidden / norm_h) if norm_h > 1e-9 else np.zeros_like(last_hidden)
        return StepOutcome(
            obs, obs_ent, obs_surp, obs_margin, verifier_signal,
            self.draft_status, self.last_rep_ratio, is_ext, has_cand, text, has_web_evidence=has_web, has_workspace=has_ws,
            has_memory_evidence=has_mem, jev_composite=jev_comp,
            meta={"prefill_ent": prefill_ent, "prefill_margin": prefill_margin, "hit_token_limit": False, "hidden_state": h_unit},
        )

    def _generate_and_measure(
        self, user_content: str, temperature: float, update_draft: bool = True,
        max_tokens_override: Optional[int] = None, repetition_penalty: float = 1.0,
        top_p: float = 0.92, action_label: str = "gen",
        assistant_prefix: str = "", system_override: Optional[str] = None,
    ) -> StepOutcome:
        if system_override is not None:
            msgs = [{"role": "system", "content": system_override}, {"role": "user", "content": user_content}]
            prompt_str = self._format_chat_messages(msgs, fallback_suffix="Response:")
        else:
            prompt_str = self._build_chat_prompt(user_content)
        if assistant_prefix:
            prompt_str += assistant_prefix
        inputs = self.tokenizer([prompt_str], return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]
        max_tok = max_tokens_override or self.max_new_tokens
        do_sample = temperature > 0.15

        torch = self.torch
        BaseProc = self._LogitsProcessor

        class _StreamingLogitMetricsProcessor(BaseProc):
            def __init__(self_proc) -> None:
                self_proc.ent_sum: Optional[Any] = None
                self_proc.surp_sum: Optional[Any] = None
                self_proc.margin_sum: Optional[Any] = None
                self_proc.n_steps: int = 0
                self_proc.n_surps: int = 0
                self_proc._prev_log_probs: Optional[Any] = None

            def __call__(self_proc, input_ids: Any, scores: Any) -> Any:
                if self_proc._prev_log_probs is not None:
                    s_val = -self_proc._prev_log_probs[input_ids[0, -1]]
                    self_proc.surp_sum = s_val if self_proc.surp_sum is None else (self_proc.surp_sum + s_val)
                    self_proc.n_surps += 1
                clean = torch.nan_to_num(scores[0].float(), nan=-1e4, posinf=1e4, neginf=-1e4)
                lp = torch.log_softmax(clean, dim=-1)
                probs = torch.exp(lp)
                e_val = -torch.sum(probs * lp)
                k = min(2, probs.shape[-1])
                if k == 2:
                    top2 = torch.topk(probs, k=2, dim=-1).values
                    m_val = top2[0] - top2[1]
                else:
                    m_val = torch.ones((), dtype=lp.dtype, device=lp.device)
                self_proc.ent_sum = e_val if self_proc.ent_sum is None else (self_proc.ent_sum + e_val)
                self_proc.margin_sum = m_val if self_proc.margin_sum is None else (self_proc.margin_sum + m_val)
                self_proc.n_steps += 1
                self_proc._prev_log_probs = lp.detach()
                return scores

            def finalize(self_proc, last_tok_id: Optional[int]) -> Tuple[float, float, float]:
                if self_proc._prev_log_probs is not None and last_tok_id is not None and last_tok_id >= 0:
                    s_val = -self_proc._prev_log_probs[last_tok_id]
                    self_proc.surp_sum = s_val if self_proc.surp_sum is None else (self_proc.surp_sum + s_val)
                    self_proc.n_surps += 1
                self_proc._prev_log_probs = None
                m_ent = float((self_proc.ent_sum / self_proc.n_steps).item()) if (self_proc.n_steps > 0 and self_proc.ent_sum is not None) else 0.0
                m_surp = float((self_proc.surp_sum / self_proc.n_surps).item()) if (self_proc.n_surps > 0 and self_proc.surp_sum is not None) else 0.0
                m_mar = float((self_proc.margin_sum / self_proc.n_steps).item()) if (self_proc.n_steps > 0 and self_proc.margin_sum is not None) else 1.0
                return m_ent, m_surp, m_mar

        logit_proc = _StreamingLogitMetricsProcessor()
        hidden_state_acc: Dict[str, Any] = {"sum": None, "count": 0}

        def _pool_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            vec = h[0, -1, :].detach().float()
            if hidden_state_acc["sum"] is None:
                hidden_state_acc["sum"] = vec.clone()
            else:
                hidden_state_acc["sum"] += vec
            hidden_state_acc["count"] += 1

        hook_handle = self._final_norm.register_forward_hook(_pool_hook)

        gen_kwargs: Dict[str, Any] = {
            **inputs, "max_new_tokens": max_tok, "do_sample": do_sample,
            "logits_processor": self._LogitsProcessorList([logit_proc]),
            "return_dict_in_generate": True,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-4)
            gen_kwargs["top_p"] = top_p
        if repetition_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty

        try:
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
        finally:
            hook_handle.remove()

        new_ids = gen.sequences[0, input_len:]
        last_tok = int(new_ids[-1].item()) if len(new_ids) > 0 else -1
        hit_limit = (len(new_ids) >= max_tok) and (last_tok not in self.eos_ids)
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        text = f"{assistant_prefix}{raw_text}".strip() if assistant_prefix else raw_text

        mean_ent, mean_surp, mean_margin = logit_proc.finalize(last_tok if len(new_ids) > 0 else None)
        if hidden_state_acc["sum"] is None or hidden_state_acc["count"] <= 0:
            raise RuntimeError("Final norm hook failed to capture hidden state during generation.")
        last_hidden = (hidden_state_acc["sum"] / float(hidden_state_acc["count"])).cpu().numpy()

        rep_ratio = self.last_rep_ratio
        if update_draft:
            self.prev_draft, self.current_draft, self.current_draft_truncated = self.current_draft, text, hit_limit
            rep_ratio = ngram_repetition_ratio(self.prev_draft, self.current_draft) if self.prev_draft else 0.0
            self.last_rep_ratio = rep_ratio
            self._register_candidate(text, self.step_count, action_label, hit_limit, mean_ent, mean_margin)

        self.last_gen_entropy, self.last_gen_surprisal, self.last_gen_margin = mean_ent, mean_surp, mean_margin
        has_cand = self._has_candidate(self.current_draft)
        jev_comp = float(self.jev.last_composite) if (self.jev is not None and self.jev.last_composite is not None) else 0.0
        obs, has_web, has_ws, has_mem = self._build_obs(mean_ent, mean_surp, mean_margin, rep_ratio, 0.0, False, has_cand, last_hidden)
        norm_h = float(np.linalg.norm(last_hidden))
        h_unit = (last_hidden / norm_h) if norm_h > 1e-9 else np.zeros_like(last_hidden)
        return StepOutcome(obs, mean_ent, mean_surp, mean_margin, 0.0, self.draft_status, rep_ratio, False, has_cand, text, has_web_evidence=has_web, has_workspace=has_ws, has_memory_evidence=has_mem, jev_composite=jev_comp, meta={"hit_token_limit": hit_limit, "num_tokens": int(len(new_ids)), "hidden_state": h_unit})
