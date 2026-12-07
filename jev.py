from typing import List, Tuple, Set, Dict, Any, Optional
import json
import re
import urllib.request
import numpy as np

from prompts import PromptStore, get_default_prompts


EVAL_DIMENSIONS: List[Tuple[str, str, str]] = get_default_prompts().jev_dimensions()
CORE_EVAL_KEYS: Set[str] = get_default_prompts().jev_core_keys(deep=True)
CONCISE_CORE_KEYS: Set[str] = get_default_prompts().jev_core_keys(deep=False)


def _escape_control_chars_in_json_strings(text: str) -> str:
    """Escape raw newlines/tabs inside double-quoted JSON string literals."""
    out: List[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            continue
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
        elif ch == '"':
            out.append(ch)
            in_str = False
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return "".join(out)


def _extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fence_match.group(1), cleaned] if fence_match else [cleaned]
    dec = json.JSONDecoder()
    for cand in candidates:
        for variant in (cand, _escape_control_chars_in_json_strings(cand)):
            for m in re.finditer(r"\{", variant):
                try:
                    obj, _ = dec.raw_decode(variant[m.start():])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue
    return None


def _prepare_draft_for_jev(draft: str, max_chars: int) -> str:
    """Preserve head, middle, and conclusion so System-1 JEV never misses the ending."""
    if len(draft) <= max_chars or max_chars < 400:
        return draft
    sep_mid = "\n\n[... middle excerpt ...]\n\n"
    sep_end = "\n\n[... conclusion ...]\n\n"
    budget = max_chars - len(sep_mid) - len(sep_end)
    head_len = int(budget * 0.45)
    mid_len = int(budget * 0.20)
    tail_len = budget - head_len - mid_len
    mid_start = max(head_len, (len(draft) - mid_len) // 2)
    return (
        draft[:head_len].rstrip()
        + sep_mid
        + draft[mid_start:mid_start + mid_len].strip()
        + sep_end
        + draft[-tail_len:].lstrip()
    )


class LocalJevEvaluator:
    def __init__(
        self, backend: str = "auto", model_name: Optional[str] = None,
        url: Optional[str] = None, device: Optional[str] = None,
        prompts: Optional[PromptStore] = None,
    ) -> None:
        self.prompts = prompts or get_default_prompts()
        self.requested_backend, self.model_name = backend, model_name or ""
        self.url = url.rstrip("/") if url else None
        self.backend, self._bev_model, self._laya_model = "none", None, None
        self.max_state_chars: int = 6000
        self.last_composite: Optional[float] = None
        self.prev_composite: Optional[float] = None
        self.best_composite: Optional[float] = None
        self.last_delta: Optional[float] = None
        self.last_min_core: Optional[float] = None
        self.last_scores: Dict[str, float] = {}
        self.last_depth_expected: bool = True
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
                max_len = int(getattr(self._bev_model, "max_len", 1024))
                self.max_state_chars = max(4000, min(14000, int(max_len * 3.4)))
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

    def reset_episode_state(self) -> None:
        self.last_composite = None
        self.prev_composite = None
        self.best_composite = None
        self.last_delta = None
        self.last_min_core = None
        self.last_scores = {}
        self.last_depth_expected = True

    def decide(self, state: Any, questions: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        if self.backend in ("bev", "bev-pro"):
            res = self._bev_model.decide(state_str[:self.max_state_chars], questions)  # type: ignore[union-attr]
            return res["answers"] if (isinstance(res, dict) and isinstance(res.get("answers"), dict)) else res
        if self.backend == "laya":
            res = self._laya_model.predict(state_str[:self.max_state_chars], questions)  # type: ignore[union-attr]
            return res["answers"] if (isinstance(res, dict) and isinstance(res.get("answers"), dict)) else res
        if self.backend == "http":
            payload = json.dumps({"model": self.model_name, "state": state_str[:self.max_state_chars], "questions": questions}).encode("utf-8")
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
            self.prev_composite = self.last_composite
            self.last_composite = 0.0
            self.last_delta = (0.0 - self.prev_composite) if self.prev_composite is not None else None
            self.last_min_core = 0.0
            return -1.0, -1.0, "FAIL [Truncation]: Draft hit max_tokens and ended incomplete.", 1.0
        if workspace_tests_ok is False:
            self.prev_composite = self.last_composite
            self.last_composite = 0.15
            self.last_delta = (0.15 - self.prev_composite) if self.prev_composite is not None else None
            self.last_min_core = 0.0
            return -1.0, -1.0, f"FAIL [Workspace Tests]:\n{workspace_report[:600]}", 1.0
        draft_budget = max(1800, int(self.max_state_chars * 0.65))
        prepared_draft = _prepare_draft_for_jev(draft, draft_budget)
        parts = [f"USER PROMPT:\n{prompt[:1100]}", f"ASSISTANT DRAFT:\n{prepared_draft}"]
        if web_evidence:
            parts.append(f"GROUNDED WEB EVIDENCE:\n{web_evidence[:1000]}")
        if workspace_report:
            parts.append(f"WORKSPACE VERIFICATION:\n{workspace_report[:600]}")
        dims = self.prompts.jev_dimensions()
        questions: Dict[str, Dict[str, Any]] = {k: {"type": "noul", "instructions": q} for k, _, q in dims}
        questions["depth_expected"] = {"type": "noul", "instructions": self.prompts.get("jev.depth_expected_question")}
        if web_evidence:
            questions["grounded"] = {"type": "noul", "instructions": self.prompts.get("jev.grounded_question")}
        ans = self.decide("\n\n".join(parts), questions)
        scores = {k: float(ans[k].get("noul", 0.5)) for k, _, _ in dims}
        depth_expected = float(ans["depth_expected"].get("noul", 0.5)) >= 0.5
        p_grd = float(ans["grounded"].get("noul", 1.0)) if "grounded" in ans else 1.0
        active_core_keys = self.prompts.jev_core_keys(deep=depth_expected)
        core_vals = [scores[k] for k in active_core_keys] + ([p_grd] if "grounded" in ans else [])
        depth_vals = [scores[k] for k, _, _ in dims if k not in active_core_keys]
        core_mean, depth_mean = float(np.mean(core_vals)), float(np.mean(depth_vals))
        composite = (0.55 * core_mean + 0.45 * depth_mean) if depth_expected else (0.85 * core_mean + 0.15 * depth_mean)
        min_core = min(core_vals)
        self.prev_composite = self.last_composite
        self.last_composite = composite
        self.last_delta = (composite - self.prev_composite) if self.prev_composite is not None else None
        self.best_composite = composite if self.best_composite is None else max(self.best_composite, composite)
        self.last_min_core = min_core
        self.last_scores = dict(scores)
        self.last_depth_expected = depth_expected

        def _bar(p: float) -> str:
            f = int(round(max(0.0, min(1.0, p)) * 8))
            return "█" * f + "░" * (8 - f)

        lines = [f"  {lbl:<24} [{_bar(scores[k])}] {scores[k]:.2f}" + (" (core)" if k in active_core_keys else "") for k, lbl, _ in dims]
        if "grounded" in ans:
            lines.append(f"  {'Web Grounding':<24} [{_bar(p_grd)}] {p_grd:.2f} (core)")
        ranked = sorted(dims, key=lambda it: scores[it[0]])
        weakest = ", ".join(f"{lbl}={scores[k]:.2f} ({q})" for k, lbl, q in ranked[:2])
        delta_tag = f" Δ={self.last_delta:+.2f}" if self.last_delta is not None else ""
        hdr = f"[JEV/{self.backend}:{self.model_name} | mode={'deep' if depth_expected else 'concise'} core={core_mean:.2f} depth={depth_mean:.2f} total={composite:.2f}{delta_tag}]"
        report = f"{hdr}\n" + "\n".join(lines) + f"\n  Weakest: {weakest}"
        conf = max(composite, 1.0 - min_core)
        if workspace_tests_ok is True and min_core >= 0.55:
            return 1.0, 1.0, f"PASS {report}\n  Workspace checks PASSED", conf
        if depth_expected:
            if min_core >= 0.48 and composite >= 0.66:
                return 1.0, 1.0, f"PASS {report}", conf
        else:
            if min_core >= 0.48 and composite >= 0.56:
                return 1.0, 1.0, f"PASS {report}", conf
        if min_core <= 0.28 or composite <= 0.44:
            return -1.0, -1.0, f"FAIL {report}", conf
        # Return non-zero draft_status (-0.35) so MCTS knows this draft was ALREADY inspected
        # (avoiding redundant back-to-back INSPECT calls) and routes toward CHALLENGE.
        return -0.2, -0.35, f"UNCERTAIN {report}", conf

    def grade_user_followup(
        self, prev_prompt: str, prev_answer: str, user_followup: str, hit_token_limit: bool, final_draft_status: float
    ) -> Tuple[Optional[float], str, str]:
        state_str = f"PREVIOUS USER PROMPT:\n{prev_prompt[:500]}\n\nASSISTANT REPLY:\n{prev_answer[:1200]}\n\nUSER FOLLOW-UP:\n{user_followup[:500]}"
        followup_cfg = self.prompts.get("jev.followup_reaction", {})
        ans = self.decide(state_str, {
            "reaction": {
                "type": "choice",
                "instructions": str(followup_cfg.get("instructions", "Classify the user's reaction to the assistant's previous reply.")),
                "criteria": dict(followup_cfg.get("criteria", {})),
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
