from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from action import ActionType, ACTION_SPECS
from agent import ActiveInferenceAgent, StepStartInfo, StepTrace
from backends import StepOutcome, TransformersLLMBackend


class Ansi:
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


class StreamBox:
    """Streams token chunks live inside a `  │ ` block."""
    def __init__(self, ui: Ansi, bar_color: str = "dim") -> None:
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


class ProgressLine:
    """Compact live single-line status indicator when /thoughts is OFF."""
    def __init__(self, ui: Ansi, label: str) -> None:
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


def quoted_block(text: str, ui: Ansi, bar_color: str = "dim") -> str:
    bar = getattr(ui, bar_color)("│")
    cleaned = text.strip()
    return f"  {bar} {ui.dim('(empty)')}" if not cleaned else "\n".join(f"  {bar} {line}" for line in cleaned.splitlines())


def format_mcts_rationale(info: StepStartInfo, epistemic_mode: str) -> str:
    reasons: List[str] = []
    st = info.mcts_stats.get(info.action, {})
    if info.action == ActionType.STOP:
        reasons.append("draft passed verification -> commit" if info.draft_status > 0.5 else ("stopping despite failed draft" if info.draft_status < -0.5 else ("missing candidate -> finalize" if not info.has_candidate else "committing current candidate")))
    elif info.action == ActionType.INSPECT:
        reasons.append("unchecked draft -> 12-D JEV + workspace check" if (abs(info.draft_status) <= 0.1 and info.has_candidate) else "re-inspecting draft")
    elif info.action == ActionType.BROWSE:
        reasons.append("grounding facts via real headless browser")
    elif info.action == ActionType.WORKSPACE:
        reasons.append("interacting with Docker/sandboxed project workspace")
    elif info.action == ActionType.MEMORY:
        reasons.append("exploring/updating Hindsight long-term memory via MCP")
    elif info.action in (ActionType.EXPLORE, ActionType.CHALLENGE):
        if info.draft_status < -0.5:
            reasons.append("draft failed verification -> repair/fork")
        elif info.draft_status < -0.1:
            reasons.append("draft uncertain -> challenge weakest JEV dimensions")
        if info.rep_ratio > 0.50:
            reasons.append(f"high repetition ({info.rep_ratio:.2f}) -> escape loop")
    elif info.action == ActionType.EXPLOIT:
        reasons.append("low-temperature refinement of current draft")

    if ACTION_SPECS[info.action].epistemic:
        if epistemic_mode == "ig":
            reasons.append(f"epistemic IG (IG_th={info.ig_theta:.2f}, IG_s={info.ig_state:.2f})")
        elif epistemic_mode == "rls_scale":
            reasons.append(f"RLS uncertainty (scale={info.rls_scale:.2f})")
    if st.get("scm_ready"):
        reasons.append(f"Pearl do={st.get('do_exp', 0.0):+.2f} (story={st.get('story', 'UNRESOLVED')}, bonus={st.get('causal_bonus', 0.0):+.2f})")
    elif st:
        reasons.append(f"Pearl SCM inactive ({st.get('scm_reason', 'n/a')})")
    if st.get("cf_mass", 0.0) > 0.0:
        reasons.append(f"CF prior mass={st['cf_mass']:.2f}")
    return "; ".join(reasons)


def print_step_start(info: StepStartInfo, epistemic_mode: str, ui: Ansi, will_stream: bool) -> None:
    rls_str = f"{info.rls_val:+.2f}±{info.rls_scale:.2f}" if info.rls_ready else f"unready (scale={info.rls_scale:.2f})"
    d_str = (
        ui.green(f"{info.draft_status:+.1f}") if info.draft_status > 0.5
        else (ui.red(f"{info.draft_status:+.1f}") if info.draft_status < -0.5
              else (ui.yellow(f"{info.draft_status:+.2f}") if info.draft_status < -0.1
                    else ui.dim(f"{info.draft_status:+.1f}")))
    )
    mass_str = ""
    if info.policy_mass < 0.999:
        m_txt = f" │ P_mass={info.policy_mass:.2f}"
        mass_str = ui.yellow(m_txt) if info.policy_mass < 0.10 else ui.dim(m_txt)
    print(f"\n{ui.cyan(f'┌─ [Step {info.step}]')} " + ui.dim(f"recon={info.recon_err:.2f} tempE={info.temporal_err:.2f} genE={info.gen_energy:.2f} pace={info.alpha:.3f} rep={info.rep_ratio:.2f}") + f" {ui.dim('draft=')}{d_str} " + ui.dim(f"│ RLS={rls_str}") + mass_str, flush=True)
    if info.mcts_stats:
        print(f"  {ui.dim('MCTS Rollouts:')}", flush=True)
        for a, st in info.mcts_stats.items():
            scm_tag = ui.green("OK(ridge)" if st["scm_reason"] == "ok_ridge" else "OK") if st["scm_ready"] else ui.dim(f"--:{st['scm_reason']}")
            line = f"{ACTION_SPECS[a].name:<9} P={st.get('prior', 0.0):.2f} N={st['visits']:>2} cf={st['cf_mass']:.2f} Q={st['mean']:+.2f} do={st['do_exp']:+.2f} c={st['causal_bonus']:+.2f} IG={st['ig_theta']:.2f}/{st['ig_state']:.2f} story={st['story']:<10} scm={scm_tag}"
            if a == info.action:
                print(f"  {ui.green('▸')} {ui.bold(line)}  {ui.bold(ui.green(f'◀ CHOSEN (π={info.propensity:.2f}, T={info.temperature:.2f})'))}", flush=True)
            else:
                print(f"    {ui.dim(line)}", flush=True)
    print(f"  {ui.dim('Why:')} {format_mcts_rationale(info, epistemic_mode)}", flush=True)
    act_name = ACTION_SPECS[info.action].name
    if info.action == ActionType.STOP:
        if info.has_candidate:
            print(f"  {ui.green('Output [STOP]:')} Committed current draft.", flush=True)
        else:
            print(f"  {ui.green('Output [STOP]:')}{' (streaming)' if will_stream else ''}", flush=True)
    else:
        lbl_color = ui.magenta if info.action in (ActionType.BROWSE, ActionType.WORKSPACE, ActionType.MEMORY) else (ui.yellow if info.action in (ActionType.EXPLORE, ActionType.CHALLENGE) else ui.blue)
        tag = " (streaming...)" if will_stream and info.action in (ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE) else ""
        print(f"  {lbl_color(f'Output [{act_name}]:')}{ui.dim(tag)}", flush=True)


def print_step_finish(trace: StepTrace, ui: Ansi, was_streamed: bool) -> None:
    if not was_streamed and not (trace.action == ActionType.STOP and trace.has_candidate):
        bar_c = "green" if trace.action == ActionType.STOP else "dim"
        print(quoted_block(trace.action_output, ui, bar_c), flush=True)
    if trace.critique:
        print(f"  {ui.magenta('Surgical Critique:')}", flush=True)
        print(quoted_block(trace.critique, ui, "magenta"), flush=True)
    if trace.restored_best:
        print(f"  {ui.green('Restored best candidate:')} {trace.restored_best}", flush=True)
    if trace.hit_token_limit:
        print(f"  {ui.yellow('[TRUNCATED at max_tokens]')}", flush=True)
    if trace.auto_stop_text:
        if trace.auto_stop_text != trace.action_output:
            print(f"  {ui.yellow('Auto-STOP (max steps reached):')}", flush=True)
            print(quoted_block(trace.auto_stop_text, ui, "yellow"), flush=True)
        else:
            print(f"  {ui.yellow('Auto-STOP (max steps reached):')} Committed updated draft.", flush=True)
    de_str = ui.green(f"{trace.delta_e:+.2f}") if trace.delta_e >= 0 else ui.yellow(f"{trace.delta_e:+.2f}")
    post_d = (
        ui.green("PASS (+1.0)") if trace.post_draft_status > 0.5
        else (ui.red("FAIL (-1.0)") if trace.post_draft_status < -0.5
              else (ui.yellow(f"UNCERTAIN ({trace.post_draft_status:+.2f})") if trace.post_draft_status < -0.1
                    else ui.dim("UNCHECKED (0.0)")))
    )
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


def print_framed_response(ui: Ansi, turn_label: str, elapsed: float, acts: str, text: str) -> None:
    top = f"╔══ [BEGIN RESPONSE | {turn_label} | {elapsed:.1f}s] ════════════════════════════════════"
    bot = f"╚══ [END RESPONSE | {turn_label}] ═══════════════════════════════════════════════"
    print(f"\n{ui.bold(ui.green(top))}", flush=True)
    print(ui.dim(f"  Trajectory: [init] → {acts}"), flush=True)
    print(ui.dim("─" * 74), flush=True)
    print(text, flush=True)
    print(ui.bold(ui.green(bot)), flush=True)


def print_chat_help(ui: Ansi) -> None:
    print(ui.dim(
        "\nChat commands:\n"
        "  /help             Show commands\n"
        "  /new | /clear     Clear conversation history, browser log & pending turn\n"
        "  /thoughts         Toggle live thought process\n"
        "  /stream           Toggle live token-by-token streaming\n"
        "  /trace            Toggle compact telemetry table\n"
        "  /files            List active sandboxed project files\n"
        "  /web              Show current browser URL & grounded snippets\n"
        "  /memory           Show Hindsight MCP status & cached memory context\n"
        "  /learn            Toggle delayed JEV+user online learning\n"
        "  /good | /bad      Grade last turn (+1.0 / -1.0) immediately\n"
        "  /rate <value>     Grade last turn in [-1.0, +1.0]\n"
        "  /save [path]      Save controller checkpoint\n"
        "  /wsp [subcmd]     Inspect Wake-Sleep WSP kernel (status|dossiers|history|rollback)\n"
        "  /sleep            Run Sleep-phase beta attribution over pending failure dossiers\n"
        "  /reload-prompts   Hot-reload prompts.yml without restarting the model\n"
        "  /max-steps <N>    Set max cognitive steps per turn\n"
        "  /quit | /exit     Exit (closes browser & auto-saves if --save set)"
    ))


def run_episode_with_streaming(
    agent: ActiveInferenceAgent, backend: TransformersLLMBackend, prompt: str,
    chat_mode: bool, learn: bool, defer_learning: bool,
    show_thoughts: bool, stream_enabled: bool, turn_label: str, ui: Ansi,
) -> Tuple[bool, float, List[StepTrace]]:
    active_ep = agent.mcts.epistemic_mode
    prog_box: Dict[str, Optional[ProgressLine]] = {"p": None}
    stream_box: Dict[str, Optional[StreamBox]] = {"b": None}

    if not chat_mode:
        if show_thoughts:
            print(f"\n{ui.cyan('┌─ [Initial Draft]')}" + (ui.dim(" (streaming...)") if stream_enabled else ""), flush=True)
            if stream_enabled:
                sb = StreamBox(ui, "dim")
                stream_box["b"] = sb
                backend.stream_cb = sb.write
        elif stream_enabled:
            pl = ProgressLine(ui, f"{turn_label} | Initial Draft")
            prog_box["p"] = pl
            backend.stream_cb = pl.write
        else:
            print(ui.dim(f"  · {turn_label}: generating initial draft..."), flush=True)
    else:
        print(ui.dim(f"  · {turn_label}: preparing context & Step 0 policy..."), flush=True)

    try:
        init = backend.reset_episode(prompt, chat_mode=chat_mode)
    finally:
        backend.stream_cb = None
        if stream_box["b"] is not None:
            if stream_box["b"].chars > 0:
                stream_box["b"].finish()
            stream_box["b"] = None
        if prog_box["p"] is not None:
            prog_box["p"].clear()
            prog_box["p"] = None

    def _on_init(o: StepOutcome, recon: float, gen_e: float, alpha: float) -> None:
        if not show_thoughts:
            return
        if o.meta.get("unified_start"):
            meta = ui.dim(f"recon={recon:.2f}  genE={gen_e:.2f}  pace={alpha:.3f}")
            print(f"\n  {ui.cyan('[Context Ready]')}  {meta}", flush=True)
            return
        if not stream_enabled:
            print(quoted_block(o.text, ui), flush=True)
        trunc = f" {ui.yellow('[TRUNCATED]')}" if o.meta.get("hit_token_limit") else ""
        meta = ui.dim(f"H={o.llm_entropy:.2f}  S={o.llm_surprisal:.2f}  margin={o.logit_margin:.2f} │ recon={recon:.2f}  genE={gen_e:.2f}  pace={alpha:.3f}")
        print(f"  {ui.dim('└─ [/Initial Draft]')}{trunc}  {meta}", flush=True)

    def _on_step_start(info: StepStartInfo) -> None:
        will_gen = info.action in (ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE) or (info.action == ActionType.STOP and not info.has_candidate)
        if show_thoughts:
            print_step_start(info, active_ep, ui, will_stream=(stream_enabled and will_gen))
            if stream_enabled and will_gen:
                sb = StreamBox(ui, "green" if info.action == ActionType.STOP else "dim")
                stream_box["b"] = sb
                backend.stream_cb = sb.write
        elif stream_enabled:
            act_n = ACTION_SPECS[info.action].name
            pl = ProgressLine(ui, f"{turn_label} | Step {info.step}: {act_n}")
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
