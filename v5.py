#!/usr/bin/env python3
"""
Judea Pearl Driven MCTS + Predictive Coding Metacognitive Controller (v5 - Modular).

Modules:
  - action.py    : ActionType, ActionSpec, ACTION_SPECS, action vector encoding
  - resonance.py : ResonanceManifold predictive coding belief state + precision + state IG
  - rls.py       : Square-root Bayesian linear value head + exact parameter IG_theta
  - pace.py      : Exceedance-quantile adaptive learning pace controller
  - causal.py    : Pearl Causal Stack (CausalDAG, NonLinearSCM, PearlCausalEngine, CounterfactualEstimator)
  - jev.py       : LocalJevEvaluator (non-generative System-1 12-D JEV evaluation)
  - tools.py     : PlaywrightBrowserTool (BROWSE) & ProjectWorkspaceTool (WORKSPACE)
  - tasks.py     : Verifiable HF train/test task suites & code/numeric extractors
  - backends.py  : SimulatedTrapLLM & TransformersLLMBackend
  - mcts.py      : MCTSNode & CausalMCTS (with cached-SCM counterfactual backprop)
  - agent.py     : ActiveInferenceAgent, traces, delayed learning & baseline policies
  - ui.py        : Console ANSI renderer, live streaming thought boxes & telemetry tables

Example (MacBook Pro M4 Max 128GB):
  pip install bev-decisions playwright && playwright install chromium
  python v5.py --mode hf-chat --model google/gemma-4-12B-it --jev-backend bev --learn --save gemma_chat.pkl
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import List, Optional, Tuple

import numpy as np

from action import ActionType, ACTION_SPECS
from agent import ActiveInferenceAgent, run_fixed_policy_episode
from backends import SimulatedTrapLLM, TransformersLLMBackend
from causal import PearlCausalEngine
from hindsight import HindsightMCPTool
from jev import LocalJevEvaluator
from prompts import PromptStore, get_default_prompts
from tasks import build_hf_test_tasks, build_hf_train_tasks
from tools import PlaywrightBrowserTool, ProjectWorkspaceTool
from wake_sleep import WakeSleepOrchestrator
from wsp_kernel import CausalCommitGate, WeightSpaceKernel
from wsp_mcp import WSPMCPServer, WSPMCPTool
from ui import (
    Ansi,
    print_chat_help,
    print_framed_response,
    print_trace,
    run_episode_with_streaming,
)


def run_ablation_suite(train_eps: int = 80, eval_eps: int = 100, inspect_cost: float = 0.16, inspect_fnr: float = 0.25, seed: int = 42) -> None:
    print(f"\n=== Controlled Ablation Suite (train={train_eps}, heldout_eval={eval_eps}, inspect_cost={inspect_cost:.2f}, inspect_fnr={inspect_fnr:.0%}) ===")
    base_train_env = SimulatedTrapLLM(seed=seed, trap_prob=0.60, inspect_fnr=inspect_fnr)
    heldout_tpl = base_train_env.clone_with_shifted_dynamics(seed=seed + 999, trap_prob=0.70, inspect_fnr=inspect_fnr, explore_escape=0.78, challenge_escape=0.68)
    print(f"{'Policy':<24} {'Overall':>8} {'Traps':>8} {'Easy':>8} {'Steps':>7} {'Inspects':>9} {'NetUtil':>9}")
    print("-" * 78)
    for pol in ("greedy", "fixed_temp", "challenge_only", "critique_regen", "inspect_first"):
        ev_env = heldout_tpl.clone_with_shifted_dynamics(seed=seed + 999, trap_prob=0.70, inspect_fnr=inspect_fnr, explore_escape=0.78, challenge_escape=0.68)
        wins = traps = t_wins = easy = e_wins = tot_steps = tot_insp = 0
        for _ in range(eval_eps):
            init = ev_env.reset_episode()
            solved, steps, insp = run_fixed_policy_episode(ev_env, init, pol, max_steps=6)
            wins, tot_steps, tot_insp = wins + int(solved), tot_steps + steps, tot_insp + insp
            if bool(init.meta["is_trap"]):
                traps, t_wins = traps + 1, t_wins + int(solved)
            else:
                easy, e_wins = easy + 1, e_wins + int(solved)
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
            if bool(init.meta["is_trap"]):
                traps, t_wins = traps + 1, t_wins + int(solved)
            else:
                easy, e_wins = easy + 1, e_wins + int(solved)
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
    if traps:
        print_trace("Sample Late DECEPTIVE TRAP Episode", traps[-1][2])
    if easy:
        print_trace("Sample Late EASY Episode", easy[-1][2])


def _compute_auroc(labels: List[bool], scores: List[float]) -> Optional[float]:
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def run_hf_train(model_name: str, passes: int, max_steps: int, max_tokens: int, epistemic_mode: str, seed: int, load_path: Optional[str], save_path: Optional[str], dtype: str = "auto") -> None:
    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype=dtype)
    tasks = build_hf_train_tasks()
    agent = ActiveInferenceAgent.load(load_path) if load_path else ActiveInferenceAgent(TransformersLLMBackend.OBS_DIM, max_steps=max_steps, epistemic_mode=epistemic_mode, seed=seed)
    backend.sync_projection(agent)
    rng = random.Random(seed)
    trap_labels: List[bool] = []
    recon_scores: List[float] = []
    ent_scores: List[float] = []
    for p in range(passes):
        order = list(tasks)
        rng.shuffle(order)
        for task in order:
            solved, ret, traces = agent.run_episode(backend, backend.reset_episode(task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn), learn=True)
            if traces:
                trap_labels.append(bool(task.is_trap))
                recon_scores.append(float(traces[0].recon_err))
                ent_scores.append(float(traces[0].llm_entropy))
            print(f"[train pass {p+1}/{passes}] {task.name:<20} trap={str(task.is_trap):<5} solved={str(solved):<5} ret={ret:+.2f} | {' -> '.join(ACTION_SPECS[t.action].name for t in traces)}", flush=True)
    auroc_rec = _compute_auroc(trap_labels, recon_scores)
    auroc_ent = _compute_auroc(trap_labels, ent_scores)
    if auroc_rec is not None and auroc_ent is not None:
        print(f"Trap AUROC (train): recon_err={auroc_rec:.3f} vs llm_entropy={auroc_ent:.3f}", flush=True)
    if save_path:
        backend.sync_to_agent(agent)
        agent.save(save_path)
        print(f"\nSaved checkpoint to {save_path} (episodes_seen={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})")


def run_hf_test(model_name: str, max_steps: int, max_tokens: int, policy: str, seed: int, load_path: Optional[str], dtype: str = "auto") -> None:
    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype=dtype)
    tasks = build_hf_test_tasks()
    agent = (ActiveInferenceAgent.load(load_path) if load_path else ActiveInferenceAgent(TransformersLLMBackend.OBS_DIM, max_steps=max_steps, epistemic_mode="ig", seed=seed)) if policy == "pearl_mcts" else None
    if agent is not None:
        backend.sync_projection(agent)
    wins = total_steps = 0
    trap_labels: List[bool] = []
    recon_scores: List[float] = []
    ent_scores: List[float] = []
    for task in tasks:
        init = backend.reset_episode(task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn)
        if policy == "pearl_mcts":
            assert agent is not None
            solved, _, traces = agent.run_episode(backend, init, learn=False)
            steps, acts = len(traces), " -> ".join(ACTION_SPECS[t.action].name for t in traces)
            if traces:
                trap_labels.append(bool(task.is_trap))
                recon_scores.append(float(traces[0].recon_err))
                ent_scores.append(float(traces[0].llm_entropy))
        else:
            solved, steps, _ = run_fixed_policy_episode(backend, init, policy, max_steps=max_steps)
            acts = policy
        wins, total_steps = wins + int(solved), total_steps + steps
        print(f"[held-out eval | {policy}] {task.name:<22} trap={str(task.is_trap):<5} solved={str(solved):<5} steps={steps} | {acts}", flush=True)
    print(f"\nHeld-Out Summary ({policy} on {model_name}): {wins}/{len(tasks)} ({wins/len(tasks):.1%}), avg_steps={total_steps/len(tasks):.2f}")
    auroc_rec = _compute_auroc(trap_labels, recon_scores)
    auroc_ent = _compute_auroc(trap_labels, ent_scores)
    if auroc_rec is not None and auroc_ent is not None:
        print(f"Trap AUROC (eval): recon_err={auroc_rec:.3f} vs llm_entropy={auroc_ent:.3f}", flush=True)


def _load_or_create_agent(args: argparse.Namespace, obs_dim: int, ui: Optional[Ansi] = None, inspect_cost: float = 0.05, step_cost: float = 0.05, proj_hidden_size: Optional[int] = None) -> Tuple[ActiveInferenceAgent, str]:
    use_probe = bool(getattr(args, "use_hidden_probe", False))
    ckpt_path = args.load or (args.save if (not getattr(args, "fresh", False) and args.save and os.path.isfile(args.save)) else None)
    if ckpt_path:
        try:
            loaded = ActiveInferenceAgent.load(ckpt_path)
            loaded_h = getattr(loaded, "proj_hidden_size", None)
            proj_ok = (proj_hidden_size is None) or (loaded_h is None) or (loaded_h == proj_hidden_size)
            if (
                getattr(loaded, "obs_dim", None) == obs_dim
                and getattr(loaded.pearl, "ROW_DIM", None) == PearlCausalEngine.ROW_DIM
                and getattr(loaded, "schema_version", 1) == ActiveInferenceAgent.SCHEMA_VERSION
                and proj_ok
            ):
                if use_probe:
                    loaded.use_hidden_probe = True
                label = f"checkpoint={ckpt_path}" if args.load else f"resumed={ckpt_path}"
                return loaded, label
            msg = f"  [Note: Ignoring incompatible checkpoint {ckpt_path} (dim/schema changed); starting fresh]"
            print(ui.yellow(msg) if ui else msg, flush=True)
        except Exception as exc:
            msg = f"  [Note: Could not load checkpoint {ckpt_path} ({type(exc).__name__}: {exc}); starting fresh]"
            print(ui.yellow(msg) if ui else msg, flush=True)
    return ActiveInferenceAgent(obs_dim, max_steps=args.max_steps, epistemic_mode=args.epistemic_mode, inspect_cost=inspect_cost, step_cost=step_cost, seed=args.seed, use_hidden_probe=use_probe), "fresh"


def _build_jev_and_tools(args: argparse.Namespace, prompts: PromptStore) -> Tuple[Optional[LocalJevEvaluator], Optional[PlaywrightBrowserTool], Optional[ProjectWorkspaceTool], Optional[HindsightMCPTool]]:
    jev = LocalJevEvaluator(args.jev_backend, args.jev_model, args.jev_url, prompts=prompts) if args.jev_backend != "none" else None
    browser = PlaywrightBrowserTool() if not args.no_tools else None
    workspace = (
        ProjectWorkspaceTool(
            args.workspace_root,
            allow_exec=not args.no_exec,
            use_docker=not args.no_docker,
            docker_image=args.docker_image,
        )
        if not args.no_tools else None
    )
    hindsight = (
        HindsightMCPTool(
            url=args.hindsight_url,
            bank_id=args.hindsight_bank,
            api_token=args.hindsight_token,
            prompts=prompts,
        )
        if not args.no_hindsight else None
    )
    return jev, browser, workspace, hindsight


def run_hf_single(args: argparse.Namespace) -> None:
    ui = Ansi(False if args.no_color else None)
    prompts = get_default_prompts(args.prompts)
    jev, browser, workspace, hindsight = _build_jev_and_tools(args, prompts)
    backend = TransformersLLMBackend(
        args.model, max_new_tokens=args.max_tokens, seed=args.seed,
        jev=jev, browser=browser, workspace=workspace, hindsight=hindsight,
        enable_tools=not args.no_tools, dtype=args.dtype, prompts=prompts,
    )
    try:
        agent, _ = _load_or_create_agent(args, TransformersLLMBackend.OBS_DIM, ui, inspect_cost=0.02, step_cost=0.06, proj_hidden_size=int(backend.proj.shape[1]))
        backend.sync_projection(agent)
        t0 = time.perf_counter()
        _, _, traces = run_episode_with_streaming(
            agent, backend, args.prompt, chat_mode=True, learn=(not args.eval_only), defer_learning=False,
            show_thoughts=args.thoughts, stream_enabled=(not args.no_stream), turn_label="Single Run", ui=ui,
        )
        elapsed = time.perf_counter() - t0
        if args.save and not args.eval_only:
            backend.sync_to_agent(agent)
            agent.save(args.save)
        print_trace(f"HuggingFace Run ({args.model})", traces)
        acts = " → ".join(ACTION_SPECS[t.action].name for t in traces) if traces else "(none)"
        print_framed_response(ui, "Single Run", elapsed, acts, backend.current_draft)
        if hindsight is not None:
            ret_res = hindsight.retain_turn(
                args.prompt, backend.current_draft, trajectory=acts,
                workspace_files=(workspace.touched_files if workspace else None),
                workspace_report=(workspace.last_report if workspace else ""),
                web_urls=(browser.visited_urls if browser else None),
            )
            if not ret_res.startswith("MEMORY_ERROR"):
                print(ui.dim(f"  ↳ Retained turn to Hindsight ({hindsight.url})"), flush=True)
    finally:
        backend.close()


def _grade_and_apply(
    agent: ActiveInferenceAgent,
    reward: float,
    tag: str,
    reason: str,
    ui: Ansi,
    wsp_orch: Optional[WakeSleepOrchestrator] = None,
    backend: Optional[TransformersLLMBackend] = None,
) -> bool:
    pend = agent.apply_delayed_feedback(reward)
    if pend is None:
        print(ui.dim("  [No pending turn to grade]"))
        return False
    if wsp_orch is not None and pend.episode_records:
        r0 = pend.episode_records[0]
        w_0 = np.concatenate([r0[0], r0[1]])
        chi_0 = float(r0[7])
        ent_0 = float(pend.traces[0].llm_entropy) if pend.traces else 0.0
        step0_draft = pend.traces[0].text if pend.traces else ""
        h0_unit = pend.probe_observations[0][0] if pend.probe_observations else None
        modality = getattr(pend, "modality", "general")
        if modality == "general" and backend is not None and hasattr(backend, "_infer_task_kind"):
            modality = str(backend._infer_task_kind(pend.user_prompt, chat_mode=True))
        wsp_orch.record_wake_episode(
            prompt=pend.user_prompt,
            modality=modality,
            step0_draft=step0_draft,
            final_draft=pend.final_answer,
            solved=(reward > 0.0),
            w_0=w_0,
            chi_0=chi_0,
            ent_0=ent_0,
            traces=pend.traces,
            h0_unit=h0_unit,
        )
    r_col = ui.green(f"{reward:+.2f}") if reward >= 0 else ui.red(f"{reward:+.2f}")
    print(f"  {ui.dim('↳ Learned from prev turn:')} r={r_col} {ui.magenta(f'[{tag}]')} {ui.dim(reason)} {ui.dim(f'(episodes={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})')}")
    return True


def run_hf_chat(args: argparse.Namespace) -> None:
    ui = Ansi(False if args.no_color else None)
    prompts = get_default_prompts(args.prompts)
    print(ui.dim(f"Loading generator '{args.model}' (dtype={args.dtype}) & JEV evaluator ({args.jev_backend})..."), flush=True)
    jev, browser, workspace, hindsight = _build_jev_and_tools(args, prompts)
    if hindsight is not None:
        hindsight.ensure_connected()
    backend = TransformersLLMBackend(
        args.model, max_new_tokens=args.max_tokens, seed=args.seed,
        jev=jev, browser=browser, workspace=workspace, hindsight=hindsight,
        enable_tools=not args.no_tools, dtype=args.dtype, prompts=prompts,
    )
    wsp_server: Optional[WSPMCPServer] = None
    try:
        agent, ckpt_label = _load_or_create_agent(args, TransformersLLMBackend.OBS_DIM, ui, inspect_cost=0.02, step_cost=0.06, proj_hidden_size=int(backend.proj.shape[1]))
        backend.sync_projection(agent)
        wsp_kernel = WeightSpaceKernel(backend.model, store_dir=args.wsp_store)
        wsp_orch = WakeSleepOrchestrator(agent, backend, wsp_kernel, gate=CausalCommitGate(), hindsight=hindsight)
        wsp_client = WSPMCPTool(url=args.wsp_mcp_url) if args.wsp_mcp_url else None
        if getattr(args, "wsp_mcp_serve", 0) > 0:
            wsp_server = WSPMCPServer(wsp_orch, port=int(args.wsp_mcp_serve))
            wsp_host, wsp_port = wsp_server.start_background()
            wsp_desc = f"serving http://{wsp_host}:{wsp_port}/mcp"
        elif wsp_client is not None:
            wsp_client.ensure_connected()
            wsp_desc = f"client {wsp_client.url} [{wsp_client.last_status}]"
        else:
            wsp_desc = f"local store={wsp_kernel.store_dir} (commit={agent.weight_commit_id})"
        agent.max_steps = agent.mcts.max_steps = args.max_steps
        show_thoughts, stream_enabled, show_trace_table = True, (not args.no_stream), False
        learned_any, learn_in_chat, turn_idx = False, args.learn, 0
        active_ep, rls_ready = agent.mcts.epistemic_mode, (agent.rls.noise_shape > 0.0)
        jev_desc = f"{jev.backend}:{jev.model_name}" if (jev and jev.active) else "disabled"
        ws_desc = f"{workspace.root} ({workspace.exec_mode_label})" if workspace else "disabled"
        mem_desc = f"{hindsight.url} [{hindsight.last_status}]" if hindsight else "disabled"

        print("\n" + ui.bold(ui.cyan("═══ Pearl MCTS + Predictive Coding Terminal Chat ═══")))
        print(f"  Generator  : {ui.bold(args.model)} {ui.dim(f'(device={backend.device}, dtype={backend.model_dtype}, max_tokens={args.max_tokens}, stream={stream_enabled})')}")
        print(f"  Evaluator  : {ui.magenta(jev_desc)}  │  Workspace: {ui.dim(ws_desc)}  │  Browser: {'Playwright Chromium' if browser else 'off'}")
        print(f"  Hindsight  : {ui.cyan(mem_desc)}  │  WSP: {ui.dim(wsp_desc)}  │  Prompts: {ui.dim(str(prompts.path))}")
        print(f"  Controller : {ckpt_label} " + ui.dim(f"│ commit={agent.weight_commit_id} │ episodes={agent.episodes_seen} │ pearl_rows={len(agent.pearl.history)} (active at {PearlCausalEngine.MIN_EARLY_ROWS}+) │ rls_ready={rls_ready} │ epistemic={active_ep} │ max_steps={agent.max_steps}"))
        print(f"  Learning   : {ui.green('ON (user reaction + 12-D JEV reward)') if learn_in_chat else ui.dim('OFF (use --learn or /learn)')}")
        print_chat_help(ui)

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
                    print("Exiting chat.")
                    break
                if cmd in ("/help", "/?"):
                    print_chat_help(ui)
                    continue
                if cmd in ("/new", "/clear", "/reset"):
                    backend.clear_chat_history()
                    agent.pending_episode = None
                    agent.manifold.reset_state(reset_precision=False)
                    turn_idx = 0
                    print(ui.dim("  [Cleared conversation history, browser log, and belief state]"))
                    continue
                if cmd == "/thoughts":
                    show_thoughts = not show_thoughts
                    print(ui.dim(f"  [Live thought process: {'ON' if show_thoughts else 'OFF'}]"))
                    continue
                if cmd == "/stream":
                    stream_enabled = not stream_enabled
                    print(ui.dim(f"  [Token streaming: {'ON' if stream_enabled else 'OFF'}]"))
                    continue
                if cmd == "/trace":
                    show_trace_table = not show_trace_table
                    print(ui.dim(f"  [Compact telemetry table: {'ON' if show_trace_table else 'OFF'}]"))
                    continue
                if cmd == "/files":
                    if workspace is None:
                        print(ui.dim("  [Workspace disabled]"))
                    else:
                        print(ui.dim(f"  Project: {workspace.active_project or '(none yet; root=' + str(workspace.root) + ')'}"))
                        for f in workspace.list_tree():
                            print(f"    {f}")
                    continue
                if cmd == "/web":
                    if browser is None:
                        print(ui.dim("  [Browser disabled]"))
                    else:
                        print(ui.dim(f"  Last URL: {browser.last_url or '(none)'} ({len(browser.evidence_log)} cached snapshots)"))
                    continue
                if cmd == "/memory":
                    if hindsight is None:
                        print(ui.dim("  [Hindsight MCP disabled]"))
                    else:
                        print(ui.dim(f"  Hindsight: {hindsight.url} [{hindsight.last_status}] session={hindsight.chat_session_id} ({len(hindsight.evidence_log)} cached snippets, {len(hindsight.turn_records)} retained turns)"))
                    continue
                if cmd == "/learn":
                    learn_in_chat = not learn_in_chat
                    if not learn_in_chat:
                        agent.pending_episode = None
                    print(ui.dim(f"  [Delayed JEV+user learning: {'ON' if learn_in_chat else 'OFF'}]"))
                    continue
                if cmd == "/good":
                    learned_any = _grade_and_apply(agent, +1.0, "EXPLICIT_GOOD", "user marked turn good", ui, wsp_orch=wsp_orch, backend=backend) or learned_any
                    continue
                if cmd == "/bad":
                    learned_any = _grade_and_apply(agent, -1.0, "EXPLICIT_BAD", "user marked turn bad", ui, wsp_orch=wsp_orch, backend=backend) or learned_any
                    continue
                if cmd == "/rate":
                    try:
                        val = float(arg)
                        learned_any = _grade_and_apply(agent, val, "EXPLICIT_RATE", f"user rated {val:+.2f}", ui, wsp_orch=wsp_orch, backend=backend) or learned_any
                    except ValueError:
                        print(ui.yellow("  Usage: /rate <float in [-1.0, 1.0]>"))
                    continue
                if cmd == "/save":
                    target = arg or args.save
                    if not target:
                        print(ui.yellow("  Usage: /save <path> (or pass --save)"))
                    else:
                        backend.sync_to_agent(agent)
                        agent.save(target)
                        print(ui.green(f"  [Saved checkpoint to {target} (episodes={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})]"))
                    continue
                if cmd in ("/reload-prompts", "/reload_prompts"):
                    try:
                        prompts.reload()
                        print(ui.green(f"  [Reloaded prompts from {prompts.path}]"))
                    except Exception as exc:
                        print(ui.red(f"  [Failed to reload prompts: {exc}]"))
                    continue
                if cmd in ("/max-steps", "/max_steps"):
                    try:
                        n_steps = int(arg)
                        if n_steps < 1:
                            raise ValueError
                        agent.max_steps = agent.mcts.max_steps = n_steps
                        print(ui.dim(f"  [Set max_steps={n_steps}]"))
                    except ValueError:
                        print(ui.yellow("  Usage: /max-steps <positive integer>"))
                    continue
                if cmd == "/wsp":
                    sub = arg.split()
                    op = sub[0].lower() if sub else "status"
                    if op == "status":
                        print(ui.dim(
                            f"  [WSP] commit={wsp_kernel.active_commit_id} │ staged={wsp_kernel.has_staged} "
                            f"│ commits={len(wsp_kernel.commits)} │ dossiers={len(agent.failure_dossiers)} "
                            f"│ probe_ready={agent.hidden_probe.ready} ({len(agent.hidden_probe.y_buf)} obs)"
                        ))
                    elif op == "dossiers":
                        if not agent.failure_dossiers:
                            print(ui.dim("  [WSP] No pending causal failure dossiers."))
                        else:
                            for d in agent.failure_dossiers[-10:]:
                                print(ui.dim(f"    {d.dossier_id} [{d.weight_commit_id}|{d.modality}] chi={d.chi_0:+.2f} rep={d.max_rep_ratio:.2f} blind={d.verifier_blind_warning} | {d.prompt[:70]}"))
                    elif op == "history":
                        print(ui.dim(f"  [WSP] Lineage: {' -> '.join(wsp_kernel.commit_order)} (active={wsp_kernel.active_commit_id})"))
                    elif op == "rollback":
                        target_c = sub[1] if len(sub) > 1 else "base"
                        try:
                            active_c = wsp_orch.rollback_to(target_c)
                            print(ui.green(f"  [WSP] Checked out commit '{active_c}' and reset hidden centering/probe."))
                        except Exception as exc:
                            print(ui.red(f"  [WSP] Rollback error: {exc}"))
                    else:
                        print(ui.yellow("  Usage: /wsp [status|dossiers|history|rollback [commit_id]]"))
                    continue
                if cmd == "/sleep":
                    try:
                        rep = wsp_orch.localize_pending_dossiers()
                        print(ui.cyan(f"  [Sleep Localization] {rep.n_fail} fail / {rep.n_pass} pass | top5_head_frac={rep.top5_head_abs_frac:.2f} | head_H={rep.head_entropy_norm:.2f}"))
                        for h in rep.top_heads[:5]:
                            print(ui.dim(f"    Head L{h.layer_idx}.H{h.index}: diff={h.diff:+.4f} (z={h.z_score:+.2f})"))
                        for m in rep.top_mlps[:5]:
                            print(ui.dim(f"    MLP  L{m.layer_idx}.N{m.index}: diff={m.diff:+.4f} (z={m.z_score:+.2f})"))
                    except Exception as exc:
                        print(ui.yellow(f"  [Sleep Localization skipped: {exc}]"))
                    continue
                print(ui.yellow(f"  Unknown command '{cmd}'. Type /help for commands."))
                continue

            if learn_in_chat and agent.pending_episode is not None:
                pend = agent.pending_episode
                reward, lbl, reason = backend.grade_user_followup(pend.user_prompt, pend.final_answer, user_input, pend.hit_token_limit, pend.final_draft_status)
                if pend.last_jev_score is not None:
                    jev_r = 2.0 * pend.last_jev_score - 1.0
                    if reward is not None:
                        reward, lbl, reason = 0.65 * reward + 0.35 * jev_r, f"{lbl}+12D", f"{reason}; 12D={pend.last_jev_score:.2f}"
                    else:
                        # Organic conversation follow-ups are often neutral ('UNCERTAIN');
                        # always learn from the final 12-D JEV score so RLS & Pearl SCM warm up continuously.
                        reward, lbl, reason = 0.75 * jev_r, "JEV_12D", f"12D composite={pend.last_jev_score:.2f} (user continued)"
                if reward is not None:
                    learned_any = _grade_and_apply(agent, reward, lbl, reason, ui, wsp_orch=wsp_orch, backend=backend) or learned_any
                else:
                    agent.pending_episode = None
                    print(ui.dim(f"  ↳ Skipped learning prev turn [{lbl}]: {reason}"))

            turn_idx += 1
            turn_label = f"Turn {turn_idx}"
            t0 = time.perf_counter()
            try:
                _, _, traces = run_episode_with_streaming(
                    agent, backend, user_input, chat_mode=True, learn=False, defer_learning=learn_in_chat,
                    show_thoughts=show_thoughts, stream_enabled=stream_enabled, turn_label=turn_label, ui=ui,
                )
            except KeyboardInterrupt:
                backend.stream_cb = None
                agent.pending_episode = None
                print(ui.yellow(f"\n  [{turn_label} interrupted by user]"), flush=True)
                continue

            elapsed = time.perf_counter() - t0
            # Ensure pending turn carries a fresh 12-D JEV score for the final committed draft
            if learn_in_chat and agent.pending_episode is not None:
                last_act = traces[-1].action if traces else None
                if agent.pending_episode.last_jev_score is None or last_act in (ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE):
                    final_jev = backend.evaluate_final_draft_for_learning()
                    if final_jev is not None:
                        agent.pending_episode.last_jev_score = final_jev
            if show_trace_table:
                print_trace(f"{turn_label} Telemetry ({args.model})", traces)
            acts = " → ".join(ACTION_SPECS[t.action].name for t in traces) if traces else "(none)"
            print_framed_response(ui, turn_label, elapsed, acts, backend.current_draft)
            backend.commit_chat_turn(user_input, backend.current_draft)

            # Step 8: update Hindsight memory with everything produced in this round before next prompt
            if hindsight is not None:
                ret_res = hindsight.retain_turn(
                    user_input,
                    backend.current_draft,
                    trajectory=acts,
                    workspace_files=(workspace.touched_files if workspace else None),
                    workspace_report=(workspace.last_report if workspace else ""),
                    web_urls=(browser.visited_urls if browser else None),
                )
                if ret_res.startswith("MEMORY_ERROR"):
                    print(ui.yellow(f"  ↳ Hindsight retain skipped: {ret_res[:140]}"), flush=True)
                else:
                    n_files = len(workspace.touched_files) if workspace else 0
                    extra = f", {n_files} workspace file(s)" if n_files else ""
                    print(ui.dim(f"  ↳ Hindsight memory updated ({hindsight.chat_session_id}{extra})"), flush=True)

        if learn_in_chat and agent.pending_episode is not None:
            pend = agent.pending_episode
            if pend.last_jev_score is not None:
                jev_r = 2.0 * pend.last_jev_score - 1.0
                learned_any = _grade_and_apply(agent, 0.60 * jev_r, "JEV_12D_EXIT", f"flushed pending turn on exit (12D={pend.last_jev_score:.2f})", ui, wsp_orch=wsp_orch, backend=backend) or learned_any
            elif pend.hit_token_limit:
                learned_any = _grade_and_apply(agent, -0.75, "TRUNCATED_EXIT", "flushed truncated turn on exit", ui, wsp_orch=wsp_orch, backend=backend) or learned_any

        if args.save and (learn_in_chat or learned_any):
            backend.sync_to_agent(agent)
            agent.save(args.save)
            print(ui.green(f"Saved chat checkpoint to {args.save} (episodes={agent.episodes_seen}, pearl_rows={len(agent.pearl.history)})"))
    finally:
        if wsp_server is not None:
            wsp_server.stop()
        backend.close()


def run_wsp_mcp_server(args: argparse.Namespace) -> None:
    ui = Ansi(False if args.no_color else None)
    prompts = get_default_prompts(args.prompts)
    jev, browser, workspace, hindsight = _build_jev_and_tools(args, prompts)
    if hindsight is not None:
        hindsight.ensure_connected()
    backend = TransformersLLMBackend(
        args.model, max_new_tokens=args.max_tokens, seed=args.seed,
        jev=jev, browser=browser, workspace=workspace, hindsight=hindsight,
        enable_tools=not args.no_tools, dtype=args.dtype, prompts=prompts,
    )
    server: Optional[WSPMCPServer] = None
    try:
        agent, ckpt_label = _load_or_create_agent(args, TransformersLLMBackend.OBS_DIM, ui, inspect_cost=0.02, step_cost=0.06, proj_hidden_size=int(backend.proj.shape[1]))
        backend.sync_projection(agent)
        kernel = WeightSpaceKernel(backend.model, store_dir=args.wsp_store)
        orch = WakeSleepOrchestrator(agent, backend, kernel, gate=CausalCommitGate(), hindsight=hindsight)
        port = int(getattr(args, "wsp_mcp_serve", 0) or 8899)
        server = WSPMCPServer(orch, host="127.0.0.1", port=port)
        host, bound_port = server.start_background()
        print(ui.green(f"[WSP MCP Server] Listening on http://{host}:{bound_port}/mcp ({ckpt_label}, commit={agent.weight_commit_id})"), flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nShutting down WSP MCP server.")
    finally:
        if server is not None:
            server.stop()
        backend.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Judea Pearl Driven MCTS + Predictive Coding LLM Controller")
    parser.add_argument("--mode", choices=["sim", "ablation", "hf-train", "hf-test", "hf", "hf-chat", "wsp-mcp-server"], default="ablation")
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--epistemic-mode", choices=["none", "rls_scale", "ig"], default="ig")
    parser.add_argument("--inspect-cost", type=float, default=0.16)
    parser.add_argument("--inspect-fnr", type=float, default=0.25)
    parser.add_argument("--policy", choices=["greedy", "fixed_temp", "challenge_only", "critique_regen", "inspect_first", "pearl_mcts"], default="pearl_mcts")
    parser.add_argument("--model", type=str, default="google/gemma-4-12B-it")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Model precision (default auto -> bf16 on M4 Max)")
    parser.add_argument("--no-stream", action="store_true", help="Disable live token-by-token streaming")
    parser.add_argument("--prompt", type=str, default="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many dollars does the ball cost? End with FINAL: <number>.")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--jev-backend", choices=["auto", "bev", "bev-pro", "laya", "http", "none"], default="auto")
    parser.add_argument("--jev-model", type=str, default=None, help="Override JEV model ID (defaults per backend)")
    parser.add_argument("--jev-url", type=str, default=None, help="Base URL for /v1/systemone (e.g. Kev MLX server)")
    parser.add_argument("--workspace-root", type=str, default="./workspace", help="Shared host directory mounted to /workspace in Docker")
    parser.add_argument("--docker-image", type=str, default="python:3.12-slim", help="Docker image for sandboxed terminal & Python execution")
    parser.add_argument("--no-docker", action="store_true", help="Run workspace commands locally instead of inside Docker")
    parser.add_argument("--no-exec", action="store_true", help="Disable shell/pytest execution inside workspace")
    parser.add_argument("--no-tools", action="store_true", help="Disable BROWSE and WORKSPACE tools")
    parser.add_argument("--hindsight-url", type=str, default="http://localhost:8888/mcp", help="Hindsight MCP server URL")
    parser.add_argument("--hindsight-bank", type=str, default="metacog", help="Hindsight memory bank ID (default: metacog)")
    parser.add_argument("--hindsight-token", type=str, default=None, help="Optional Bearer token for Hindsight MCP auth")
    parser.add_argument("--no-hindsight", action="store_true", help="Disable Hindsight MCP memory integration")
    parser.add_argument("--prompts", type=str, default=None, help="Path to prompts YAML file (default: prompts.yml next to v5.py)")
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--fresh", action="store_true", help="Ignore existing --save checkpoint and start a fresh controller")
    parser.add_argument("--use-hidden-probe", action="store_true", help="Enable online DualHiddenErrorRLS probe")
    parser.add_argument("--wsp-store", type=str, default="./workspace/wsp_commits", help="Directory for versioned Sleep-phase WSP commits")
    parser.add_argument("--wsp-mcp-url", type=str, default=None, help="Optional external WSP MCP endpoint URL")
    parser.add_argument("--wsp-mcp-serve", type=int, default=0, help="Port to serve Sleep-phase WSP MCP HTTP server (0=disabled)")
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
    elif args.mode == "wsp-mcp-server":
        run_wsp_mcp_server(args)
    else:
        run_hf_single(args)


if __name__ == "__main__":
    main()
