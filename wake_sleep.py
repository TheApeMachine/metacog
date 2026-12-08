from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from agent import ActiveInferenceAgent, FailureDossierEntry, StepTrace
from wsp_kernel import CausalCommitGate, GateDecision, WeightCommitRecord, WeightPatchSpec, WeightSpaceKernel
from wsp_localize import LocalizationReport, extract_unit_hidden_states, fit_cluster_probe, localize_beta_attribution


class WakeSleepOrchestrator:
    """Two-timescale Wake-Sleep coordinator pairing Pearl MCTS with WSP weight repair."""

    def __init__(
        self,
        agent: ActiveInferenceAgent,
        backend: Any,
        kernel: WeightSpaceKernel,
        gate: Optional[CausalCommitGate] = None,
        hindsight: Optional[Any] = None,
        eval_fn: Optional[Callable[[Any], Tuple[bool, float]]] = None,
        failure_tasks: Optional[Sequence[Any]] = None,
        regression_tasks: Optional[Sequence[Any]] = None,
        recalibration_tasks: Optional[Sequence[Any]] = None,
        pass_prompts: Optional[Sequence[str]] = None,
    ) -> None:
        self.agent = agent
        self.backend = backend
        self.kernel = kernel
        self.gate = gate or CausalCommitGate()
        self.hindsight = hindsight
        self.eval_fn = eval_fn
        self.failure_tasks = list(failure_tasks or [])
        self.regression_tasks = list(regression_tasks or [])
        self.recalibration_tasks = list(recalibration_tasks or [])
        self.pass_prompts = list(pass_prompts or [])
        self.last_recalibration: Dict[str, Any] = {}

    def _retain_hindsight(self, summary_title: str, body: Dict[str, Any], tags: List[str]) -> None:
        if self.hindsight is None:
            return
        try:
            if not getattr(self.hindsight, "is_connected", False) and hasattr(self.hindsight, "ensure_connected"):
                if not self.hindsight.ensure_connected():
                    return
            self.hindsight.retain_turn(
                summary_title,
                json.dumps(body, ensure_ascii=False, indent=2),
                trajectory=summary_title,
                tags=tags,
            )
        except Exception:
            pass

    def record_wake_episode(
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
        entry = self.agent.evaluate_substrate_defect_trigger(
            prompt=prompt,
            modality=modality,
            step0_draft=step0_draft,
            final_draft=final_draft,
            solved=solved,
            w_0=w_0,
            chi_0=chi_0,
            ent_0=ent_0,
            traces=traces,
            h0_unit=h0_unit,
            defect_threshold=defect_threshold,
        )
        if entry is not None:
            self._retain_hindsight(
                f"WSP Dossier {entry.dossier_id} ({entry.modality})",
                {
                    "dossier_id": entry.dossier_id,
                    "weight_commit_id": entry.weight_commit_id,
                    "modality": entry.modality,
                    "chi_0": entry.chi_0,
                    "ent_0": entry.ent_0,
                    "max_rep_ratio": entry.max_rep_ratio,
                    "verifier_blind_warning": entry.verifier_blind_warning,
                    "prompt_do_estimates": entry.prompt_do_estimates,
                    "prompt": entry.prompt[:500],
                },
                tags=["metacog", "wsp-dossier", entry.weight_commit_id],
            )
        return entry

    def localize_pending_dossiers(
        self,
        pass_prompts: Optional[Sequence[str]] = None,
        modality: Optional[str] = None,
        top_k_heads: int = 12,
        top_k_mlps: int = 24,
    ) -> LocalizationReport:
        dossiers = [
            d for d in self.agent.failure_dossiers
            if d.weight_commit_id == self.kernel.active_commit_id
            and (not modality or d.modality == modality)
        ]
        if not dossiers:
            dossiers = [
                d for d in self.agent.failure_dossiers
                if not modality or d.modality == modality
            ]
        fail_prompts = [d.prompt for d in dossiers]
        if not fail_prompts:
            raise ValueError("No pending failure dossiers available for localization")

        use_pass = list(pass_prompts or self.pass_prompts)
        if not use_pass:
            # Synthesize balanced control prompts from stored valid trajectories if available
            use_pass = [t.prompt for t in self.regression_tasks] if self.regression_tasks else []
        if not use_pass:
            raise ValueError("Need non-empty pass_prompts or regression_tasks to contrast against failures")

        h_fail = [np.asarray(d.h0_unit, dtype=np.float64) for d in dossiers if d.h0_unit is not None]
        h_pass: List[np.ndarray] = []
        hp = self.agent.hidden_probe
        if hasattr(hp, "h_buf") and hasattr(hp, "y_buf"):
            cids = getattr(hp, "commit_ids", [self.agent.weight_commit_id] * len(hp.y_buf))
            mods = getattr(hp, "modalities", [None] * len(hp.y_buf))
            for h_v, y_v, c_v, m_v in zip(hp.h_buf, hp.y_buf, cids, mods):
                if c_v != self.agent.weight_commit_id:
                    continue
                if modality and m_v is not None and m_v != modality:
                    continue
                if y_v < 0.0:
                    h_pass.append(np.asarray(h_v, dtype=np.float64))
                elif not h_fail and y_v > 0.0:
                    h_fail.append(np.asarray(h_v, dtype=np.float64))

        if len(h_fail) < 2:
            h_fail = extract_unit_hidden_states(
                self.backend.model,
                self.backend.tokenizer,
                fail_prompts,
                device=str(getattr(self.backend, "device", "cpu")),
            )
        if len(h_pass) < 2:
            h_pass = extract_unit_hidden_states(
                self.backend.model,
                self.backend.tokenizer,
                use_pass,
                device=str(getattr(self.backend, "device", "cpu")),
            )

        if len(h_fail) >= 2 and len(h_pass) >= 2:
            beta, _, _ = fit_cluster_probe(h_fail, h_pass)
        elif getattr(hp, "beta", None) is not None and hp.ready:
            beta = hp.beta.copy()
        else:
            raise RuntimeError("No cluster vectors or ready DualHiddenErrorRLS beta available for localization")

        return localize_beta_attribution(
            model=self.backend.model,
            tokenizer=self.backend.tokenizer,
            fail_prompts=fail_prompts,
            pass_prompts=use_pass,
            beta=beta,
            device=str(getattr(self.backend, "device", "cpu")),
            top_k_heads=top_k_heads,
            top_k_mlps=top_k_mlps,
        )

    def recalibrate_after_commit(
        self,
        recalibration_tasks: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        tasks = list(recalibration_tasks or self.recalibration_tasks)
        if not tasks or self.backend is None:
            return {"recalibrated": 0, "ready": bool(self.agent.hidden_probe.ready)}
        cid = self.agent.weight_commit_id
        for task in tasks:
            init_out = self.backend.reset_episode(
                task.prompt,
                verifier_fn=getattr(task, "inspect_fn", None),
                grade_fn=getattr(task, "grade_fn", None),
                init_temperature=0.0,
                direct_step0=True,
            )
            h_u = init_out.meta.get("hidden_state")
            if h_u is not None and hasattr(task, "grade_fn") and task.grade_fn is not None:
                solved = bool(task.grade_fn(self.backend.current_draft, self.backend.current_draft))
                y_err = -1.0 if solved else 1.0
                self.agent.hidden_probe.observe(
                    h_u,
                    y_err,
                    update_mean=True,
                    commit_id=cid,
                    modality=getattr(task, "modality", None),
                )
        if hasattr(self.backend, "sync_to_agent"):
            self.backend.sync_to_agent(self.agent)
        return {
            "recalibrated": len(tasks),
            "ready": bool(self.agent.hidden_probe.ready),
            "n_pos": int(self.agent.hidden_probe.n_pos),
            "n_neg": int(self.agent.hidden_probe.n_neg),
        }

    def commit_verified_patch(
        self,
        flush_probe: bool = True,
        flush_causal: bool = False,
        gamma_shock: float = 0.20,
        recalibration_tasks: Optional[Sequence[Any]] = None,
    ) -> WeightCommitRecord:
        rec = self.kernel.commit_staged()
        self.agent.on_weight_commit(
            rec.commit_id,
            backend=self.backend,
            flush_probe=flush_probe,
            flush_causal=flush_causal,
            gamma_shock=gamma_shock,
            metadata={"description": rec.description, "patch_hash": rec.patch_hash},
        )
        eff_cal = self.recalibration_tasks if recalibration_tasks is None else list(recalibration_tasks)
        recal = self.recalibrate_after_commit(eff_cal) if eff_cal else {"recalibrated": 0, "ready": bool(self.agent.hidden_probe.ready)}
        self.last_recalibration = dict(recal)
        self._retain_hindsight(
            f"WSP Weight Commit {rec.commit_id}",
            {"commit": rec.to_dict(), "recalibration": recal},
            tags=["metacog", "wsp-commit", rec.commit_id],
        )
        return rec

    def rollback_to(
        self,
        commit_id: str = "base",
        flush_probe: bool = True,
        flush_causal: bool = False,
        gamma_shock: float = 0.20,
    ) -> str:
        active = self.kernel.checkout(commit_id)
        self.agent.on_weight_commit(
            active,
            backend=self.backend,
            flush_probe=flush_probe,
            flush_causal=flush_causal,
            gamma_shock=gamma_shock,
            metadata={"action": "checkout", "target_commit_id": commit_id},
        )
        return active

    def run_sleep_cycle(
        self,
        patch_proposer: Callable[[LocalizationReport, List[FailureDossierEntry], WeightSpaceKernel], WeightPatchSpec],
        failure_tasks: Optional[Sequence[Any]] = None,
        regression_tasks: Optional[Sequence[Any]] = None,
        recalibration_tasks: Optional[Sequence[Any]] = None,
        pass_prompts: Optional[Sequence[str]] = None,
        modality: Optional[str] = None,
        eval_fn: Optional[Callable[[Any], Tuple[bool, float]]] = None,
        min_fail_gain: float = 0.0,
        max_regression_drop: float = 0.0,
        require_improvement: bool = True,
        flush_probe: bool = True,
        flush_causal: bool = False,
        gamma_shock: float = 0.20,
    ) -> Dict[str, Any]:
        eff_eval = eval_fn or self.eval_fn
        if eff_eval is None:
            raise ValueError("run_sleep_cycle requires an external eval_fn")
        f_tasks = list(failure_tasks if failure_tasks is not None else self.failure_tasks)
        r_tasks = list(regression_tasks if regression_tasks is not None else self.regression_tasks)
        cal_tasks = list(recalibration_tasks if recalibration_tasks is not None else self.recalibration_tasks)

        dossiers = [
            d for d in self.agent.failure_dossiers
            if d.weight_commit_id == self.kernel.active_commit_id
            and (not modality or d.modality == modality)
        ]
        if not dossiers:
            return {"status": "no_dossiers", "accepted": False, "active_commit_id": self.kernel.active_commit_id}

        report = self.localize_pending_dossiers(pass_prompts=pass_prompts, modality=modality)
        spec = patch_proposer(report, dossiers, self.kernel)
        stage_stats = self.kernel.stage_patch(spec)
        decision: GateDecision = self.gate.evaluate_staged_patch(
            kernel=self.kernel,
            eval_fn=eff_eval,
            failure_tasks=f_tasks,
            regression_tasks=r_tasks,
            min_fail_gain=min_fail_gain,
            max_regression_drop=max_regression_drop,
            require_improvement=require_improvement,
            auto_rollback_on_reject=True,
        )
        if not decision.accepted:
            return {
                "status": "rejected",
                "accepted": False,
                "active_commit_id": self.kernel.active_commit_id,
                "stage_stats": stage_stats,
                "gate_decision": decision.to_dict(),
                "localization": report.to_dict(),
            }

        rec = self.commit_verified_patch(
            flush_probe=flush_probe,
            flush_causal=flush_causal,
            gamma_shock=gamma_shock,
            recalibration_tasks=cal_tasks,
        )
        recal = dict(self.last_recalibration)
        return {
            "status": "committed",
            "accepted": True,
            "commit_id": rec.commit_id,
            "active_commit_id": self.kernel.active_commit_id,
            "stage_stats": stage_stats,
            "gate_decision": decision.to_dict(),
            "localization": report.to_dict(),
            "recalibration": recal,
        }
