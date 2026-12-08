# Metacog

**Predictive-Coding Active Inference, Multi-Action Causal Monte Carlo Tree Search, and Wake–Sleep Weight-Space Programming for Language Model Metacognition**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24971533.svg)](https://doi.org/10.5281/zenodo.24971533)

**Paper:** [`paper/metacog_paper.pdf`](paper/metacog_paper.pdf) (14 pages, regenerated end-to-end from raw experiment outputs via `make paper`)

---

## Overview

Standard LLM metacognitive controllers trigger deliberation using output token entropy or uncalibrated self-critique, failing when models assign high confidence to deceptive reasoning and algorithmic edge-case traps. **Metacog** replaces heuristic uncertainty triggers with a closed-loop, two-timescale architecture:

1. **Fast Wake Loop (Prompt-Space Control):**
   - **Resonance Manifold (`resonance.py`):** Line-search predictive coding with outcome-gated replay over centered final-norm hidden states and zero-VRAM logit telemetry.
   - **Prior-Reverted Potter Square-Root Bayesian RLS & Online Dual Probe (`rls.py`):** Numerically bounded value/action/conflict critics ($V$, $Q_a$, $C_a$) paired with an online trajectory-supervised `DualHiddenErrorRLS` probe yielding exact Woodbury posterior uncertainty without Step-0 oracle labels.
   - **Multi-Action Pearl Causal Engine & PUCT Search (`causal.py`, `mcts.py`):** Bayes-Ball backdoor admissibility, cross-fitted Hájek AIPW interventional $\mathrm{do}$-effects, marginal-variance overlap positivity guards, and uncorrupted multi-action abductive counterfactuals guiding AlphaZero-style PUCT rollouts over `EXPLOIT`, `EXPLORE`, `CHALLENGE`, `INSPECT`, `STOP`, and optional tool actions (`BROWSE`, `WORKSPACE`, `MEMORY`).
2. **Slow Sleep Loop (Causal Weight-Space Programming):**
   - **Causal Defect Dossier Trigger (`agent.py`, `wake_sleep.py`):** Separates prompt-recoverable failures from substrate defects using probe surprise ($\chi_0 > 0$) and non-`SHOCK` negative prompt-space $\mathrm{do}$-uplift, while flagging weak smoke-test false negatives (`verifier_blind_warning`).
   - **Exact Tangent-Plane $\beta$-Localization (`wsp_localize.py`):** Pulls `DualHiddenErrorRLS` weights $\beta$ through the $\ell_2$-sphere tangent projection and single-module `final_norm` VJP (zero transformer backprop) to reject radial-norm distractors.
   - **Inductive Multi-Layer Nullspace Consolidation (`wsp_localize.py`):** Solves closed-form System-2 $\to$ System-1 ridge updates in sparse `mlp.down_proj` columns projected orthogonal to every prompt and generated token of passing training trajectories.
   - **Anti-Goodhart MCP Kernel & `weight_commit_id` Provenance (`wsp_kernel.py`, `wsp_mcp.py`):** Streamable HTTP JSON-RPC 2.0 MCP server (9 tools) with external-only verifier gating (`CausalCommitGate`), persistent `.json`/`.npz` sparse diffs, bit-exact rollback, and post-commit buffer shock isolation.

---

## Key Results

### Closed-Loop Metacognitive Control
- **Synthetic Distribution Shift (15 seeds, 1,500 held-out episodes, 25% verifier FNR):** Pearl MCTS (IG) attains **91.6 ± 4.2%** overall accuracy (**89.7 ± 5.3%** traps) and **+0.670 ± 0.100** Net Utility, outperforming Greedy (27.9%, -0.493), Challenge-Only (80.5%, +0.459; $p < 0.001$), Inspect-First (79.7%, +0.257; $p < 0.001$), and Fixed-Explore (82.7%, +0.505; $p < 0.001$).
- **Cross-Family Live Open-Weight Evaluation (204 unseen Docker-sandboxed episodes: 38 Math + 30 Hard Code per model):** Online `DualHiddenErrorRLS` reaches **0.812–0.983** Step-0 mistake AUROC across all 6 model $\times$ modality cells (zero Step-0 oracle labels), lifts `google/gemma-4-12B-it` accuracy from **64.7% $\to$ 86.8%** ($p < 0.001$), beats PC-only on `Gemma-4-12B` (+13.2 pp) and `Qwen/Qwen2.5-7B-Instruct` (+0.216 utility, $p < 0.04$), and eliminates unnecessary inspections on `Qwen2.5-7B` ($1.81 \to 0.00$, $p < 0.001$).

### Wake–Sleep WSP Across Four Distinct Evidence Levels
1. **Controlled Synthetic Integrity (15 randomized 2-layer models):** Tangent-plane $\beta$-localization recovers **100.0%** of planted defect heads vs. **0.0%** for naive linear projection (VJP error `3.03e-5`, radial leak `9.31e-9`, search trials `4.33 -> 1.00`); `weight_commit_id` flushing restores post-commit probe AUROC **85.0% $\to$ 100.0%**; and MCP gating accepts **100.0%** of surgical repairs with **100.0%** bit-exact rollback while blocking **100.0%** of Goodhart, regression, and ungated edits.
2. **Live Localization Divergence:** Omitting the tangent Jacobian scrambles Top-5 head localization on live open-weight LLMs ($J_5 = 0.00$ on both Gemma-4 modalities and Mistral math).
3. **Unseen Held-Out Causal Perturbation (Top-4 Localized vs. Matched Random-4 Heads):**

| Model | Unseen Math (`n = 38`) Probe / Margin Leverage | Unseen Code (`n = 30`) Probe / Margin Leverage |
| --- | --- | --- |
| `google/gemma-4-12B-it` | **2.16×** / 1.60× | **1.10×** / 0.84× |
| `Qwen/Qwen2.5-7B-Instruct` | **5.32×** / 0.86× | **7.25×** / 1.14× |
| `mistralai/Mistral-7B-Instruct-v0.3` | **1.09×** / 1.04× | **0.75×** / 1.63× |

4. **Live 21-Candidate MCP Gate Sweeps & Out-of-Sample Transfer:**
   - Scalar (`0/24`) and prefill head rank-1 (`0/18`) edits accept zero live commits across all 3 models, though nullspace projection substantially lowers collateral train-control regressions (Gemma-4: `7/8 -> 4/6`; Qwen2.5: `3/8 -> 1/6`).
   - System-2 full-trajectory nullspace MLP consolidation passes the live zero-regression MCP gate on **`Mistral-7B` (`4/4` accepted, `wsp-0001-9d7e997e`, orth. leak `1.63e-13`)** and **`Qwen2.5-7B` (`3/4` accepted, `wsp-0001-21112728`, orth. leak `4.61e-12`)** with bit-exact rollback and intact unseen easy/code retention (Mistral: `56.2%` easy math, `26.7%` code, recalibrated probe AUROC `0.892 -> 0.919`; Qwen2.5: `43.3% -> 46.7%` code, `27.3%` math traps), while showing `-2.6 pp` overall unseen math transfer under 2–5 consolidation anchors.

---

## Repository Structure

| File | Description |
| --- | --- |
| `v5.py` | Main CLI entry point (synthetic eval, interactive HF chat with `/wsp` & `/sleep`, standalone WSP MCP server) |
| `agent.py` | `ActiveInferenceAgent`, `PendingEpisode`, `FailureDossierEntry`, Wake defect trigger, `on_weight_commit` |
| `resonance.py` | `ResonanceManifold` line-search predictive coding belief state and state information gain |
| `rls.py` | Prior-reverted Potter square-root `RLS`, `ActionRLS`, and `DualHiddenErrorRLS` with modality & commit provenance |
| `causal.py` | `CausalDAG` (Bayes-Ball), `MultiActionSCM`, `PearlCausalEngine` (Hájek AIPW + overlap guard), `CounterfactualEstimator` |
| `mcts.py` | `CausalMCTS` PUCT rollout planner with symbolic legality and discounted value backups |
| `pace.py` | `PaceController` exceedance-quantile adaptive learning pace |
| `backends.py` | `SimulatedTrapLLM` and `TransformersLLMBackend` (hidden-state hooks, streaming logits, Docker verification) |
| `wake_sleep.py` | `WakeSleepOrchestrator` coordinating Wake dossier capture, Sleep localization, MCP gating, and recalibration |
| `wsp_localize.py` | Exact tangent-plane $\beta$-attribution, `compute_nullspace_rank1_direction`, and `compute_mlp_trajectory_nullspace_consolidation` |
| `wsp_kernel.py` | `WeightSpaceKernel` (sparse staging, persistent `.json`/`.npz` store, bit-exact rollback) and `CausalCommitGate` |
| `wsp_mcp.py` | Streamable HTTP JSON-RPC 2.0 MCP server (`WSPMCPServer`) and client (`WSPMCPTool`) |
| `live_bench.py` | 3-family live open-weight LLM benchmark (`Exp 6`, 44 train + 68 held-out Math & Hard Code tasks) |
| `wsp_bench.py` | 3-family live Wake–Sleep WSP benchmark (`Exp 7b`, Math & Code perturbation + 21-candidate MCP gate sweep) |
| `paper_gen.py` | Reproducible benchmark runner and LaTeX/TikZ/PGFPlots manuscript generator (`paper/metacog_paper.pdf`) |
| `tests/test_wake_sleep_wsp.py` | Unit and integration test suite (11 tests covering RLS, VJP, MCP gating, persistence, and Proposition 1) |

---

## Quick Start

### Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Docker (`python:3.12-slim`) is used for fail-closed code execution in `tasks.py` and `live_bench.py`.

### Run Unit & Integration Tests
```bash
.venv/bin/python -m unittest discover -s tests -v
```

### Interactive Chat with Wake–Sleep WSP
```bash
make run
```
Or directly:
```bash
.venv/bin/python v5.py --mode hf-chat \
  --model google/gemma-4-12B-it \
  --jev-backend bev \
  --learn --save gemma_chat.pkl
```

### Run Live Benchmarks
```bash
# Live cross-family closed-loop evaluation (Exp 6)
.venv/bin/python live_bench.py --self-test

# Live Wake-Sleep WSP localization, perturbation & MCP gate sweep (Exp 7b)
.venv/bin/python wsp_bench.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --hf-cache paper/hf_results_qwen25_7b_cache.json \
  --ckpt paper/ckpt_qwen25_7b.pkl.probe.pkl \
  --out-json paper/wsp_results_qwen25_7b.json
```

### Rebuild the Paper
```bash
make paper
```

---

## Citation

If you use Metacog in your research, please cite:

> van Dommelen, D. O. (2026). Metacog: Predictive-Coding Active Inference and Multi-Action Causal Monte Carlo Tree Search for Language Model Metacognition (Version v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24971533

```bibtex
@software{van_dommelen_2026_metacog,
  author       = {van Dommelen, D. O.},
  title        = {{Metacog: Predictive-Coding Active Inference and Multi-Action Causal Monte Carlo Tree Search for Language Model Metacognition}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24971533},
  url          = {https://doi.org/10.5281/zenodo.24971533}
}
```
