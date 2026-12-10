TASK T14 — Final README of the repository (English)

Read AGENTS.md, PROJECT_STATE.md, the [runbook](../runbook.md),
[decisions](../decisions.md) D10 and D11, and the result reports below.
Verify live Git and open PRs. Branch `codex/t14-readme` from updated main.
Work offline. Nothing is trained or evaluated.

## Purpose

The course supervisor asked for the GitHub repository; the README is the
first thing they see. It must explain in a few minutes what the project
does, what it found and how to run it. The Colab notebook of D10 was
dropped (arkregiel, 2026-12-10).

## Content (English, short sections, plain words)

1. **What it predicts:** at the end of each lap, the probability that a
   driver changes tyres on the next lap, using only information known at
   that moment. Data: FastF1 race sessions 2022–2025; dry races only.
2. **Results in brief**, each number from a tracked report, with links:
   - Experiment 1 (all drivers, six models, one locked test on 2025
     rounds 13–24): [test-v1.md](../../reports/test-v1.md).
   - Experiment 2 (networks for Max Verstappen: race-situation inputs and
     fine-tuning with leave-one-season-out CV): [N2.md](../../reports/experiment2-n2/N2.md).
   - Comparison with Sasikumar et al. (2025): [R1.md](../../reports/paper-replication/R1.md),
     with the one-sentence conclusion that the gap comes from the question
     asked, not from weaker networks.
3. **Dashboard:** one or two screenshots from `app/screenshots/`, the five
   tabs in one line each, and the single command to run it locally from the
   committed packs (no data download, no training).
4. **Reproduce:** install (`uv sync --locked --extra train`), get the data
   archive from the `data-v1` release and verify it, build the dataset,
   train and evaluate one model, with the exact commands from the runbook;
   say where the trained runs are published (releases) and that the locked
   test must not be re-run.
5. **Repository map:** `src/pitstop/`, `app/`, `demo/`, `reports/`,
   `docs/`, `configs/`, `tests/`, the report submodule
   `f1-pitstop-report/` (Polish LaTeX report; how to build the PDF).
6. **Team and course:** the three authors as on the report title page,
   course "Sieci neuronowe", Politechnika Wrocławska; supervisor as on the
   title page. Keep links to PROJECT_STATE.md and the handoff docs at the
   end under "Working on the project", not at the top.

## Acceptance

- Every number in the README appears in the linked report; every command
  is copied from the runbook or checked by running it offline (`--help` or
  the dashboard start) — say which in the PR.
- All links resolve (relative links checked by a small script or by hand;
  list them in the PR).
- `git diff --check`; Ruff and pytest unchanged and passing.
- Allowed: `README.md`, images under `docs/images/` if needed,
  PROJECT_STATE.md. One scoped PR; observe CI.
