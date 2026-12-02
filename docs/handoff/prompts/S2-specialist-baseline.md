TASK S2 — Max Verstappen at Red Bull, specialist models and 2025 comparison

Work in the current f1-pitstop checkout. Read AGENTS.md, PROJECT_STATE.md,
docs/handoff/HANDOFF.md, docs/decisions.md and docs/contracts.md. Verify live
Git and PR state before branching. The orchestrator has accepted S1's audit.
Read reports/single-driver-v2/S1.md, the cohort-audit Markdown and JSON,
and docs/single-driver-v2.md. Use the verified data-v1 and tracked
manifests/driver-team-v1.csv. Work offline.

Start local work on `codex/s2-verstappen`. Reuse the branch if already
prepared. For a new branch, use updated main if PR #27 has merged, or the
green PR #27 head if it is open. Record the base commit. After the S1
squash merge, rebase only the S2 commits onto updated main and repeat the
affected checks before opening the S2 PR against main. Human review of
PR #27 can proceed while S2 is in local development.

Use the chosen cohort `max-verstappen` / `red-bull`. Alek selected it after
S1 because it has comparable training coverage and Red Bull entries in
2025. Retain the D2 next-lap tyre-change target and v1 D3 sample eligibility.
Freeze exact race lists: 2022–2023 for fitting, 2024 for early stopping and
threshold selection, and 2025 rounds 1–12 for one frozen historical evaluation.
Record team agreement on the v2 protocol before opening the 2025 comparison.
Rounds 13–24 of 2025 remain the locked v1 test and are outside S2 scoring.

1. Reuse production exclusions, labels, causal field features and scaling.
   Retain all raw field context until focal target selection. Keep the
   15 numerical v1 features for the comparison and document the stint
   counter's semantics. Correct the known Qatar 2023 rule flag in the v2
   sidecar using verified event identity; preserve data-v1 and all frozen
   v1 artifacts. Keep configs, processed data, runs and reports under
   separate v2 paths. Use a dedicated contract PR if a contract needs editing.
2. Freeze inputs before fitting and add v2 provenance checks that reject a
   changed NPZ under unchanged row IDs, scalers fitted on the wrong rows,
   mismatched labels and the wrong manifest. Reproduce the S1 synthetic
   scoring defect and demonstrate the v2 guard. Keep distinct fit sets
   for the all-driver reference and focal-only fits. Verify field truncation,
   sample/array alignment and race-block isolation. Recheck full-field
   cutoff invariance on Verstappen rows since S1 sampled Pérez.
3. Implement the two-input teammate pit context block from the study plan.
   Use the historical race roster and completed field laps at the focal
   cutoff. Cover teammate changes between races, other teams, generated and
   future rows, closed and open time boundaries, missing history and
   full-field truncation. Preserve the original 15-column path and keep
   the expanded feature order and artifacts explicit in v2.
4. Fit the four baseline configurations and the two expanded focal
   configurations in docs/single-driver-v2.md on CPU. Use 2024 for AP
   early stopping and threshold selection. Freeze all six fits, thresholds
   and hashes before scoring 2025 rounds 1–12 once on identical Verstappen
   keys. Report eligible race and row coverage after applying the fixed rules.
   Publish per-race and aggregate metrics, paired race-bootstrap
   intervals for specialization and both feature ablations, and one-to-one
   alert episode results including early, on-time and late counts, errors,
   false alarms and misses. Unit-test timing before scoring. Use one seed
   and one configuration per fit. Follow the D8 leakage audit before
   reporting any result that triggers its alarm. Describe the 2025 block as
   historical because v1 used it for validation.
5. Save the frozen protocol, inputs, checks and aggregate evidence under
   tracked reports/single-driver-v2/. Use its S2 report as the task PR body.
   Run the offline acceptance checks, open one task PR and observe CI.
   Update PROJECT_STATE.md with actual refs, report state and one tracked
   next executor brief based on the observed baseline and ablation results.
   Group the next related implementation, verification and reporting steps
   in one card with a bounded acceptance scope.

Treat any later untouched final evaluation and any change of cohort as team
decisions. Use the S1 evidence if a proposed change needs approval.
