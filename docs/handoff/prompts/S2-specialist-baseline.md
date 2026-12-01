TASK S2 — freeze the v2 protocol and run the first specialist comparison

Work in the current f1-pitstop checkout. Read AGENTS.md, PROJECT_STATE.md,
docs/handoff/HANDOFF.md, docs/decisions.md and docs/contracts.md. Verify live
main and PR checks before branching. Start after S1 acceptance. Read
reports/single-driver-v2/S1.md, the cohort-audit Markdown and JSON, and
docs/single-driver-v2.md. Use the existing verified data-v1 and tracked
manifests/driver-team-v1.csv; work offline.

Use the S1 recommendation, Sergio Pérez at Red Bull. Record team agreement
on the proposed v2 protocol before opening the 2024 comparison. Keep the
D2 next-lap tyre-change target and v1 D3 sample eligibility. Freeze exact
race lists: 2022 fit, 2023 early stopping and threshold selection, 2024
one frozen exploratory comparison. 2024 coverage informed cohort selection.
Pérez has no 2025 Red Bull grid entry. Leave the v1 locked test out of S2.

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
   sample/array alignment and race-block isolation.
3. Fit the four fixed comparisons in docs/single-driver-v2.md on CPU.
   Evaluate each on identical Pérez keys. Use 2023 for AP early stopping and
   threshold freeze. Publish per-race and aggregate 2024 metrics, paired
   race-bootstrap uncertainty and the specified one-to-one alert episode
   results including early, on-time and late counts, errors, false alarms
   and misses. Unit-test the timing rule before scoring. Use four fits and
   one seed, with no search grid or new features. Follow the D8 leakage
   audit before reporting any result that triggers its alarm.
4. Save the frozen protocol, inputs, checks and aggregate evidence under
   tracked reports/single-driver-v2/. Use its S2 report as the task PR body.
   Run the offline acceptance checks, open one task PR and observe CI.
   Update PROJECT_STATE.md with actual refs, report state and one tracked
   next executor brief for the first contextual feature ablation.

Treat any later untouched final evaluation and any change of cohort as team
decisions. Use the S1 evidence if a proposed change needs approval.
