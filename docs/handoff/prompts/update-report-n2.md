TASK — Rewrite experiment 2 in the shared report around the networks (N1, N2) and add the paper comparison (R1)

Follow the general rules of the [report brief](update-report.md): Polish
narrative, the existing template and five chapters, results only from
tracked files, technical provenance kept in maintenance files, build and
inspect the PDF, publish to the report remote under the standing
authorization.

Start from `PROJECT_STATE.md`. The report main was
`a8d4aa019958a16171256a1e9fe60b824f336bac` (covers application `4b8600c`,
S1–S3 and U1–U4). Verify the live report remote and integrate teammates'
edits before writing. Resolve accepted application main once and read
files at that SHA. Do not re-run anything.

## Why this update

The report presents experiment 2 as a logistic-regression study (S2, S3,
U4). In a neural-network course that is the wrong centre. On 2026-12-09
arkregiel redirected experiment 2 to the v1 networks (MLP, GRU, TCN) for
Max Verstappen with race-situation inputs ([D13](../decisions.md#d13--experiment-2-design-n2)).
Experiment 1 stays as it is: it is the baseline.

## Sources

- Experiment 2, networks: [N1.md](../../reports/single-driver-v2/N1.md),
  [N1-v1-comparison.md](../../reports/single-driver-v2/N1-v1-comparison.md),
  [N2a.md](../../reports/experiment2-n2/N2a.md),
  [N2b.md](../../reports/experiment2-n2/N2b.md),
  [N2-test-protocol.md](../../reports/experiment2-n2/N2-test-protocol.md),
  [N2.md](../../reports/experiment2-n2/N2.md) and their JSON files.
- Paper comparison: [R1.md](../../reports/paper-replication/R1.md) and its
  JSON files; the paper: Sasikumar A., Leema A. A., Balakrishnan P.,
  "Data-driven pit stop decision support for Formula 1 using deep learning
  models", Frontiers in Artificial Intelligence 8:1673148 (2025),
  doi:10.3389/frai.2025.1673148.
- Dashboard: [runbook](../runbook.md) D1 section and `app/screenshots/`.
- Decisions: D5, D7, D8 and D13 in [decisions](../decisions.md).

## What to change

- **Introduction:** the paper as the starting point. What it reports
  (Bi-LSTM, per-lap F1 0.81, AUC-PR 0.88), and that we ask a harder
  question: a tyre change on the next lap from what is known at the end
  of the current lap.
- **Experiment 2, methods:** restructure around the networks.
  - Short "earlier attempts" paragraph: S1 driver choice (keep),
    S2/S3/U4 logistic models and N1 networks trained from scratch on
    Verstappen only, with their outcomes in one or two sentences each.
  - Main part: N2. Stage A (v1 final networks on all drivers, plus
    `position_gain` and `nearby_rival_pits_2_k`, k chosen as 3 on
    validation). Stage B (fine-tuning on Verstappen, learning rate one
    tenth, leave-one-season-out folds, epoch count and threshold from
    pooled out-of-fold rows).
  - Justify, in plain words, why experiment 2 uses cross-validation and
    experiment 1 does not (D13): the chronological split mirrors real use
    and experiment 1's validation block has about 10,000 laps and 300
    changes; Verstappen has 8 validation races and 15 changes; the folds
    use 60 races and 103 changes; 2022–2025 share one set of technical
    regulations. Name the fold limits listed in N2b.md.
  - The test protocol (U1 rules unchanged, approvals by arkregiel, the
    single-use marker) and the contamination note: the team had seen
    earlier results on these races.
- **Experiment 2, results:** N2a validation, N2b folds (fine-tuning adds
  at most 0.009 AP; five of nine networks keep epoch 0), and the N2 test:
  all drivers 7 of 9 ties; Verstappen 27 of 27 U1 failures on the
  false-alarm limit, no resolved timely difference. Keep the S2/S3/U4
  result sections only as short history or move their key numbers into
  the earlier-attempts paragraph; do not keep them as the main results.
- **New section in Eksperymenty i wyniki:** comparison with the paper
  (R1): design (arms added one element at a time, same split, tested once
  on 2025 rounds 13–24), the step table, and the input-signal check (the
  in-lap shows itself in position and gap changes and in the raw lap
  time). Conclusion: the gap comes from the question asked, not from
  weaker networks.
- **Dashboard section:** describe the D1 app (three Polish tabs, two-panel
  chart with tyre age and `stint_deg`); one or two screenshots as figures.
  Remove the descriptions of the old views.
- **Discussion and conclusions:** update the abstract and conclusions.
  Both experiments are negative or tied on the networks' side, and the
  reason is in the data, not in the method: public timing data show when a
  stop window opens but not the lap a team chooses; models often alarm
  early. Limitations and future work, without numbers: no tyre-wear,
  temperature or team-plan data; `stint_deg` is masked by fuel burn and
  traffic; candidates for future work are circuit-typical stint lengths or
  circuit identity, new/used tyre sets (FreshTyre), track temperature,
  sector times and a fuel-corrected degradation trend.
- **Bibliography:** cite the paper, FastF1 and F1DB (keep the CC BY 4.0
  attribution note). Remove the entries that link to this repository's own
  files and releases (`project`, `findings`, `datav1`, `validation`,
  `test`, `s1`, `s2`, `s3`, `u1`, `u4`) and their `\cite` commands; keep the
  repository URL on the title page. Technical provenance stays in the
  maintenance files.
- Keep experiment 1's text and numbers unchanged except where they must
  refer to the new sections.

## Finish

Update report-state.json, the evidence map and provenance to the exact
application SHA and files used. Build the PDF, inspect every page,
produce the source ZIP, commit and push to the report remote. Return the
report commit, the covered application commit, PDF/ZIP paths, page count,
build and visual results, and the remaining gaps. In the application
repository change only PROJECT_STATE.md, on a branch with a PR.
