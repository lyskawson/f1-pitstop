TASK S3 — Causal tyre-change history for the Verstappen specialist

Start only after the S2 PR merges and the team assigns ownership. Work offline
from updated main in a new branch. Read AGENTS.md, PROJECT_STATE.md, the
handoff, decisions and contracts. Read the S2 protocol, report and tracked
evidence in reports/single-driver-v2/. Verify the live repository and the
accepted data-v1 snapshot before editing.

S2 left specialization and both teammate ablations unresolved on historical
AP and F1. The focal MLP had the highest historical AP and zero matched alert
episodes. Each teammate variant detected one timely stop. Use the same
Max Verstappen / Red Bull cohort and the same race-specific full field.
Treat 2024 as a development block and the 2025 evidence as prior analysis.

1. Audit past pit visits on the 2022–2023 fitting block. Specify when
   the raw in-lap and exact out-lap plus corroborating tyre measurements
   first support a past tyre change. Keep an unresolved visit separate.
   Review the S1 penalty-transit examples and include a reproducible
   case where Stint advances before an actual tyre change is established.
2. Append up to two causal features for confirmed tyre-change count and
   elapsed laps since the latest confirmed change. Predeclare how to handle
   a driver with no evidence of a past change. A confirmation may enter the
   history only once the real out-lap and its evidence have finished by T.
   Preserve existing inputs and target keys. Cover generated and missing
   successors, delayed observation, time boundaries, penalty transits,
   and race/driver resets. Repeat 200 seeded full-field cutoff checks.
3. Fit at most two new CPU models, seed 42, by appending these features
   to the 15-input focal logistic and focal MLP configurations. Preserve the
   2022–2023 fit/2024 selection split, eligibility, optimizer, threshold and
   timing definitions. Compare the variants with the corresponding frozen
   S2 development predictions, reproducing their scores from S2 if needed.
   Report paired race-bootstrap AP and F1 intervals, episode timing and
   false alarms. Keep 2025 rounds 1–12 as already published historical
   evidence and rounds 13–24 locked. Any untouched evaluation is a team
   decision requiring unseen eligible races.
4. Save the input/fit hashes, exact coverage, cutoff checks and aggregate
   development evidence under reports/single-driver-v2/. Open one scoped
   S3 PR, observe CI and update PROJECT_STATE.md with actual refs, decisions,
   checks and the next tracked prompt. Keep v1 and S2 frozen artifacts.
