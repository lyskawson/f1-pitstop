# Frozen S2 protocol

On 2026-12-01 Alek confirmed team agreement in the S2 executor chat to
fit on 2022–2023, select on 2024, and score 2025 rounds 1–12 once on Max
Verstappen at Red Bull. Rounds 13–24 are the locked v1 test and are outside
S2. The historical block was v1 validation.

Follow the [study plan](../../docs/single-driver-v2.md) and
[fixed configuration](../../configs/v2/s2.yaml). The constant uses focal
training prevalence. The all-driver logistic reference uses all admitted
training samples, including the focal driver's rows. Both selection blocks
use identical focal keys for all six fits, with pruning by AP only for the
MLPs and one threshold per model. The six fits use seed 42. There is no
refit on 2024 and no selection using the historical results.

One alert starts each contiguous above-threshold run. Forecast lap is
emission lap plus one. Process labelled stops chronologically in each
race, taking the oldest unused eligible forecast in [stop−2, stop+1].
Offsets −1 and 0 are timely. Report matched offsets, signed and absolute
lap error, misses, unmatched episodes and omissions. Report v1 k=1 and k=2
lap-alarm metrics as well. The three paired comparisons are focal logistic
minus all-driver logistic, teammate logistic minus focal logistic, and
teammate MLP minus focal MLP. Use 1,000 paired race draws at seed 42 and
call intervals spanning zero ties.

Record the exact assigned race lists, source and payload hashes, train-row
identities and scale recipes before fitting. Freeze model, configuration,
threshold and validation prediction hashes before historical inference.
The runner accepts only the 12 designated historical race IDs for that
phase. The snapshot verifier checks all archive payloads without producing
predictions. Source replay uses the tracked v1 manifest and roster.
