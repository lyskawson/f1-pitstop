# N2b — Experiment 2, Stage B: fine-tuning the Stage A networks for Verstappen

Folds and selection only. Test split (2025 rounds 13–24): `prepare` and the
dry run read the v1 files, which hold all splits, and dropped the test rows by
`row_id` right after reading; no test lap, input, label, score or v1 test
prediction was used, and the race-situation inputs were not computed for those
races. The freeze `status` says "the test split was not read"; this sentence is
the precise statement. Design:
[D13](../../docs/decisions.md#d13--experiment-2-design-n2). Brief:
[N2b](../../docs/handoff/prompts/N2b-verstappen-fine-tuning.md). Test
protocol: [N2-test-protocol.md](N2-test-protocol.md).

Sources of every number below (tracked byte copies):

- [N2b-inputs.json](N2b-inputs.json) = `data/processed/v2/n2/n2b/inputs.json`
  (fold rows, fold scaling and input checks)
- [N2b-smoke.json](N2b-smoke.json) = `runs/v2/n2/n2b/smoke.json`
- [N2b-selection.json](N2b-selection.json) = `runs/v2/n2/n2b/selection.json`
  (curves, chosen E and threshold, pooled, per-fold and fold-4 values)
- [N2b-freeze.json](N2b-freeze.json): hashes of fold outputs, final models,
  thresholds, selection and this protocol
- Fit times: `runs/v2/n2/n2b/folds/*/*/done.json`, hashed in the freeze.

Seed means are plain means of the per-seed values and are descriptive only.

## What Stage B does

- **Start:** the nine frozen Stage A networks (N2a, k = 3; MLP, GRU, TCN,
  seeds 42–44), each with its own seed.
- **Rows:** Max Verstappen's v1 rows (race-specific roster identity, v1
  eligibility): 60 races, 3,401 laps, 103 tyre changes in 2022 to 2025 rounds
  1–12. Inputs, scaling and windows are those of Stage A.
- **Fine-tuning:** the Stage A configs (v1 final configs) with one tenth of
  their learning rate, a fresh AdamW optimizer, the same batch size, loss and
  clipping, every layer trained, no early stopping inside a fit.
- **Folds (D13, leave one season out):**

  | Fold | Pretraining (all drivers) | Fine-tune on Verstappen | Validate on Verstappen |
  | --- | --- | --- | --- |
  | 1 | 2023, 2024, 2025 r1–12: 48,761 laps | 44 races, 2,485 laps | 2022: 16 races, 916 laps, 30 changes |
  | 2 | 2022, 2024, 2025 r1–12: 48,513 laps | 43 races, 2,444 laps | 2023: 17 races, 957 laps, 30 changes |
  | 3 | 2022, 2023, 2025 r1–12: 45,565 laps | 41 races, 2,355 laps | 2024: 19 races, 1,046 laps, 28 changes |
  | 4 | Stage A network (2022–2024) | 52 races, 2,919 laps | 2025 r1–12: 8 races, 482 laps, 15 changes |

  Folds 1–3 pretrain new all-driver networks with the Stage A configs for the
  Stage A stopping epoch of the same seed (MLP 13/16/11, GRU 13/12/15, TCN
  6/12/14 for seeds 42/43/44), with output bias at the log-odds of the fold's
  pretraining rows.
- **Fold scaling:** in folds 1–3 every standardized input (the 9 scaled v1
  inputs and the 2 race-situation inputs) is refitted on that fold's
  all-driver pretraining rows. The Stage A statistics include 2022–2024, so
  keeping them would let folds 1–3 see the validated season. One-hot and flag
  inputs stay as they are; padded window steps stay zero. Raw values are
  recovered by inverting the Stage A scaling in float64.
- **Scoring:** each fold's validation rows after every fine-tuning epoch,
  0 (no fine-tuning, the pretrained network) to 30.
- **Selection (fixed in `configs/v2/n2b.yaml` before any fit):** for each
  network and seed, E = the epoch with the highest AP on the pooled
  out-of-fold rows of the four folds (ties to the smaller E); then the
  threshold with the maximum pooled lap F1 at E (ties to the larger
  threshold).
- **Final model:** the Stage A network fine-tuned on all 3,401 Verstappen
  rows for E epochs (E = 0 leaves the Stage A weights unchanged). Its
  threshold comes from the fold models, not from the final model.

## Checks

- The fixed-epoch training loop reproduces the frozen Stage A weights
  exactly (`torch.equal` on every tensor) for MLP, GRU and TCN seed 42
  ([N2b-smoke.json](N2b-smoke.json)); a unit test checks the same against
  `train.fit_torch` on synthetic data.
- Fine-tuning epoch 0 equals the Stage A scores; fold 4 epoch 0 reproduces
  the saved Stage A Verstappen AP of N2a-validation.json for all nine runs.
- The test-time input construction (v1 rows + `race_situation` + frozen
  Stage A scaler) rebuilds the Stage A tabular and window arrays exactly.
- No fold trains (pretraining or fine-tuning) on its validated season, and no
  row has the test split (asserted per fold; unit tests). Rescaling round
  trips are unit-tested with different statistics.
- D8 on the pooled out-of-fold rows (E and 0) and on every fold at E, in the
  overall, green, SC/VSC and special-rule groups: no AP or lap F1 above 0.6, so
  no leak audit was required.

## Results on the folds

### Pooled out-of-fold values (4 folds, 60 races, 3,401 laps, 103 changes)

| network | seed | E | threshold | AP at E | AP 95% | AP at E = 0 | lap F1 | detected | timely | early | late | false alarms / race |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mlp | 42 | 0 | 0.1165 | 0.166 | [0.144, 0.206] | 0.166 | 0.257 | 31 | 21 | 14 | 2 | 0.77 |
| mlp | 43 | 4 | 0.1023 | 0.148 | [0.131, 0.178] | 0.147 | 0.249 | 31 | 23 | 12 | 2 | 0.83 |
| mlp | 44 | 5 | 0.1547 | 0.160 | [0.143, 0.205] | 0.158 | 0.259 | 24 | 18 | 9 | 2 | 0.38 |
| gru | 42 | 10 | 0.1736 | 0.175 | [0.145, 0.233] | 0.166 | 0.256 | 30 | 18 | 16 | 5 | 0.67 |
| gru | 43 | 0 | 0.1749 | 0.167 | [0.147, 0.209] | 0.167 | 0.267 | 33 | 18 | 16 | 4 | 0.72 |
| gru | 44 | 2 | 0.1124 | 0.167 | [0.138, 0.212] | 0.164 | 0.240 | 30 | 20 | 17 | 4 | 0.95 |
| tcn | 42 | 0 | 0.0906 | 0.163 | [0.138, 0.207] | 0.163 | 0.244 | 32 | 20 | 15 | 6 | 0.78 |
| tcn | 43 | 0 | 0.1274 | 0.151 | [0.121, 0.197] | 0.151 | 0.248 | 40 | 26 | 25 | 4 | 0.88 |
| tcn | 44 | 0 | 0.1412 | 0.146 | [0.125, 0.184] | 0.146 | 0.250 | 35 | 22 | 19 | 6 | 0.80 |

### Stage A analogue: pooled out-of-fold at E = 0 with the same fold threshold

| network | seed | lap F1 | detected | timely | false alarms / race |
| --- | --- | --- | --- | --- | --- |
| mlp | 42 | 0.257 | 31 | 21 | 0.77 |
| mlp | 43 | 0.237 | 30 | 21 | 0.93 |
| mlp | 44 | 0.250 | 25 | 19 | 0.52 |
| gru | 42 | 0.252 | 33 | 21 | 0.68 |
| gru | 43 | 0.267 | 33 | 18 | 0.72 |
| gru | 44 | 0.239 | 32 | 21 | 0.98 |
| tcn | 42 | 0.244 | 32 | 20 | 0.78 |
| tcn | 43 | 0.248 | 40 | 26 | 0.88 |
| tcn | 44 | 0.250 | 35 | 22 | 0.80 |

### Pooled out-of-fold AP per fine-tuning epoch

| epoch | mlp_s42 | mlp_s43 | mlp_s44 | gru_s42 | gru_s43 | gru_s44 | tcn_s42 | tcn_s43 | tcn_s44 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | **0.1664** | 0.1465 | 0.1583 | 0.1659 | **0.1668** | 0.1643 | **0.1626** | **0.1510** | **0.1462** |
| 1 | 0.1664 | 0.1457 | 0.1575 | 0.1666 | 0.1657 | 0.1650 | 0.1616 | 0.1475 | 0.1437 |
| 2 | 0.1655 | 0.1468 | 0.1576 | 0.1676 | 0.1634 | **0.1674** | 0.1613 | 0.1447 | 0.1409 |
| 3 | 0.1650 | 0.1472 | 0.1578 | 0.1687 | 0.1629 | 0.1667 | 0.1596 | 0.1441 | 0.1402 |
| 4 | 0.1643 | **0.1482** | 0.1595 | 0.1688 | 0.1638 | 0.1673 | 0.1583 | 0.1433 | 0.1397 |
| 5 | 0.1646 | 0.1469 | **0.1599** | 0.1735 | 0.1636 | 0.1670 | 0.1583 | 0.1439 | 0.1388 |
| 6 | 0.1645 | 0.1461 | 0.1599 | 0.1733 | 0.1634 | 0.1660 | 0.1577 | 0.1442 | 0.1384 |
| 7 | 0.1646 | 0.1459 | 0.1599 | 0.1737 | 0.1636 | 0.1664 | 0.1565 | 0.1453 | 0.1382 |
| 8 | 0.1647 | 0.1447 | 0.1591 | 0.1739 | 0.1632 | 0.1659 | 0.1556 | 0.1452 | 0.1381 |
| 9 | 0.1645 | 0.1450 | 0.1589 | 0.1745 | 0.1641 | 0.1652 | 0.1556 | 0.1463 | 0.1375 |
| 10 | 0.1643 | 0.1449 | 0.1591 | **0.1755** | 0.1647 | 0.1655 | 0.1558 | 0.1461 | 0.1366 |
| 11 | 0.1640 | 0.1452 | 0.1590 | 0.1751 | 0.1643 | 0.1646 | 0.1558 | 0.1465 | 0.1361 |
| 12 | 0.1633 | 0.1456 | 0.1582 | 0.1743 | 0.1634 | 0.1647 | 0.1552 | 0.1456 | 0.1358 |
| 13 | 0.1627 | 0.1451 | 0.1579 | 0.1751 | 0.1637 | 0.1644 | 0.1543 | 0.1463 | 0.1356 |
| 14 | 0.1628 | 0.1451 | 0.1581 | 0.1751 | 0.1635 | 0.1638 | 0.1531 | 0.1460 | 0.1353 |
| 15 | 0.1627 | 0.1452 | 0.1581 | 0.1749 | 0.1639 | 0.1629 | 0.1541 | 0.1465 | 0.1351 |
| 16 | 0.1629 | 0.1447 | 0.1583 | 0.1691 | 0.1647 | 0.1607 | 0.1527 | 0.1467 | 0.1354 |
| 17 | 0.1632 | 0.1452 | 0.1569 | 0.1689 | 0.1627 | 0.1618 | 0.1531 | 0.1474 | 0.1346 |
| 18 | 0.1632 | 0.1457 | 0.1566 | 0.1660 | 0.1633 | 0.1622 | 0.1526 | 0.1460 | 0.1338 |
| 19 | 0.1630 | 0.1451 | 0.1568 | 0.1638 | 0.1637 | 0.1621 | 0.1522 | 0.1458 | 0.1335 |
| 20 | 0.1630 | 0.1450 | 0.1569 | 0.1633 | 0.1628 | 0.1622 | 0.1532 | 0.1455 | 0.1342 |
| 21 | 0.1628 | 0.1450 | 0.1565 | 0.1636 | 0.1628 | 0.1612 | 0.1524 | 0.1468 | 0.1338 |
| 22 | 0.1629 | 0.1452 | 0.1569 | 0.1628 | 0.1626 | 0.1597 | 0.1524 | 0.1462 | 0.1329 |
| 23 | 0.1625 | 0.1447 | 0.1575 | 0.1626 | 0.1623 | 0.1602 | 0.1524 | 0.1469 | 0.1330 |
| 24 | 0.1620 | 0.1451 | 0.1575 | 0.1629 | 0.1625 | 0.1601 | 0.1516 | 0.1462 | 0.1332 |
| 25 | 0.1614 | 0.1451 | 0.1573 | 0.1624 | 0.1611 | 0.1599 | 0.1512 | 0.1476 | 0.1332 |
| 26 | 0.1613 | 0.1453 | 0.1571 | 0.1617 | 0.1604 | 0.1589 | 0.1497 | 0.1467 | 0.1325 |
| 27 | 0.1613 | 0.1453 | 0.1571 | 0.1608 | 0.1604 | 0.1588 | 0.1484 | 0.1465 | 0.1325 |
| 28 | 0.1604 | 0.1446 | 0.1570 | 0.1601 | 0.1608 | 0.1589 | 0.1479 | 0.1462 | 0.1323 |
| 29 | 0.1607 | 0.1446 | 0.1569 | 0.1592 | 0.1607 | 0.1596 | 0.1480 | 0.1479 | 0.1319 |
| 30 | 0.1604 | 0.1450 | 0.1562 | 0.1593 | 0.1607 | 0.1575 | 0.1471 | 0.1490 | 0.1320 |

### Per fold: AP at E = 0 and at E

| network | seed | fold1 (2022) | fold2 (2023) | fold3 (2024) | fold4 (2025) |
| --- | --- | --- | --- | --- | --- |
| mlp | 42 | 0.173 → 0.173 | 0.168 → 0.168 | 0.210 → 0.210 | 0.193 → 0.193 |
| mlp | 43 | 0.155 → 0.156 | 0.163 → 0.164 | 0.180 → 0.181 | 0.191 → 0.188 |
| mlp | 44 | 0.162 → 0.165 | 0.170 → 0.177 | 0.186 → 0.188 | 0.272 → 0.287 |
| gru | 42 | 0.170 → 0.170 | 0.192 → 0.202 | 0.218 → 0.210 | 0.228 → 0.231 |
| gru | 43 | 0.176 → 0.176 | 0.197 → 0.197 | 0.251 → 0.251 | 0.168 → 0.168 |
| gru | 44 | 0.170 → 0.159 | 0.182 → 0.184 | 0.270 → 0.273 | 0.166 → 0.197 |
| tcn | 42 | 0.132 → 0.132 | 0.164 → 0.164 | 0.245 → 0.245 | 0.225 → 0.225 |
| tcn | 43 | 0.137 → 0.137 | 0.148 → 0.148 | 0.235 → 0.235 | 0.173 → 0.173 |
| tcn | 44 | 0.147 → 0.147 | 0.134 → 0.134 | 0.220 → 0.220 | 0.260 → 0.260 |

Rows per fold (Verstappen): fold1 2022: 16 races, 916 laps, 30 changes; fold2 2023: 17 races, 957 laps, 30 changes; fold3 2024: 19 races, 1046 laps, 28 changes; fold4 2025: 8 races, 482 laps, 15 changes.

### Fold 4 (2025 rounds 1–12, Verstappen): v1, Stage A and the fold-4 Stage B model

Each side at its own threshold: v1 and Stage A at their all-driver validation thresholds, Stage B at the pooled fold threshold.

| network | seed | AP v1 | AP Stage A | AP Stage B (fold 4) | lap F1 v1 / A / B | event k=1 false alarms / race v1 / A / B | U1 timely A / B | U1 false alarms / race A / B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mlp | 42 | 0.202 | 0.193 | 0.193 | 0.207 / 0.312 / 0.333 | 1.12 / 1.25 / 2.12 | 5 / 6 of 15 | 0.38 / 0.50 |
| mlp | 43 | 0.201 | 0.191 | 0.188 | 0.256 / 0.267 / 0.324 | 2.00 / 1.12 / 1.75 | 3 / 5 of 15 | 0.25 / 0.50 |
| mlp | 44 | 0.182 | 0.272 | 0.287 | 0.242 / 0.303 / 0.222 | 1.50 / 1.38 / 1.00 | 4 / 3 of 15 | 0.38 / 0.25 |
| gru | 42 | 0.177 | 0.228 | 0.231 | 0.241 / 0.270 / 0.286 | 3.75 / 1.75 / 1.50 | 4 / 4 of 15 | 0.50 / 0.38 |
| gru | 43 | 0.221 | 0.168 | 0.168 | 0.261 / 0.267 / 0.294 | 0.62 / 2.38 / 1.62 | 6 / 5 of 15 | 0.50 / 0.75 |
| gru | 44 | 0.200 | 0.166 | 0.197 | 0.350 / 0.304 / 0.292 | 2.00 / 2.50 / 2.62 | 6 / 6 of 15 | 0.62 / 0.62 |
| tcn | 42 | 0.144 | 0.225 | 0.225 | 0.204 / 0.235 / 0.321 | 3.25 / 1.38 / 3.00 | 4 / 5 of 15 | 0.25 / 0.38 |
| tcn | 43 | 0.160 | 0.173 | 0.173 | 0.208 / 0.316 / 0.280 | 3.12 / 3.50 / 3.00 | 8 / 6 of 15 | 0.50 / 0.38 |
| tcn | 44 | 0.226 | 0.260 | 0.260 | 0.357 / 0.378 / 0.400 | 1.00 / 1.62 / 1.75 | 5 / 6 of 15 | 0.38 / 0.50 |

### Seed means (descriptive)

| network | pooled AP at E | pooled AP at 0 | pooled timely rate | pooled U1 false alarms / race | fold 4 AP v1 / A / B |
| --- | --- | --- | --- | --- | --- |
| mlp | 0.158 | 0.157 | 0.201 | 0.66 | 0.195 / 0.218 / 0.223 |
| gru | 0.170 | 0.166 | 0.181 | 0.78 | 0.199 / 0.187 / 0.199 |
| tcn | 0.153 | 0.153 | 0.220 | 0.82 | 0.177 / 0.220 / 0.220 |

## Chosen epochs and thresholds, with reasons

| network | E (seeds 42 / 43 / 44) | threshold (42 / 43 / 44) |
| --- | --- | --- |
| MLP | 0 / 4 / 5 | 0.1165 / 0.1023 / 0.1547 |
| GRU | 10 / 0 / 2 | 0.1736 / 0.1749 / 0.1124 |
| TCN | 0 / 0 / 0 | 0.0906 / 0.1274 / 0.1412 |

- **E** is where the pooled out-of-fold AP peaks. Five of nine runs (MLP s42,
  GRU s43, all TCN) peak at E = 0: **fine-tuning did not help them**, and their
  Stage B model is the Stage A network with a new threshold. Where E > 0 the
  gain in pooled AP is at most +0.009 (GRU s42, 0.166 → 0.175); the curves are
  flat or falling after a few epochs, and every TCN curve stays below its
  epoch-0 value from epoch 1 on.
- **Thresholds** maximize pooled lap F1 at E over 60 races. They are the main
  change against Stage A: the Stage A thresholds were chosen for all drivers
  on 10 races. With the fold thresholds the pooled out-of-fold U1 false
  alarms are 0.38–0.95 per race; only MLP s44 is within the U1 limit of 0.5.

## Reading

- **Fine-tuning for one driver adds little.** Seed-mean pooled AP at E vs at
  0: MLP 0.158 vs 0.157, GRU 0.170 vs 0.166, TCN 0.153 vs 0.153.
- **Fold 4 (2025 rounds 1–12)** is the only fold where Stage A and v1 have
  out-of-sample Verstappen values. v1 trained on 2022–2024, so v1 cannot be
  shown on folds 1–3. Seed-mean AP v1 / Stage A / Stage B: MLP 0.195 / 0.218 /
  0.223, GRU 0.199 / 0.187 / 0.199, TCN 0.177 / 0.220 / 0.220. These are 8 races
  and 15 changes; N2a found no resolved Stage A difference there.
- No claim is made from these values; the one test (after approval) applies
  the U1 rules of the protocol.

## Limits

- k and the Stage A stopping epochs and thresholds were chosen on all-driver
  2025 rounds 1–12, which is fold 4's validated season (it includes
  Verstappen's 8 validation races).
- Folds 1–3 reuse the Stage A stopping epochs, which were found on a network
  that had trained on those folds' validated seasons; only the epoch count
  carries over, not the weights.
- Training on later seasons to validate an earlier one is accepted by D13
  (one set of technical regulations, 2022–2025).
- The threshold is chosen on the fold models and transferred to a final model
  fine-tuned on more rows (all four blocks).
- 103 changes over 60 races are still few: the pooled AP intervals are about
  ±0.03 wide.

## Resources (CPU, macOS arm64, `OMP_NUM_THREADS=1`)

- prepare 3.3 s (fold inputs; peak 1,017 MiB); smoke 2.9 min (Stage A
  reproduction, TCN 152.7 s).
- 36 fold fits: 2,762 s in total (TCN 2,584 s, GRU 170 s, MLP 8.5 s); peak
  670 MiB. Selection 146.3 s. Final models: under 1 s each.

## Test path dry run

After the freeze, the test scoring code ran once on 2025 rounds 1–12 in a
temporary folder (`n2b dry-run`), with no approval, no marker and no v1 test
file ([N2b-dry-run.json](N2b-dry-run.json)): 10,415 all-driver laps, 482
Verstappen laps in 8 races, 36 comparisons (27 Verstappen U1, 9 all-driver
AP), 178.5 s. Stage B values there mean nothing, because Stage B trained on
these rows. A second run of the same function, read by a scratch script
([N2b-dry-run-check.json](N2b-dry-run-check.json)), compared its values with
N2a-validation.json: the Stage A and v1 summaries (all drivers and Verstappen,
all nine runs) are identical (maximum difference 0.0), the five E = 0 Stage B
models have exactly the Stage A Verstappen AP, and no outcome is undefined.

## Next

Stop at the test gate (see [N2-test-protocol.md](N2-test-protocol.md)): one
scoring of Stage A and Stage B on 2025 rounds 13–24 needs explicit human
approval.
