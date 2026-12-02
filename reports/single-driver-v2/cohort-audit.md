# S1 training-only cohort audit

**Recommendation: Sergio Pérez at Red Bull** (`sergio-perez`, `red-bull`).
He ties for the most usable races (52) and has the most labelled tyre
changes among the tied candidates (91 across 2,837 usable laps).
He has 68 Red Bull grid entries and zero other-team entries in 2022–2024.
The roster shows zero Pérez–Red Bull entries in both 2025 evaluation blocks.
For S2, Alek selected Max Verstappen at Red Bull to support a later-season
comparison. This table records the original coverage ranking.
[S2 decision and protocol](../../docs/single-driver-v2.md)

## Inputs and reproduction

The verified [data-v1 release](https://github.com/lyskawson/f1-pitstop/releases/tag/data-v1)
contains 92 races and 101,290 raw rows. Its tarball SHA-256 is
`f30bff5fdaa6c280203483e878ca1e4c9189761e7471b6e8a83d74d93e09c410`.
The manifest is byte-identical to [the tracked data manifest](../../manifests/data.json).
FastF1 3.9.0a0 exported the following files from the human-populated timing
cache at producer revision `e96ae051380b927f20017dfb98f411f0a3ffe38e`.

| Payload | Contents |
| --- | --- |
| `laps.parquet` | Car number, lap key and end time, pace, pit-in/out markers, stint, tyre age/compound, position, status, accuracy and generated-row flags |
| `events.json` | Season, round, race name, reported final planned lap count and v1 rule flag |
| `lap_count_evidence.json` | Session-time announcements of the planned race length |
| `track_status.parquet` | Session-time track status changes |
| `race_control.parquet` | UTC race-control messages and message fields |

The snapshot lacks canonical driver/team IDs, weather, track coordinates, live
timing interval streams and individual tyre-set IDs. Race control can help
interpret a penalty. A message's lap number alone cannot confirm the exact
visit or establish that a tyre set stayed on the car.

The [versioned roster](../../manifests/driver-team-v1.csv) projects season,
round, historical car number, driver ID and constructor ID from
`f1db-races-starting-grid-positions.csv`, joined to snapshot events by season
and round. Each of the 1,826 raw race/car keys in the verified manifest has
one match. The grid has 1,837 entries, including 11 with no raw lap rows.
Grid entries describe roster participation and can include a driver who
recorded no laps. No grid position, penalty, race outcome or other results
field is included. The roster matches by the number used at that event.
Driver IDs remain stable across car-number changes. Constructor IDs retain
the source name and the additional team ID normalizes continuous teams.
AlphaTauri and RB map to Racing Bulls, and Alfa Romeo and Kick Sauber map
to Sauber, following F1DB's `f1db-constructors-chronology.csv`. Actual driver
transfers are distinct pairs. [F1DB v2025.24.0](https://github.com/f1db/f1db/releases/tag/v2025.24.0) ·
[F1DB data license, CC BY 4.0](https://github.com/f1db/f1db/blob/v2025.24.0/LICENSE)

The source release commit is `d9477e2d1cd344127ce3029e7b1e039e939ccfd6`.
The [CSV source archive](https://github.com/f1db/f1db/releases/download/v2025.24.0/f1db-csv.zip)
has SHA-256 `81141123c1df97c65a3fa676eff090599125dbf6dfb0e35978607a5cc5c65bad`.
Keep the source archive in ignored storage. The projected roster is the
tracked metadata needed to reproduce the audit offline.

From the repository root, verify the raw snapshot and reproduce the full
[candidate table and aggregate evidence](cohort-audit.json).

```sh
uv --no-cache run --offline --no-sync pitstop verify-data --manifest data/raw/v1/manifest.json
uv --no-cache run --offline --no-sync python notebooks/s1_cohort_audit.py > /tmp/s1-cohort-audit.json
cmp /tmp/s1-cohort-audit.json reports/single-driver-v2/cohort-audit.json
```

With a copy of the source archive, rerun the script using
`--f1db data/metadata-source/f1db-csv.zip` to validate its hash and prove
that the grid projection reproduces the tracked roster. Underlying archive
acquisition is a one-time step. The audit and tests run offline.

## Ranking and coverage

Ranking uses the v1 train races (2022–2024). Sort by usable races, labelled
positive stops and usable rows, all descending, then by ascending
`(driver_id, team_id)`. Take the highest-ranked candidate with at least one
labelled positive. A usable race has at least one usable row. This prioritizes
independent race coverage, then evidence about the rare target, then number
of laps. The script ranks before querying held-out grid participation.

The audit reads only training laps into D3 exclusions, D2 label construction
and feature checks. It computes the v1 feature vector on the full field of
each retained race, including real laps from excluded pairs. It requires a
feature row for every accepted label. The snapshot verifier checks all
payload bytes and raw coverage independently. No 2025 outcomes enter the
audit. There are 68 training races and 74,601 raw rows. After D3, 53 races
provide 56,964 real retained-pair feature rows. D2 leaves 55,797 usable rows
with 1,706 positives across 34 ranked driver/team candidates.

| Rank | Driver | Team | Grid entries | Usable races | Positive stops | Usable rows | D3 omitted rows | Generated rows omitted after D3 | Label omissions |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Sergio Pérez | Red Bull | 68 | 52 | 91 | 2,837 | 769 | 5 | 58 |
| 2 | George Russell | Mercedes | 68 | 52 | 90 | 2,979 | 883 | 2 | 56 |
| 3 | Lando Norris | McLaren | 68 | 52 | 89 | 2,899 | 1,007 | 3 | 57 |
| 4 | Lance Stroll | Aston Martin | 67 | 52 | 89 | 2,768 | 836 | 4 | 59 |
| 5 | Max Verstappen | Red Bull | 68 | 52 | 88 | 2,919 | 1,010 | 1 | 58 |
| 6 | Zhou Guanyu | Sauber | 68 | 52 | 88 | 2,790 | 798 | 2 | 63 |
| 7 | Charles Leclerc | Ferrari | 68 | 52 | 83 | 2,873 | 820 | 2 | 58 |
| 8 | Valtteri Bottas | Sauber | 68 | 51 | 81 | 2,728 | 939 | 7 | 57 |
| 9 | Alexander Albon | Williams | 67 | 50 | 91 | 2,716 | 619 | 2 | 60 |
| 10 | Kevin Magnussen | Haas | 66 | 50 | 87 | 2,789 | 696 | 4 | 56 |

| Pérez at Red Bull | Grid entries | Usable races | Positive stops | Usable rows |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 22 | 17 | 29 | 898 |
| 2023 | 22 | 17 | 30 | 918 |
| 2024 | 24 | 18 | 32 | 1,021 |
| Total | 68 | 52 | 91 | 2,837 |

Of the 3,669 Pérez raw rows, D3 removes 769 rows from 15 races
(10 red flag and 9 wet, with overlap). There are zero pair-level exclusions
in retained races. After removing five FastF1-generated rows, D2 omits
52 rows with missing target laps, two with missing exit laps and four with
an unconfirmed continuous-tyre visit. The usable rows have no raw missing
Stint, Compound, TyreLife, Position or TrackStatus, and 37 have no raw LapTime.
There are 376 rows marked inaccurate. The v1 forward-fill and leading-pace
rules are applied during feature computation. The JSON gives omissions,
per-season coverage, observed constructor names and raw-input missingness
on usable rows for each candidate.

## Field and cutoff checks

Each of 200 seeded Pérez training cutoffs reproduced all 15 features when
only rows finished by his `Time(t)` and the lap-count announcements known by
then were supplied. Pit-in timestamps later than the cutoff were masked.
Absolute tolerance was `1e-6`. Supplying only Pérez's raw rows changes
`lap_time_rel` on 2,742 usable rows, `gap_ahead` on 2,657, `gap_behind` on
2,745 and `rival_pits_2` on 1,369. Select the focal sample keys after building
context from the full time-bounded field. This check covers the timestamps
in the normalized snapshot. Field-by-field upstream publication delays
remain unmeasured.
