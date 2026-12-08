TASK U4 (DRAFT) — Score the locked experiment 2 test block once

**Do not start without explicit human approval under D4.** This draft
becomes active only after a human has committed the approval file below
through a merged PR. An executor never writes or edits that file.

Read AGENTS.md, PROJECT_STATE.md, decisions D2–D4 and D8, the AGREED
[U1 protocol](../../../reports/single-driver-v2/U1-protocol.md),
[U2-freeze.json](../../../reports/single-driver-v2/U2-freeze.json) and
[U3.md](../../../reports/single-driver-v2/U3.md). Verify live Git and open
PRs. Restore the frozen artifacts if they are missing: extract the
`runs-v2-s2s3` release archive at the repository root, after checking its
SHA-256 against `U2-freeze.json`.

## Approval file (human-written)

Path: `reports/single-driver-v2/U4-approval.json`, committed on main:

```json
{
  "block": "test",
  "reference": "<who approved, when and where; for example the team chat message>",
  "freeze_sha256": "<SHA-256 of reports/single-driver-v2/U2-freeze.json>",
  "approved_by": ["<name>", "<name>", "<name>"]
}
```

The runner refuses a file that is untracked, modified, unbound to the
freeze, or has an empty `reference`.

## Single run

Create branch `codex/u4-score-test` from the main commit that holds the
approval. On a clean tree, with `uv sync --locked --extra train --group app`:

```sh
OMP_NUM_THREADS=1 uv run python -m pitstop.u3 check --block test --approval reports/single-driver-v2/U4-approval.json
OMP_NUM_THREADS=1 uv run python -m pitstop.u3 score --block test --approval reports/single-driver-v2/U4-approval.json
```

Run `score` exactly once. If it fails after the marker
`runs/v2/u3/test.started.json` exists, do not delete the marker and do not
rerun. Report the exact error and the marker contents to the team.

## Report

- Copy `runs/v2/u3/test/result.json` to `reports/single-driver-v2/U4-test.json`
  and the marker to `U4-test-started.json`.
- Write `reports/single-driver-v2/U4.md`:
  - eligibility counts, recorded before scoring;
  - each comparison's outcome under the U1 table, with its 97.5% interval;
  - candidate false alarms per race and any D8 halt;
  - every secondary measure, with 95% intervals;
  - special-rule races reported separately;
  - unresolved-visit counts;
  - deviations, if any.
- A tie is reported as a tie. State the residual contamination risk: the
  team had seen the v1 test results on these races before the study.
- Update PROJECT_STATE.md, open one PR and observe CI. Commit no runs or
  data.
