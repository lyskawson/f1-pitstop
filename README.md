# F1 pit stop prediction

Predict next-lap tyre stops from information available at the end of the current lap.

Python 3.12 and uv are required. The pipeline includes offline data preparation,
model training and evaluation, and a Streamlit demonstration.

The current research direction is a single-driver/team study with causal
whole-field context. Start with [PROJECT_STATE.md](PROJECT_STATE.md)
and the [v2 study plan](docs/single-driver-v2.md).

```sh
uv sync --locked --extra train
uv run pitstop --help
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Read the [decisions](docs/decisions.md), [project plan](docs/plan.md),
[contracts](docs/contracts.md), and [runbook](docs/runbook.md).

To continue with an AI orchestrator, use the
[team handoff prompt](docs/handoff/START_ORCHESTRATOR.txt).
