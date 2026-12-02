# Compute handoff

Use the local CPU for the bounded specialist comparisons. When a measured
resource limit makes a subsequent run impractical, the current executor
records the observation, completed work and the exact remaining command in
PROJECT_STATE.md and a tracked brief under `docs/handoff/prompts/`.

Record the branch, base and runnable commit, device and dependency versions,
split/config/input hashes, run ID and output locations. Link versioned data
and any required checkpoint archive with SHA-256. Identify the last complete
phase or checkpoint, the supported resume command and how to verify it. If
the runner only supports replaying a phase, state which phase to replay.
Preserve the accepted split and freeze conditions on both machines.

The human sends a short message with the repository, branch and brief path.
The teammate verifies those refs and hashes, launches the agent in the
checkout and returns the completed outputs, actual device, logs and checks
through the same task's handoff or PR. Keep data, caches and credentials out
of Git and keep the task on a single branch.
