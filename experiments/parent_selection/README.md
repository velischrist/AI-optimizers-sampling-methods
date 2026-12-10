# Winner agreement and parent selection

Requires the pinned GEPA dependency in the root README; no model calls.

```bash
python experiments/parent_selection/replay.py data/parent_trajectories.json --draws 50
```

The script writes `outputs/parent_selection.json`. The immutable reference is
`results/reference/parent_selection.json`. Use the `production core:` rows
for the paper: hybrid cost about 0.57 of full, winner agreement 83.5%, parent TV about 0.20.
The numerical cores are shared with the live evaluators.

Four trajectories contain 11–12 candidates with actual parent links and 300 scores each.
Confirmation is disabled because another pass would reuse the same measurement.
Parent TV compares GEPA's Pareto parent distribution from estimated and complete scores.
Replay cannot measure the effect of those estimates on future proposals.

`extract.py` can reconstruct trajectories from trusted original GEPA run directories.
It reads Python pickle state; use it only on your own trusted run artifacts.
