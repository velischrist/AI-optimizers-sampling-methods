# Full-evaluation noise reference

Requires pinned GEPA; no model calls:

```bash
python experiments/noise_reference/pareto_noise.py
```

Expected rounded parent TV: 0.250 for the repeated-rollout matrix, 0.241 for the fitted
live-data world. Pools contain 11 candidates, with 300 draws. `bench.py` loads observations;
`synth.py` fits item, candidate, and candidate–item effects. The second figure is a modeled
reference, not independent measured repeats of every live candidate. Fitting may take several minutes.
