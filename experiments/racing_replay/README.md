# Racing and fixed-subset replay

From the repository root, after installation:

```bash
mkdir -p outputs
python experiments/racing_replay/round3.py --trials 3000 --out outputs/racing.json
python experiments/racing_replay/discover.py --trials 3000 --out outputs/subsets.json
```

`round3.py` reproduces close-call confirmation; `discover.py` contains the fixed-subset
comparisons. `round2.py` provides shared rollout draws and summaries and retains the
intermediate racing comparison used by this analysis. Reference outputs are in
`results/reference/racing_round*.json`; consult each output's protocol for its trial count.

Trials split 300 items into 150 search and 150 held-out items, with four fully measured
warm-up candidates. Strategies share recorded rollout draws. Regret is measured on the
held-out half, in percentage points. Confirmation uses independent recorded observations.
Expected rounded confirmation result: 73.9 rollouts per challenger, 88.4 including warm-up,
1.61 pp regret. Monte Carlo standard errors describe resampling of this one matrix.
