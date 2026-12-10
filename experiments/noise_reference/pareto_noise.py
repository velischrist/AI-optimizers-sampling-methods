"""Noise floor for GEPA's Pareto parent distribution: two independent *full* evaluations of the same
candidates. If full-vs-full distance is as large as a sampler's distance, the sampler's distortion is
within what rollout noise already does to GEPA.

A : 21 candidates x 300 items x 10 real rollouts (GEPA artifact HotpotQA retrieval program).
Bw: world model fitted to the live Qwen3-8B mid runs (race_bench/synth.py), two Bernoulli draws per cell.
Pools of 11 candidates (as in the live full runs), 300 draws.
"""
import sys
from pathlib import Path
import numpy as np
BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'parent_selection'))
from replay import parent_probs
import bench

def tv(a, b):
    return 0.5 * np.abs(parent_probs(a) - parent_probs(b)).sum()

def lost(a, b):
    pa, pb = parent_probs(a), parent_probs(b); return pa[pb == 0].sum()

rng = np.random.default_rng(0); K = 11; R = 300
A = bench.load_A()
r = [(lambda c, j, k: (tv(A.reps[c, :, j], A.reps[c, :, k]), lost(A.reps[c, :, j], A.reps[c, :, k])))(
        rng.choice(A.reps.shape[0], K, replace=False), *rng.choice(10, 2, replace=False)) for _ in range(R)]
print(f"A  full vs full (independent rollouts): TV {np.mean([x[0] for x in r]):.3f}  lost {np.mean([x[1] for x in r]):.3f}")
_, w = bench.load_Bw()
r = []
for _ in range(R):
    P = w.sample(rng)[rng.choice(w.C, K, replace=False)]
    a, b = (rng.random(P.shape) < P).astype(float), (rng.random(P.shape) < P).astype(float)
    r.append((tv(a, b), lost(a, b)))
print(f"Bw full vs full (independent rollouts): TV {np.mean([x[0] for x in r]):.3f}  lost {np.mean([x[1] for x in r]):.3f}")
