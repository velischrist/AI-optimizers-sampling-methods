"""Extract full-coverage GEPA trajectories (lineage + per-item validation scores) from gepa_state.bin.

Usage: python extract.py OUT.json RUN_DIR [RUN_DIR ...]
Each RUN_DIR is a full-validation run (sampler=full) with engine/gepa_state.bin.
"""
import json, pickle, sys
from pathlib import Path

out, runs = sys.argv[1], sys.argv[2:]
trajs = []
for r in runs:
    st = pickle.load(open(Path(r) / 'engine' / 'gepa_state.bin', 'rb'))
    d = st if isinstance(st, dict) else st.__dict__
    sub, par = d['prog_candidate_val_subscores'], d['parent_program_for_candidate']
    ids = sorted(sub[0])
    assert all(sorted(s) == ids for s in sub), 'every candidate must cover the full validation set'
    parents = []
    for p in par:
        assert len(p) == 1, 'single-parent proposals only (no merge)'
        parents.append(p[0])
    trajs.append(dict(run=Path(r).name, items=[str(i) for i in ids], parents=parents,
                      scores=[[float(s[i]) for i in ids] for s in sub]))
    print(Path(r).name, len(sub), 'candidates', 'parents', parents)
json.dump(trajs, open(out, 'w'))
