"""Aggregate available HotpotQA per-draw evidence, weighting optimizer seeds equally."""
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean
root=Path(__file__).resolve().parents[2]
e=json.loads((root/'results/reference/sampler_comparison.json').read_text())
groups=defaultdict(lambda:defaultdict(list))
for row in e['rows']:groups[row['method']][row['seed']].append(row)
for method,seeds in groups.items():
    out={}
    for key in ('chosen_validation_correct','cost_vs_full','change_recall'):
        value=mean(mean(r[key] for r in rows) for rows in seeds.values())
        out[key]=value
    out['validation_accuracy_percent']=100*out.pop('chosen_validation_correct')/e['validation_tasks']
    print(method,json.dumps(out,sort_keys=True))
