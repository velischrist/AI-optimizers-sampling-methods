"""Run all configured arms and seeds sequentially; retain incomplete runs for inspection."""
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
s=json.loads((ROOT/'configs/live_search.json').read_text())
for seed in s['seeds']:
    for arm in s['arms']:
        out=ROOT/'runs'/f'{arm}_s{seed}'
        result=out/'result.json'
        if result.exists() and json.loads(result.read_text()).get('status')=='complete':
            print('Already complete:',out,flush=True)
            continue
        subprocess.run([sys.executable,str(Path(__file__).with_name('run.py')),
                        '--arm',arm,'--seed',str(seed),'--out',str(out)],check=True,cwd=ROOT)
