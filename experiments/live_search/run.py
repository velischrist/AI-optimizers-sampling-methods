"""Run one paper arm on the frozen supplied-context HotpotQA splits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from dataclasses import asdict
from validation_sampling.benchmark import load_benchmark, make_evaluator
from validation_sampling.experiment import ExperimentConfig, RaceConfig, ModelLedger, make_lm, run_experiment

ROOT = Path(__file__).resolve().parents[2]
LOCAL_FIXTURE = ROOT / 'data/hotpot_fixture.json.gz'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/live_search.json')
    p.add_argument('--fixture', type=Path, default=LOCAL_FIXTURE)
    p.add_argument('--arm', choices=['full','race','volatility','hybrid'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    s = json.loads(a.config.read_text())
    if a.fixture.resolve() == LOCAL_FIXTURE:
        manifest = json.loads((ROOT / 'data/manifest.json').read_text())
        expected = next(row['sha256'] for row in manifest['artifacts']
                        if row['path'] == 'data/hotpot_fixture.json.gz')
        if hashlib.sha256(LOCAL_FIXTURE.read_bytes()).hexdigest() != expected:
            raise ValueError('Local HotpotQA fixture differs from the published study.')
    benchmark = load_benchmark(a.fixture,a.limit)
    cfg = ExperimentConfig(budget=s['budget'],sampler=a.arm,seed=a.seed,
        max_proposals=s['max_proposals'],reflection_minibatch_size=s['reflection_minibatch_size'],
        audit_reps=s['audit_reps'],eval_workers=s['workers'][a.arm],race=RaceConfig(**s['race']),topup=s['topup'])
    metadata = dict(settings=s,fixture_sha256=benchmark.fingerprint,
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                      for f in sorted((ROOT/'src').rglob('*.py'))})
    if a.dry_run:
        print(json.dumps(dict(config=asdict(cfg),metadata=metadata,splits={k:len(v) for k,v in benchmark.fixture.items()}),indent=2))
        return
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env',override=False)
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError('Use a fresh output directory; existing runs are never deleted')
    os.environ.setdefault('OPENAI_BASE_URL','http://localhost:11434/v1')
    os.environ.setdefault('OPENAI_API_KEY','ollama')
    os.environ.setdefault('OPENAI_API_BASE',os.environ['OPENAI_BASE_URL'])
    ledger = ModelLedger(a.out)
    def lm(role,tokens):
        return make_lm(s['task_lm'],ledger,role=role,temperature=s['temperature'],max_tokens=tokens,extra=s['lm_extra'])
    task = lm('task',s['max_tokens'])
    reflection = lm('reflection',s['reflection_max_tokens'])
    proposal = lm('reflection',s['proposal_max_tokens'])
    def reflect(prompt):
        return reflection(messages=[{'role':'user','content':prompt}] if isinstance(prompt,str) else prompt)[0]
    def proposer(candidate,reflective_dataset,components_to_update,*,metadata=None):
        prompt = ('Improve this QA instruction from the feedback. Preserve short-answer-only output. '
                  'Return only the replacement instruction.\nInstruction: '+json.dumps(candidate)
                  +'\nFeedback: '+json.dumps(reflective_dataset,default=str)[:16000])
        text = str(proposal(messages=[{'role':'system','content':'You improve question-answering instructions.'},
                                      {'role':'user','content':prompt}])[0]).strip().strip('`').strip()
        try:
            parsed=json.loads(text)
            if isinstance(parsed,dict) and len(parsed)==1:text=str(next(iter(parsed.values()))).strip()
        except ValueError:pass
        return {k:text for k in components_to_update}
    result=run_experiment(benchmark,make_evaluator(task),cfg,a.out,reflection_lm=reflect,
        custom_proposer=proposer,model_ledger=ledger,metadata=metadata)
    print(json.dumps({k:result[k] for k in ('status','sampler','search_executions','audit_executions')},indent=2))

if __name__=='__main__':main()
