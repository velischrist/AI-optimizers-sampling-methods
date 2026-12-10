"""Real GEPA integration checks with deterministic fake evaluation; no model requests."""
import hashlib
import json
import random
import threading
import pytest
pytest.importorskip('gepa.gepa_launcher')
from validation_sampling.benchmark import load_benchmark
from validation_sampling.experiment import ExperimentConfig, RaceConfig, run_experiment

def noisy_skill_task(task):
    counts = {}; observed = []; lock = threading.Lock()
    def evaluate(candidate, ex):
        k = (str(candidate), ex['id'])
        with lock:
            counts[k] = counts.get(k, 0)+1
            repeat = counts[k]
        skill = float(str(candidate).split('skill=')[1].split()[0])
        u = int(hashlib.sha256(str((k, repeat)).encode()).hexdigest()[:12], 16)/16**12
        y = float(u < min(.8, .2+skill*.15))
        score = -.1+1.1*y if task == 'arc' else y
        with lock:
            observed.append((ex['id'], score))
        return score, {'score': score, 'feedback': 'Improve the solution.'}
    return evaluate, observed

def fixture_file(tmp_path):
    data={name:[dict(id=f'{name}-{i}',question='Is it true?',passages='It is true.',answer='yes')
                for i in range(size)] for name,size in [('proposal',8),('validation',24),('test',3)]}
    p=tmp_path/'fixture.json';p.write_text(json.dumps(data));return p

def make_proposer(seed):
    rng=random.Random(seed)
    def propose(candidate,reflective_dataset,components_to_update,*,metadata=None):
        return {k:f"prompt skill={float(str(candidate[k]).split('skill=')[1].split()[0])+rng.gauss(.15,.35):.4f} "
                for k in components_to_update}
    return propose

@pytest.mark.parametrize('arm',['full','race','volatility','hybrid'])
@pytest.mark.parametrize('workers',[1,8])
def test_accounting_parent_links_and_audits(tmp_path,arm,workers):
    benchmark=load_benchmark(fixture_file(tmp_path))
    benchmark.seed_candidate='prompt skill=0.0000 '
    evaluate,observed=noisy_skill_task('hotpot')
    config=ExperimentConfig(650,sampler=arm,max_proposals=80,audit_reps=2,eval_workers=workers,topup=14,
        race=RaceConfig(z=1.,close_delta=.1,min_items=8,block=4))
    out=tmp_path/'run'
    result=run_experiment(benchmark,evaluate,config,out,custom_proposer=make_proposer(3))
    assert result['status']=='complete'
    assert result['engine_charged']==result['search_executions']<=650
    assert len(observed)==result['search_executions']+result['audit_executions']
    assert result['audit_executions']==12
    assert all(len(v)==24 for v in result['host_scores'])
    assert all(not item.startswith('test') for item,_ in observed[:-12])
    assert all(item.startswith('test') for item,_ in observed[-12:])
    if arm=='hybrid':
        stopped=[p for p in result['plans'][1:] if p['raced_out']]
        assert stopped
        assert all(p['carry_source']=='parent' for p in stopped)
        assert all(p['measured_items']==max(14,p['stopped_after']) for p in stopped)
    if arm=='volatility':
        assert all(p['measured_items']==14 for p in result['plans'][1:])
    with pytest.raises(ValueError,match='fresh output'):
        run_experiment(benchmark,evaluate,config,out,custom_proposer=make_proposer(3))
