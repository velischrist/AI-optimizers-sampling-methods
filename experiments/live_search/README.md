# Four-arm live GEPA search

Install the `live` extra from the project root with `pip install -e '.[live]'`. Serve Qwen3-8B
Q4_K_M through Ollama with context length 8192 and thinking disabled. The paper used
Ollama's `qwen3:8b` model; record the exact model digest when running a new experiment.

```bash
OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NUM_PARALLEL=8 ollama serve
# In another terminal:
ollama pull qwen3:8b
cp .env.example .env
python experiments/live_search/run.py --arm full --seed 0 --out runs/full_s0 --dry-run
python experiments/live_search/run_all.py
python experiments/live_search/summarize.py runs outputs/live_summary.json
```

Create `outputs/` before writing the summary. `configs/live_search.json` is consumed by
the runner: four arms, seeds 0–3, budget 4,000, proposal minibatches of three, temperature
0.6, 96 answer tokens, top-up 120, racing z=1 and confirmation threshold 0.02. The fixture
contains 150/300/300 proposal/validation/test items. Original worker counts were four for
full/race and eight for volatility/hybrid; GPU hardware differed, so compare rollout cost,
not wall time. Starting and selected prompts each receive one test pass.

The custom proposer uses the paper's short instruction rewrite and truncates feedback
to 16,000 characters. Calls are uncached. The runner charges search task executions;
reflection and final audits are recorded separately. It refuses to overwrite incomplete
runs, and `run_all.py` skips only completed ones. Inspect incomplete runs before choosing
a fresh output path. Running all arms requires GPU time and may incur hosting charges.

`results/reference/live_search.json` contains published per-seed measurements and summaries.
The sixteen raw run folders are not included, so the old summaries cannot yet be independently
regenerated here. The summarizer uses total validation counts for hybrid cost: early logs
omitted top-up calls from individual plan records. Subtract 1,200 initial calls from 12,180
and divide by 55 challengers to obtain 199.6 rollouts per challenger.
