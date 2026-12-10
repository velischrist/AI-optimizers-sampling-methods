# FlipScout

[Read the paper (PDF)](paper/main.pdf) · [Verify the paper offline](#verify-the-paper-offline)

**FlipScout: Volatility-Guided Parent-Carry Sampling for Efficient Validation in GEPA**

Velissarios Christodoulou and Luan Minh Dang · Stanford University

FlipScout helps GEPA try more prompt edits within a fixed question-answering budget. It tests the starting prompt on all 300 validation questions. For each edited prompt in live search, it selects 24 questions at random and the other 96 by historical volatility: questions that earlier prompts sometimes got right and sometimes missed. For the remaining 180 questions it inherits the parent's scores. Only newly measured answers update the ranking. Frozen experiment files call this policy `volatility`.

| HotpotQA live study | Task-call ceiling | Prompts, full → FlipScout | Held-out accuracy, full → FlipScout | Paired difference, 95% interval |
|---|---:|---:|---:|---:|
| Local Qwen3-8B | 4,000 | 11.25 → 22.25 | 57.83% → 59.42% | +1.58 pp [−0.84, +4.01] |
| Hosted Qwen3-14B | 3,000 | 8.00 → 15.75 | 59.50% → 61.33% | +1.83 pp [−4.45, +8.12] |

Each study averaged four optimizer seeds. Both intervals include zero. Hosted standardized search spend averaged $0.615 for FlipScout and $0.522 for full validation. The **62% cost saving** comes from a different experiment: replaying fixed HotpotQA prompts with 60 retests per edit. At that budget, the gap to the best recorded prompt was 0.57 percentage points with FlipScout and 1.93 with uniform random sampling.

## Verify the paper offline

Use Python 3.11 or newer. Install the paper dependencies once, then run the following from the repository root. Verification and the example use bundled observations and make no model calls.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[paper,test]'
python scripts/verify_data.py
python scripts/verify_paper.py
python examples/flipscout.py
```

The verifier writes the four tables, their numerical inputs for Figure 1, the rendered plot, the introduction counts, and the Appendix A retest under `outputs/paper/`. The example shows which scores are refreshed or inherited in each edit of a recorded trajectory. Use `--budget 60` to see the replay allocation of 12 random and 48 ranked retests.

| Paper result | What you can inspect |
|---|---|
| Introduction and Table 1 | Parent–child outcomes on four local trajectories, local per-seed results, and the [local search protocol](experiments/live_search/README.md) |
| Table 2 | Five hosted arms, finalized endpoints, scored held-out prompts, cost accounting, and the [hosted runner](experiments/hosted_live/README.md) |
| Table 3 and Figure 1 | HotpotQA and mixed HotpotQA/GSM8K per-draw evidence, including the missing Bayesian test audits and the frozen V3 replay agent |
| Table 4 | Winner agreement and changes in parent-selection probabilities from the [production racing replay](experiments/parent_selection/README.md) |
| Appendix A | The two recorded answers and scores behind the seed-52 Dartmouth College example |

The [paper reader guide](paper/README.md) includes build instructions. The [evidence directory](results/reference/paper/) documents the level of detail available for each result. Fixed streams allow comparison on the same proposals and parentage. A fresh live search generates its own trajectory and can produce different prompts and scores.

## Run the experiments

- **Hosted search.** Start with `python experiments/hosted_live/run.py dry-run`. For fresh model calls, use the dedicated hosted environment and budget options in the [hosted instructions](experiments/hosted_live/README.md). The original five-arm study retained the agent endpoint that stopped early. Its published audit covers 6,300 scored cells.
- **Local search.** Use the local runner with Ollama to compare full validation, FlipScout, racing, and the hybrid. Its GEPA dependency and test set differ from the hosted study. [Local instructions](experiments/live_search/README.md)
- **Supplementary experiments.** The repository also includes [racing and confirmation](experiments/racing_replay/README.md), a [noise reference](experiments/noise_reference/README.md), and the [earlier HotpotQA sampler report](experiments/sampler_comparison/README.md).

To run the local integration tests in a locked environment, use `uv sync --locked --extra paper --extra test --extra live`, then `uv run --no-sync pytest -q`. See the hosted instructions for testing against that study's separate GEPA revision.

## Authors and provenance

Velissarios Christodoulou developed FlipScout and the Bayesian and LLM selectors, evaluated fixed GEPA trajectories, and conducted the hosted study. Luan Minh Dang developed the racing and hybrid methods, evaluated their effect on winner and parent selection, and conducted the four-arm local study. Both authors wrote the paper.

This independent repository brings together artifacts from [sampler](https://github.com/velischrist/sampler) and Luan's [prompt-validation release](https://github.com/luanmdang/prompt-validation/tree/794e97ad521cca25d6203e260d7ab977e4bcf768). See the [citation metadata](CITATION.cff), [MIT code license](LICENSE), and [dataset provenance](data/README.md).
