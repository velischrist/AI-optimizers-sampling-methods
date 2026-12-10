# FlipScout paper and reproduction guide

Velissarios Christodoulou and Luan Minh Dang study which validation questions GEPA should retest after editing a prompt. FlipScout measures the initial prompt on all 300 questions. For each child it samples one fifth of its retests uniformly, spends the rest on questions with high historical volatility, and inherits its parent's scores elsewhere. The frozen records call this policy `volatility`. [Read the paper](main.pdf) · [Edit the source](main.tex)

## Reproduce the results

After installing the paper dependencies in the [repository installation instructions](../README.md), run this command from the repository root.

```sh
python scripts/verify_paper.py
```

The [offline verifier](../scripts/verify_paper.py) writes the four tables to `outputs/paper/tables.md`, machine-readable results to `outputs/paper/paper_results.json`, and Figure 1 to `outputs/paper/cost_regret.pdf` and `outputs/paper/cost_regret.png`.

| Where to look | What to check | Records |
|---|---|---|
| Introduction | The four local full-validation runs contain 12,300 post-seed validation calls out of 14,538 post-seed search task calls. Compare each measured child with its recorded parent to count 712 flips. | [Local search](../results/reference/live_search.json) · [Parent trajectories](../data/parent_trajectories.json) |
| Table 1 | Compare four policies on local HotpotQA with Qwen3-8B and a 4,000-task-call ceiling. The per-seed differences give FlipScout's mean test gain of 1.58 percentage points. | [Local search](../results/reference/live_search.json) |
| Table 2 | Compare the five hosted Qwen3-14B policies at a 3,000-task-call ceiling. Means include the agent's early-stopped run. Search dollars use common token prices and include selector charges. | [Hosted results and audit](../results/reference/paper/) |
| Table 3 and Figure 1 | Compare selectors on recorded HotpotQA and mixed HotpotQA/GSM8K prompts. FlipScout and random use 60 retests per edit. Replay projects the cost of searching those fixed streams. Test accuracy uses the first allocation draw. | [Per-draw records](../results/reference/paper/replay.json) · [Published figure](figures/cost_regret.pdf) |
| Table 4 | Compare winner agreement and the distance between parent-selection distributions under early stopping. Use the production hybrid rows for top-up budgets of zero and 120. | [Parent-selection replay](../results/reference/parent_selection.json) |
| Appendix A | Inspect the recorded retest on question 168 in hosted seed 52, prompt 12 to 13. The scorer gives “Dartmouth College is older.” a zero and “Dartmouth College” a one. | [Worked example and evidence](../results/reference/paper/) |

Both live studies found a higher mean test accuracy for FlipScout over four seeds. Their paired accuracy intervals include zero. The 62% HotpotQA saving in the abstract is a projected replay cost. In hosted live search, FlipScout used its task-call allowance to evaluate more prompts and spent $0.615 per search at standardized prices versus $0.522 for full validation.

## Rebuild the PDF

The release uses Tectonic 0.17.0. Run the following commands from the repository root.

```sh
cd paper
tectonic -Z deterministic-mode main.tex
```

Tectonic runs BibTeX and resolves cross-references. A first build may download TeX packages. Once those packages are cached, add `--only-cached` for an offline build. The included [hosted table](live_status.tex), [Figure 1](figures/cost_regret.pdf), bibliography, and ACL style files are sufficient to typeset the paper. The command writes `paper/main.pdf`. For Overleaf, upload the contents of this directory with its `figures/` subdirectory and select `main.tex` as the main document.
