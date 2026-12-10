# Evidence for FlipScout

From the repository root, run `python scripts/verify_paper.py` after installing the paper dependencies. The verifier checks the SHA-256 digests in `checksums.json`, compares every numeric table cell to the distributed LaTeX source, and writes the rendered tables, full-precision replay metrics, and both figure formats to `outputs/paper/`.

| Paper result | Released input | What the verifier computes |
|---|---|---|
| Introduction | [Local trajectories](../../../data/parent_trajectories.json) and [local endpoints](../live_search.json) | Counts changed cells along each actual parent edge. Removes one full seed pass per run from search and validation. |
| Table 1 | [Local endpoints](../live_search.json) | Averages four seeds, pools challenger rollouts over challengers, and computes paired test gains before rounding. |
| Table 2 | [Finalists](hosted/locked_finalists.json), [scored panel](hosted/heldout_panel.json), [token counts](hosted/standardized_tokens.json), [endpoint accounting](hosted/results_accounted.json) | Joins locked prompts to the 300 binary scores per distinct prompt, checks each stored endpoint accuracy, and prices successful Qwen task/proposer tokens at common rates plus measured selector charges. All four seeds contribute, including the agent's early stop on seed 51. |
| Table 3 and Figure 1 | [68 per-draw replay records](replay.json) | Averages draws within each trajectory, then weights the two trajectories per benchmark equally. The full-validation finalist supplies each trajectory's best recorded score. Only draw zero has a held-out audit, and the Bayesian audits are unavailable. Figure coordinates use unrounded values. |
| Table 4 | [Production parent-selection replay](../parent_selection.json) | Reads the production racing and hybrid strategies' recorded Monte Carlo estimates. [Replay instructions](../../../experiments/parent_selection/README.md) cover recomputing those estimates from four local trajectories. |
| Appendix A | [Two measured retests](appendix_a.json) | Checks the logged parent edge, prompt hashes, item membership in both 120-item retests, and normalized exact match for the two recorded answers. The excerpt includes original run-file hashes for provenance. |

The replay rows contain the measured summaries used to construct the final table. Each row records a policy, trajectory, allocation draw, chosen validation accuracy count, change recall, and projected cost. The held-out panel contains individual binary observations for all 6,300 hosted audit cells. Local live results, selector charges, and replay cost estimates depend on released summaries. Model responses and transaction ledgers for the complete project remain outside this release.

## Supporting analyses

- The [six-trajectory, 100-draw comparison](matched_count.json) uses retrospective exact-total-purchase matching. Its Bayesian operating point, matched surprise, matched volatility, and matched random have mean finalist regrets of 0.597, 0.712, 0.982, and 1.433 percentage points.
- The hosted directory includes the [effective frozen protocol](hosted/protocol.json), earlier protocol snapshots, all six amendments, recovery verification, per-run endpoint accounting, and audit completion. Historical file paths and hashes identify the exact inputs used during the original run.
- The standardized cost column measures mean search cost alone. The actual hosted study spent $18.1511 across all arms, retries, other research overhead, and the common audit. [Expense accounting](hosted/results_accounted.json)
