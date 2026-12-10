# Original HotpotQA sampler comparison

For Table 3 and Figure 1 of the FlipScout paper, run `python scripts/verify_paper.py` from the repository root. It uses the complete 68-row evidence for both benchmarks. This earlier script remains available for the 32-row HotpotQA subset.

```bash
python experiments/sampler_comparison/report.py
```

This recomputes chosen validation accuracy, projected cost, and flip recall from the
available HotpotQA per-draw evidence, averaging draws within each optimizer seed and then
weighting the two seeds equally. Expected statistical accuracy: 58.60%, at approximately
38% projected cost and 33% flip recall. This does not reconstruct label agreement, the grouped single-call row, or
rerun selectors: the raw trajectories, frozen protocol, price catalog, and responses
are absent from the local source checkout. They must be attached before claiming full
reproduction of this table.

Protocol: Qwen3-14B supplied-context trajectories, seeds 20 and 21, 15 candidates each;
300 validation items; 12 shared random items and 48 selected items per child; five draws.
The LLM and agent enforce at least 16 selections from each carried correctness group.
The revised grouped single-call result is exploratory, following original format failures.

Implementation: `parent_carry.py` supplies statistical/random allocation;
`reconstruction_sampler_v4.py` supplies the exploratory grouped single-call selector;
`reconstruction_sampler_v3.py` supplies the agent selection protocol, inheriting shared code
from versions 1 and 2; `maintained_agent_v2.py` supplies the agent harness. Those support
modules are retained because the reported baseline depends on them. The original private
collection/budget machinery is excluded; no command here silently purchases model calls.

The optional agent runtime is mini-SWE-agent 2.4.6, installed into the isolated
`.research_deps/miniswe/` directory (`pip install --target .research_deps/miniswe mini-swe-agent==2.4.6`).
The harness requires Docker for its execution boundary. Tests that need that runtime
or Docker skip when unavailable; set `GEPA_TEST_DOCKER=1` only with Docker available.
