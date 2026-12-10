# Hosted HotpotQA search

The five-arm experiment in Table 2 runs GEPA with Qwen3-14B for task answers and proposals. It compares full validation, uniform random sampling, FlipScout (recorded as `volatility`), Bayesian residual risk, and the V3 Claude Opus tool agent. The hosted and local experiments use different GEPA revisions and different held-out questions.

## Inspect the protocol offline

From the repository root with the base package installed:

```sh
python experiments/hosted_live/run.py dry-run
```

This checks the decompressed fixture against the historical SHA-256, verifies all 750 example IDs are unique across splits, and checks the frozen price file. It prints the settings and source hashes and makes zero model calls. The fixture contains HotpotQA distractor questions with supplied passages: 150 proposal, 300 validation, and 300 held-out examples. The upstream dataset attribution and terms apply to these records. [HotpotQA](https://hotpotqa.github.io/)

## Set up a fresh search

Use a separate Python 3.11 environment on macOS or Linux. These commands install the hosted GEPA revision and run its engine, budgeting, selection, recovery, and audit tests using offline responses.

```sh
python3.11 -m venv /tmp/flipscout-hosted-env
source /tmp/flipscout-hosted-env/bin/activate
python -m pip install -e '.[test]' -r experiments/hosted_live/requirements.txt
python -m pytest tests/test_hosted_live.py -q
```

The agent arm also uses the pinned mini-SWE-agent harness and a local Docker daemon. Run these once before a five-arm suite:

```sh
python -m pip install --target .research_deps/miniswe 'mini-swe-agent==2.4.6'
docker pull python:3.12.16-slim-bookworm
python -c 'from validation_sampling.maintained_agent import verify_runtime; print(verify_runtime())'
```

The agent inspects purchased evidence in a network-isolated container and has up to eight turns per child. A valid selection contains 96 discretionary items alongside 24 random exploration items. An invalid selection ends that endpoint.

The default request reservation uses a conservative UTF-8 byte count. To use the original token-based estimates, install `tokenizers` and set `FLIPSCOUT_QWEN_TOKENIZER` to the historical Qwen tokenizer JSON before freezing the study. The runner checks its SHA-256 (`aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`) and records the estimator in the frozen protocol.

## Run a new experiment

Set `OPENROUTER_API_KEY` in the shell for hosted model calls. The frozen endpoints request `qwen/qwen3-14b` through DeepInfra FP8 priority serving, and `anthropic/claude-opus-5.5` for the agent. Availability and pricing depend on the provider at run time.

```sh
study=runs/hosted_live
python experiments/hosted_live/run.py freeze --out "$study"
python experiments/hosted_live/run.py run --arm volatility --seed 51 --out "$study"
python experiments/hosted_live/run.py suite --out "$study"
python experiments/hosted_live/run.py audit --out "$study"
python experiments/hosted_live/run.py report --out "$study"
```

`freeze` writes the study's immutable settings without calling a model. The single-arm command runs one paid search. The suite fills the remaining arm/seed combinations for seeds 51–54, running two searches at a time. Each counts successful task executions up to 3,000 and reserves room for a whole challenger and both three-item proposal batches before continuing. The shared JSON ledger limits the suite to $19.90 with $3.00 reserved for the audit. Each fresh directory starts its own ledger. Conservative byte-based request reservations may stop a run early. Provider billing in excess of a reservation is recorded and stops additional calls.

A persistent task transport interruption defers new suite jobs. After the provider recovers, run `recover --arm ARM --seed SEED --out "$study"` and then `suite` again. Recovery retains every attempt under `recovery/`, replays completed task and proposal calls, and reuses valid agent selections for matching evidence. The ledger carries forward all charges. Genuine agent selection failures remain recorded. A process killed with an in-flight paid request can leave a pending reservation and an incomplete run; inspect its ledger before any further paid work.

`audit` requires all twenty search endpoints and locks the finalist panel before requesting test answers. It evaluates each distinct finalist and the initial prompt once on all 300 test questions, reusing completed cells if an audit is interrupted. `results.json` reports per-run outcomes, paired seed differences, actual billed spend, and search cost at the paper’s common task prices ($0.12 per million input tokens and $0.24 per million output tokens) plus selector charges. Fresh hosted results are stochastic.
