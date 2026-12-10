"""Verify the final FlipScout paper from released observations and reference summaries."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean

from validation_sampling.benchmark import normalize_answer

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/reference"
PAPER = REFERENCE / "paper"
HOSTED = PAPER / "hosted"
METHODS = ("full", "random", "volatility", "bayes", "agent")
BENCHMARKS = ("HotpotQA", "Mixed")


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_hashes():
    for name, expected in read(PAPER / "checksums.json").items():
        actual = sha256((ROOT / name).read_bytes()).hexdigest()
        check(actual == expected, f"Evidence checksum mismatch: {name}")


def intro_and_local():
    local = read(REFERENCE / "live_search.json")
    validation = 0
    flips = 0
    trajectories = read(ROOT / "data/parent_trajectories.json")
    for trajectory in trajectories:
        for index, parent in enumerate(trajectory["parents"]):
            if parent is None:
                continue
            before, after = trajectory["scores"][parent], trajectory["scores"][index]
            validation += len(after)
            flips += sum(a != b for a, b in zip(before, after, strict=True))
    # The paper excludes the initial full pass from both denominators.
    task_calls = sum(r["search"] for r in local["full"]["runs"])
    task_calls -= sum(len(t["scores"][0]) for t in trajectories)
    check((task_calls, validation, flips) == (14538, 12300, 712), "Introduction counts differ")
    intro = dict(post_seed_search_calls=task_calls, post_seed_validation=validation,
                 flips=flips, validation_pct=100 * validation / task_calls, flip_pct=100 * flips / validation)
    full = {r["seed"]: r["test_selected"] for r in local["full"]["runs"]}
    table = []
    for arm, label in (("full", "Full validation"), ("race", "Racing"),
                       ("volatility", "FlipScout ($K=120$)"), ("hybrid", "Hybrid")):
        runs = local[arm]["runs"]
        check(sorted(r["seed"] for r in runs) == [0, 1, 2, 3], f"Local seeds for {arm}")
        candidates = mean(r["candidates"] for r in runs)
        calls = sum(r["challenger_rollouts"] for r in runs) / sum(r["challengers"] for r in runs)
        test = 100 * mean(r["test_selected"] for r in runs)
        diff = mean(100 * (r["test_selected"] - full[r["seed"]]) for r in runs)
        table.append([label, f"{candidates:.2f}", f"{calls:.1f}", f"{test:.2f}",
                      "---" if arm == "full" else f"{diff:+.2f}"])
    return intro, table


def hosted():
    results = read(HOSTED / "results_accounted.json")
    panel = read(HOSTED / "heldout_panel.json")
    locked = read(HOSTED / "locked_finalists.json")
    tokens = read(HOSTED / "standardized_tokens.json")
    protocol = read(HOSTED / "protocol.json")
    check(len(set(panel["example_ids"])) == len(panel["example_ids"]) == 300, "Hosted audit IDs")
    scores = {}
    cells = 0
    for digest, entry in panel["prompts"].items():
        check(sha256(entry["prompt"].encode()).hexdigest() == digest, "Audit prompt fingerprint")
        [observations] = entry["scores"]
        check(len(observations) == 300 and set(observations) <= {0, 1}, "Hosted audit outcomes")
        scores[digest] = mean(observations)
        cells += len(observations)
    check(cells == results["audit_cells"] == 6300 and panel["audit_repeats"] == 1, "Hosted audit size")
    check(math.isclose(scores[panel["initial_prompt_sha256"]], .49), "Initial prompt score")
    runs = results["runs"]
    keys = {(arm, seed) for arm in METHODS for seed in (51, 52, 53, 54)}
    check({(r["arm"], r["seed"]) for r in runs} == keys and len(runs) == len(keys), "Hosted seeds")
    failures = []
    grouped = defaultdict(list)
    for row in runs:
        arm, seed = row["arm"], row["seed"]
        key = f"{arm}_s{seed}"
        record = locked[key]
        digest = sha256(record["selected_candidate"].encode()).hexdigest()
        check(digest == row["prompt_sha256"] and record["selected_index"] == row["selected_index"],
              f"Locked finalist for {key}")
        check(math.isclose(scores[digest], row["test_accuracy"]), f"Audit accuracy for {key}")
        if row["failed"] or row["stop"] != "task_budget":
            failures.append(key)
        quantity = tokens["runs"][key]
        billed = (quantity["input_tokens"] * tokens["input_usd_per_million"] +
                  quantity["output_tokens"] * tokens["output_usd_per_million"]) / 1_000_000
        cost = billed + row["selector_usd"]
        check(math.isclose(cost, row["standardized_search_usd"]), f"Standardized cost for {key}")
        grouped[arm].append((row["candidates"], 100 * scores[digest], cost))
    check(failures == ["agent_s51"], "Hosted early-stop endpoints")
    expenses = results["expense_accounting"]
    spent = sum(expenses["buckets"].values())
    check(math.isclose(spent, expenses["suite_charged_usd"]) and round(spent, 4) == 18.1511,
          "Actual hosted spending")
    check(spent <= protocol["suite_max_dollars"], "Hosted experiment spending exceeded recorded guard")
    table = []
    for arm, label in zip(METHODS, ("Full", "Random", "FlipScout", "Bayesian", "Tool agent"), strict=True):
        prompts, test, cost = map(mean, zip(*grouped[arm], strict=True))
        table.append([label, f"{prompts:.2f}", f"{test:.2f}", f"{cost:.3f}"])
    return table, dict(attempts=len(runs), completed=len(runs) - len(failures), early_stops=failures,
                       audit_cells=cells, actual_experiment_usd=spent)


def replay():
    data = read(PAPER / "replay.json")
    groups = defaultdict(list)
    for row in data["rows"]:
        groups[row["benchmark"], row["method"]].append(row)
    check(len(data["rows"]) == 68, "Replay row count")
    summary = {}
    for benchmark in BENCHMARKS:
        summary[benchmark] = {}
        full = {r["seed"]: r["chosen_validation_correct"] for r in groups[benchmark, "full"]}
        for method in METHODS:
            seeds = defaultdict(list)
            for row in groups[benchmark, method]:
                seeds[row["seed"]].append(row)
            check(len(seeds) == 2 and seeds.keys() == full.keys(), f"Replay seeds for {benchmark}/{method}")
            def macro(key):
                return mean(mean(r[key] for r in rows) for rows in seeds.values())
            regret = mean(mean(full[seed] - r["chosen_validation_correct"] for r in rows)
                          for seed, rows in seeds.items()) * 100 / data["validation_tasks"]
            audit = [r["test_correct"] for rows in seeds.values() for r in rows if r["draw"] == 0]
            check(len(audit) == len(full), "One draw-zero finalist expected per trajectory")
            check(all((x is None) == (method == "bayes") for x in audit), "Unexpected missing audit")
            summary[benchmark][method] = dict(
                recall=100 * macro("change_recall"), regret=regret,
                test=None if method == "bayes" else mean(audit) * 100 / data["test_tasks"],
                cost=100 * macro("cost_vs_full"), purchases=macro("tasks_per_child"))
    table = []
    labels = ("Full validation", "Uniform random", "FlipScout", "Bayesian residual risk", "Tool agent (V3)")
    for method, label in zip(METHODS, labels, strict=True):
        row = [label]
        for benchmark in BENCHMARKS:
            s = summary[benchmark][method]
            row.extend([f"{s['recall']:.0f}", f"{s['regret']:.2f}",
                        "---" if s["test"] is None else f"{s['test']:.2f}", f"{s['cost']:.0f}"])
        table.append(row)
    return table, summary


def racing():
    reference = read(REFERENCE / "parent_selection.json")
    strategies = [("Full validation", "full"), ("FlipScout", "production core: volatility K120"),
                  ("Racing", "production core: hybrid z1 top-up 0"),
                  ("Hybrid", "production core: hybrid z1 top-up 120")]
    table = []
    for label, key in strategies:
        row = reference[key]
        table.append([label, f"{100 * row['cost']:.1f}", f"{100 * row['p_winner']:.1f}", f"{row['parent_tv']:.3f}"])
    return table


def appendix():
    record = read(PAPER / "appendix_a.json")
    parent, child = record["observations"]
    check((record["seed"], record["item"], parent["candidate_id"], child["candidate_id"]) == (52, 168, 12, 13),
          "Appendix A observation IDs")
    check(child["parent_id"] == parent["candidate_id"], "Appendix A parent edge")
    for obs in record["observations"]:
        check(sha256(obs["prompt"].encode()).hexdigest() == obs["prompt_sha256"], "Appendix A prompt hash")
        check(record["item"] in obs["observed_items"] and len(set(obs["observed_items"])) == 120,
              "Appendix A measured retest")
        check(int(normalize_answer(obs["answer"]) == normalize_answer(record["gold_answer"])) == obs["score"],
              "Appendix A normalized exact match")
    check((parent["score"], child["score"]) == (0, 1), "Appendix A flip")
    return record


def matched_count():
    bayes = read(PAPER / "matched_count.json")["bayes"]
    check(bayes["protocol"]["draws"] == 100, "Matched-count allocation draws")
    arms = bayes["cohorts"]["primary"]["arms"]
    values = {k: round(arms[k]["regret"], 3)
              for k in ("bayes", "matched_surprise", "matched_volatility", "matched_random")}
    check(list(values.values()) == [.597, .712, .982, 1.433], "Six-trajectory supplement")
    return values


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.75), sharey=True)
    labels = ("Full", "Random", "FlipScout", "Bayesian", "Tool agent")
    colors = ("#111827", "#89919b", "#23846e", "#426ac6", "#b75c86")
    for ax, benchmark in zip(axes, BENCHMARKS, strict=True):
        for method, label, color in zip(METHODS, labels, colors, strict=True):
            row = summary[benchmark][method]
            ax.scatter(row["cost"], row["regret"], s=45, c=color, label=label,
                       edgecolors="white", linewidth=.5, zorder=3)
        ax.set_title(benchmark, loc="left", weight="bold")
        ax.set_xlabel("Projected search cost (% of full)")
        ax.set_xlim(25, 106)
        ax.set_ylim(-.12, 2.15)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Recorded finalist regret (pp)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .10, 1, 1))
    fig.savefig(output / "cost_regret.pdf", dpi=180, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(output / "cost_regret.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


TABLES = {
    "live": ("Local live search", ["Policy", "Candidates", "Rollouts/challenger", "Test (%)", "Δ vs. full (pp)"]),
    "hosted": ("Hosted live search", ["Policy", "Prompts", "Test (%)", "Standardized search ($)"]),
    "main": ("Fixed-stream replay", ["Policy"] + [f"{b} {m}" for b in BENCHMARKS for m in
                                                   ("recall (%)", "regret (pp)", "test (%)", "cost (%)")]),
    "race": ("Racing replay", ["Policy", "Calls (% of full)", "Winner match (%)", "Parent TV"]),
}


def verify_tex(manuscript, tables, example):
    source = manuscript.read_text()
    source = re.sub(r"\\input\{([^}]+)\}", lambda m: (manuscript.parent / m[1]).read_text(), source)
    blocks = re.findall(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", source, re.DOTALL)
    for label, rows in tables.items():
        [block] = [b for b in blocks if r"\label{tab:" + label + "}" in b]
        data = block.split(r"\midrule")[-1].split(r"\bottomrule")[0]
        observed = [[cell.strip().replace("$", "") for cell in row.split("&")] for row in data.split(r"\\") if row.strip()]
        expected = [[cell.replace("$", "") for cell in row] for row in rows]
        check(observed == expected, f"Manuscript table {label} differs from evidence: {observed} vs {expected}")
    appendix_text = " ".join(source.split(r"\appendix", 1)[1].split())
    check(example["question"] in appendix_text and example["rewrite_instruction_excerpt"] in appendix_text,
          "Appendix A wording differs from the frozen example")
    for observation in example["observations"]:
        check(f'{observation["answer"]} & {observation["score"]}' in appendix_text,
              "Appendix A reported answer or score differs from the measured retest")
    parent, child = example["observations"]
    check(f'seed {example["seed"]}. GEPA edited prompt {parent["candidate_id"]} '
          f'to produce prompt {child["candidate_id"]}.' in appendix_text, "Appendix A lineage differs")


def markdown(tables, intro, example):
    parts = ["# Verified paper exhibits", "", (
        f"{intro['flips']:,} of {intro['post_seed_validation']:,} post-seed validation outcomes changed "
        f"({intro['flip_pct']:.1f}%). Validation consumed {intro['validation_pct']:.1f}% of "
        f"{intro['post_seed_search_calls']:,} post-seed search calls."), ""]
    for index, (label, rows) in enumerate(tables.items(), 1):
        title, header = TABLES[label]
        parts.extend([f"## Table {index}. {title}", "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---"] * len(header)) + " |"])
        for row in rows:
            parts.append("| " + " | ".join(cell.replace("---", "—").replace("$", "") for cell in row) + " |")
        parts.append("")
    parts.extend(["## Figure 1", "", "![Replay cost and finalist regret](cost_regret.png)", "",
                  "## Appendix A", "", example["question"], ""])
    for observation in example["observations"]:
        parts.append(f"- Prompt {observation['candidate_id']} answered “{observation['answer']}” "
                     f"and received {observation['score']}.")
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/paper")
    parser.add_argument("--manuscript", type=Path, default=ROOT / "paper/main.tex")
    args = parser.parse_args()
    check_hashes()
    intro, local = intro_and_local()
    live, accounting = hosted()
    fixed, summary = replay()
    tables = dict(live=local, hosted=live, main=fixed, race=racing())
    example = appendix()
    verify_tex(args.manuscript, tables, example)
    results = dict(introduction=intro, tables=tables, replay_summary=summary, hosted_accounting=accounting,
                   appendix_a=example, matched_count_regret_pp=matched_count())
    args.out.mkdir(parents=True, exist_ok=True)
    plot(summary, args.out)
    (args.out / "tables.md").write_text(markdown(tables, intro, example))
    (args.out / "paper_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Verified all four tables against {args.manuscript.name}, Figure 1 data, introduction, "
          f"Appendix A and supplementary accounting. Outputs: {args.out}")


if __name__ == "__main__":
    main()
