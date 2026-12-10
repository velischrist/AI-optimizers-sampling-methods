"""Replay FlipScout one edit at a time on the first recorded local trajectory."""
import argparse
import json
from pathlib import Path

from validation_sampling.parent_carry import AdaptiveRepairSampler


TRAJECTORIES = Path(__file__).resolve().parents[1] / "data" / "parent_trajectories.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=[60, 120], default=120)
    args = parser.parse_args()

    trajectory = json.loads(TRAJECTORIES.read_text())[0]
    n_items = len(trajectory["items"])
    sampler = AdaptiveRepairSampler(n_items, args.budget, seed=0, method="volatility")
    seed = sampler.observe(0, None, list(range(n_items)), trajectory["scores"][0], None)
    estimates = [seed]
    explore = round(sampler.exploration * args.budget)
    print(f"Seed prompt: {n_items} measurements. Each edit: {explore} random + "
          f"{args.budget - explore} volatility-ranked retests.")
    print("child  parent  retested  inherited  observed changes")
    for child, parent in enumerate(trajectory["parents"][1:], start=1):
        inherited = estimates[parent]
        selected = sampler.select(child, parent, inherited)
        # Reveal the child's recorded answers only after the sampler chooses questions.
        measured = [trajectory["scores"][child][i] for i in selected]
        estimate = sampler.observe(child, parent, selected, measured, inherited)
        estimates.append(estimate)
        changes = sum(score != inherited[i] for i, score in zip(selected, measured))
        print(f"{child:5}  {parent:6}  {len(selected):8}  {n_items-len(selected):9}  {changes:16}")
        if child == 1:
            changed = next((i for i in selected if estimate[i] != inherited[i]), None)
            if changed is not None:
                print(f"  Retested question {changed}: {inherited[changed]:.0f} → {estimate[changed]:.0f}.")
            skipped = next(i for i in range(n_items) if i not in selected)
            print(f"  Skipped question {skipped}: carried score {estimate[skipped]:.0f} from parent {parent}.")


if __name__ == "__main__":
    main()
