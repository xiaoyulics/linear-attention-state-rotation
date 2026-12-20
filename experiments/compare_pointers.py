"""Compare four-choice paired accuracy with the reference experiment."""
import argparse
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "pointer_chains.json"


def compare(run, reference):
    """Return per-depth means and differences in percentage points."""
    for field in ("training_steps", "test", "seeds"):
        if run[field] != reference[field]:
            raise ValueError(f"Different {field}. Use the default pointer experiment for comparison.")
    if set(run["provenance"]) != set(reference["provenance"]):
        raise ValueError("The two runs use different sets of operators or seeds")
    for name, expected in reference["provenance"].items():
        actual = run["provenance"][name]
        for key in ("batch_sha256", "d_head", "steps", "init_seed", "data_seed"):
            if actual[key] != expected[key]:
                raise ValueError(f"Training configuration differs for {name} ({key})")

    def scores(report):
        rows = report["paired_counterfactual_8arms"]
        for arm, record in rows.items():
            yield arm, record["depths"]
        for mode, depths in report["rotation_factor_replay_all_depths"].items():
            yield f"replay/{mode}", depths

    current = dict(scores(run))
    for label, depths in scores(reference):
        for depth, record in depths.items():
            actual = current[label][depth]["paired_4choice_pct"]["mean"]
            expected = record["paired_4choice_pct"]["mean"]
            yield label, depth, actual, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON written by pointer_chains.py")
    args = parser.parse_args()
    run = json.loads(args.report.read_text())
    reference = json.loads(REFERENCE.read_text())
    try:
        rows = list(compare(run, reference))
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Matched {len(run['provenance'])} minibatch digests. PyTorch {run['torch']} vs {reference['torch']}.")
    print(f"{'Operator or intervention':<38} {'Depth':>5} {'Run %':>8} {'Ref %':>8} {'Δ pp':>8}")
    for label, depth, actual, expected in rows:
        print(f"{label:<38} {depth:>5} {actual:8.2f} {expected:8.2f} {actual - expected:+8.2f}")
    print(f"Max absolute difference over {len(rows)} means: {max(abs(a-b) for _, _, a, b in rows):.2f} pp")


if __name__ == "__main__":
    main()
