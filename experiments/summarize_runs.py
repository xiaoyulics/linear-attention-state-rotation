#!/usr/bin/env python3
"""Collect completed runs. Check batch order only across comparable training jobs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def completed(directory):
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith(("TEACHER__", "PROGRESS_")):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") == "completed":
            yield record


def summarize(run_dir):
    training = list(completed(run_dir / "pretraining"))
    hybrids = list(completed(run_dir / "hybrids"))
    groups = defaultdict(list)
    for run in training:
        key = (run["corpus_mode"], run["scale"], run["steps"], run["seed"])
        groups[key].append(run)
    audit = []
    for (corpus, scale, steps, seed), rows in sorted(groups.items()):
        digests = [r.get("minibatch_starts_sha256_16steps") for r in rows]
        comparable = len(rows) >= 2 and all(digests)
        audit.append({
            "corpus": corpus,
            "scale": scale,
            "steps": steps,
            "seed": seed,
            "architectures": [r["arch"] for r in rows],
            "matched_first_batches": len(set(digests)) == 1 if comparable else None,
        })
    return {"pretraining": training, "hybrids": hybrids, "batch_order": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    report = summarize(args.run_dir)
    if not (report["pretraining"] or report["hybrids"]):
        parser.error(f"No completed training or hybrid runs found in {args.run_dir}")
    path = args.run_dir / "summary.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(report['pretraining'])} training and {len(report['hybrids'])} hybrid runs to {path}")
    if any(group["matched_first_batches"] is False for group in report["batch_order"]):
        raise SystemExit("Batch orders differ. See batch_order in the summary.")


if __name__ == "__main__":
    main()
