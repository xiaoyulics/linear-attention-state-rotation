#!/usr/bin/env python3
"""Print reproduction commands from the archived configurations, without starting jobs."""
import argparse
import json
from pathlib import Path
import shlex

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "h100"


def commands(suite):
    if suite == "pretrain":
        data = json.loads((ARCHIVE / "m1_h100_pretrain.json").read_text())
        for run in data["runs"]:
            yield ["python", "-m", "experiments.pretrain", "--corpus", run["corpus_mode"],
                   "--scale", run["scale"], "--arch", run["arch"],
                   "--steps", str(run["steps"]), "--seed", str(run["seed"])]
    if suite == "hybrids":
        data = json.loads((ARCHIVE / "m2_h100_foundation.json").read_text())
        for run in data["runs_7b_8b"] + data["runs_32b_bf16"]:
            yield ["python", "-m", "experiments.convert_hybrid", "--model", run["model_id"],
                   "--arch", run["kind"], "--stage1-steps", str(run["stage1_steps"]),
                   "--stage2-steps", str(run["stage2_steps"])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["pretrain", "hybrids"])
    for command in commands(parser.parse_args().suite):
        print(shlex.join(command))
