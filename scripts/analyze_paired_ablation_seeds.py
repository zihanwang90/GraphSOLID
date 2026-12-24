#!/usr/bin/env python3
"""Exact paired sign-flip tests for the archived Cora-LT T=50 ablations."""
from __future__ import annotations
import argparse
import csv
import itertools
import statistics
import zipfile
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "artifacts" / "cora_lt_followup_outputs_20260911.zip"
SUITE = "original_graphsolid_followup_tuned_ablation_20260911_083319/"
VARIANTS = [
    "tuned_wo_hard_sample_selection",
    "tuned_wo_soft_label_guidance",
    "tuned_wo_center_loss",
    "tuned_wo_classifier_free_guidance",
    "tuned_wo_learned_edge_predictor",
]

def read_seed_csv(zf: zipfile.ZipFile, name: str, metric: str) -> dict[int, float]:
    path = SUITE + name + ".seeds.csv"
    rows = list(csv.DictReader(zf.read(path).decode("utf-8").splitlines()))
    out = {}
    for row in rows:
        seed = int(row["seed"])
        if row.get("dataset") != "Cora":
            raise ValueError(f"Unexpected dataset in {path}: {row.get('dataset')}")
        out[seed] = float(row[metric])
    return out

def exact_sign_flip_p(diffs: list[float]) -> float:
    observed = abs(sum(diffs) / len(diffs))
    permuted = (
        abs(sum(x * sign for x, sign in zip(diffs, signs)) / len(diffs))
        for signs in itertools.product((-1.0, 1.0), repeat=len(diffs))
    )
    values = list(permuted)
    return sum(value >= observed - 1e-12 for value in values) / len(values)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--metric", default="test_macro_f1")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as zf:
        full = read_seed_csv(zf, "tuned_full", args.metric)
        print("Dataset=Cora; protocol=Cora-LT; T=50; metric=" + args.metric)
        print("Paired seeds=" + ",".join(map(str, sorted(full))))
        print("Variant,mean_full_minus_variant,sd_paired_difference,exact_two_sided_p")
        for name in VARIANTS:
            other = read_seed_csv(zf, name, args.metric)
            seeds = sorted(set(full) & set(other))
            if set(seeds) != set(full) or set(seeds) != set(other):
                raise ValueError(f"Seed mismatch for {name}: {seeds}")
            diffs = [full[seed] - other[seed] for seed in seeds]
            sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
            print(f"{name},{statistics.mean(diffs):.6f},{sd:.6f},{exact_sign_flip_p(diffs):.4f}")

if __name__ == "__main__":
    main()