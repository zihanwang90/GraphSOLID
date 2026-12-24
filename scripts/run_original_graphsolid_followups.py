#!/usr/bin/env python3
"""Run follow-up experiments for the original benchmark GraphSOLID code path.

This runner intentionally calls only ``main_te.py`` on the original benchmark
datasets. It does not import or execute any UpbitHack-specific code.
"""

import argparse
import csv
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("GRAPHSOLID_PYTHON", sys.executable)
LD_LIBRARY_PATH = os.environ.get("GRAPHSOLID_LD_LIBRARY_PATH", "")

AVG_RE = re.compile(
    r"Test Acc:\s*([0-9.]+)\s*\+-\s*([0-9.]+),\s*"
    r"BAcc:\s*([0-9.]+)\s*\+-\s*([0-9.]+),\s*"
    r"F1:\s*([0-9.]+)\s*\+-\s*([0-9.]+),.*?"
    r"Mi recall\s*([0-9.]+)\s*\+-\s*([0-9.]+),\s*"
    r"Ma recall\s*([0-9.]+)\s*\+-\s*([0-9.]+)"
)


def build_common(args):
    return [
        "--dataset", args.dataset,
        "--net", args.net,
        "--device", args.device,
        "--seed", str(args.seed_start - 1),
        "--repeatition", str(args.repeats),
        "--epochs", str(args.epochs),
        "--classifier_patience", str(args.classifier_patience),
        "--feat_dim", str(args.hidden_dim),
        "--n_hid", str(args.hidden_dim),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--pre_epochs", str(args.pre_epochs),
        "--pretrain_patience", str(args.pretrain_patience),
        "--teacher_epochs", str(args.teacher_epochs),
        "--diff_epochs", str(args.diff_epochs),
        "--diff_patience", str(args.diff_patience),
        "--dif_lr", str(args.diff_lr),
        "--T", str(args.timesteps),
        "--batch_size", str(args.batch_size),
        "--n_channels", str(args.n_channels),
        "--class_embedding_channel", str(args.condition_channel),
        "--time_embedding_channel", str(args.condition_channel),
        "--hard_factor", str(args.hard_sample_ratio),
        "--guidance_drop_prob", str(args.cfg_drop_prob),
        "--guidance", str(args.cfg_guidance_scale),
        "--edge_candidate_factor", str(args.edge_candidate_factor),
        "--no_plot",
    ]


def experiment_plan(args):
    common = build_common(args)
    table4 = [
        ("table4_sage", common + ["--is_vanilla", "--wo_diffu_aug"]),
        ("table4_sage_ddpm", common + ["--disable_center_loss", "--disable_edge_completion"]),
        ("table4_sage_ddpm_center", common + ["--disable_edge_completion"]),
        ("table4_graphsolid", common),
    ]
    module_ablation = [
        ("abl_full_graphsolid_hard", common + ["--enable_hard_sample_selection"]),
        ("abl_wo_hard_sample_selection", common + ["--disable_hard_sample_selection"]),
        ("abl_wo_soft_label_guidance", common + ["--enable_hard_sample_selection", "--disable_soft_label"]),
        ("abl_wo_center_loss", common + ["--enable_hard_sample_selection", "--disable_center_loss"]),
        ("abl_wo_classifier_free_guidance", common + ["--enable_hard_sample_selection", "--disable_cfg"]),
        ("abl_wo_learned_edge_predictor", common + ["--enable_hard_sample_selection", "--edge_completion_method", "knn"]),
    ]
    t_sensitivity = [
        (f"t_sensitivity_T{t}", replace_arg(common, "--T", str(t)))
        for t in args.t_values
    ]
    updated_baselines = [
        ("baseline_sage_reweight", common + ["--is_vanilla", "--wo_diffu_aug", "--loss_type", "re"]),
        ("baseline_sage_cb_loss", common + ["--is_vanilla", "--wo_diffu_aug", "--loss_type", "cb"]),
        ("baseline_sage_focal_loss", common + ["--is_vanilla", "--wo_diffu_aug", "--loss_type", "focal"]),
        ("baseline_graphdao_style", common + ["--updated_baseline", "graphdao_style"]),
        ("baseline_graphsann_style", common + ["--updated_baseline", "graphsann_style"]),
        ("baseline_nodemixup", common + ["--updated_baseline", "nodemixup"]),
        ("baseline_bat_style", common + ["--is_vanilla", "--wo_diffu_aug", "--bat_epsilon", "0.01", "--bat_alpha", "0.5"]),
    ]
    final_candidates = []
    for t in [50, 100]:
        base = replace_arg(common, "--T", str(t)) + ["--save_quality_diagnostics"]
        final_candidates.extend([
            (f"candidate_T{t}_full", base),
            (f"candidate_T{t}_wo_hard", base + ["--disable_hard_sample_selection"]),
            (f"candidate_T{t}_wo_cfg", base + ["--disable_cfg"]),
            (f"candidate_T{t}_wo_hard_wo_cfg", base + ["--disable_hard_sample_selection", "--disable_cfg"]),
        ])
    tuned_ablation = [
        ("tuned_full", replace_arg(common, "--T", str(args.final_timesteps)) + ["--save_quality_diagnostics"]),
        ("tuned_wo_hard_sample_selection", replace_arg(common, "--T", str(args.final_timesteps)) + ["--disable_hard_sample_selection", "--save_quality_diagnostics"]),
        ("tuned_wo_soft_label_guidance", replace_arg(common, "--T", str(args.final_timesteps)) + ["--disable_soft_label", "--save_quality_diagnostics"]),
        ("tuned_wo_center_loss", replace_arg(common, "--T", str(args.final_timesteps)) + ["--disable_center_loss", "--save_quality_diagnostics"]),
        ("tuned_wo_classifier_free_guidance", replace_arg(common, "--T", str(args.final_timesteps)) + ["--disable_cfg", "--save_quality_diagnostics"]),
        ("tuned_wo_learned_edge_predictor", replace_arg(common, "--T", str(args.final_timesteps)) + ["--edge_completion_method", "knn", "--save_quality_diagnostics"]),
    ]

    if args.suite == "table4":
        return table4
    if args.suite == "ablation":
        return module_ablation
    if args.suite == "t_sensitivity":
        return t_sensitivity
    if args.suite == "updated_baselines":
        return updated_baselines
    if args.suite == "final_candidates":
        return final_candidates
    if args.suite == "tuned_ablation":
        return tuned_ablation
    if args.suite == "next":
        return updated_baselines + final_candidates + tuned_ablation
    return table4 + module_ablation + t_sensitivity


def replace_arg(cli_args, flag, value):
    args = list(cli_args)
    idx = args.index(flag)
    args[idx + 1] = value
    return args


def parse_metrics(text):
    json_rows = []
    avg_json = {}
    for line in text.splitlines():
        if line.startswith("RUN_RESULT_JSON "):
            json_rows.append(json.loads(line.split(" ", 1)[1]))
        elif line.startswith("AVG_RESULT_JSON "):
            avg_json = json.loads(line.split(" ", 1)[1])
    if avg_json:
        return avg_json, json_rows

    match = AVG_RE.search(text)
    if not match:
        return {}, json_rows
    keys = [
        "test_acc_mean", "test_acc_se",
        "bacc_mean", "bacc_se",
        "macro_f1_mean", "macro_f1_se",
        "minority_recall_mean", "minority_recall_se",
        "majority_recall_mean", "majority_recall_se",
    ]
    return dict(zip(keys, match.groups())), json_rows


def run_one(name, cli_args, out_dir, dry_run=False):
    log_path = out_dir / f"{name}.log"
    config_path = out_dir / f"{name}.config.json"
    seeds = list(range(int(cli_args[cli_args.index("--seed") + 1]) + 1, int(cli_args[cli_args.index("--seed") + 1]) + 1 + int(cli_args[cli_args.index("--repeatition") + 1])))
    cmd = [PYTHON, "-u", "main_te.py"] + cli_args
    config = {
        "name": name,
        "command": cmd,
        "seeds": seeds,
        "cwd": str(ROOT),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    if not dry_run:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if dry_run:
        print(" ".join(cmd))
        return {
            "name": name,
            "status": "dry_run",
            "returncode": "",
            "seconds": "",
            "config": str(config_path),
            "log": str(log_path),
        }

    print(f"\n[{dt.datetime.now().isoformat(timespec='seconds')}] START {name}")
    print(" ".join(cmd))
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LD_LIBRARY_PATH}:{env.get('LD_LIBRARY_PATH', '')}"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    started = time.time()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    elapsed = time.time() - started
    log_path.write_text(proc.stdout, encoding="utf-8")
    row = {
        "name": name,
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "seconds": f"{elapsed:.1f}",
        "log": str(log_path),
    }
    metrics, run_rows = parse_metrics(proc.stdout)
    row.update(metrics)
    row["config"] = str(config_path)
    seed_csv = out_dir / f"{name}.seeds.csv"
    if run_rows:
        with seed_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(run_rows[0].keys()))
            writer.writeheader()
            writer.writerows(run_rows)
        row["seed_results"] = str(seed_csv)
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] END {name}: {row['status']} ({elapsed:.1f}s)")
    return row


def wait_for_gpu(min_free_mb, poll_seconds):
    if min_free_mb <= 0:
        return
    while True:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            print("nvidia-smi is unavailable; continuing without GPU wait.")
            return
        free_values = [int(x.strip()) for x in proc.stdout.splitlines() if x.strip()]
        if free_values and max(free_values) >= min_free_mb:
            return
        current_free = max(free_values) if free_values else 0
        print(f"Waiting for GPU memory: free={current_free}MB, need>={min_free_mb}MB")
        time.sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["table4", "ablation", "t_sensitivity", "updated_baselines", "final_candidates", "tuned_ablation", "next", "all"], default="table4")
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--net", default="SAGE")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed_start", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--classifier_patience", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--pre_epochs", type=int, default=150)
    parser.add_argument("--pretrain_patience", type=int, default=5)
    parser.add_argument("--teacher_epochs", type=int, default=150)
    parser.add_argument("--diff_epochs", type=int, default=6)
    parser.add_argument("--diff_patience", type=int, default=5)
    parser.add_argument("--diff_lr", type=float, default=1e-4)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--final_timesteps", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_channels", type=int, default=32)
    parser.add_argument("--condition_channel", type=int, default=128)
    parser.add_argument("--hard_sample_ratio", type=float, default=0.5)
    parser.add_argument("--cfg_drop_prob", type=float, default=0.1)
    parser.add_argument("--cfg_guidance_scale", type=float, default=0.75)
    parser.add_argument("--edge_candidate_factor", type=int, default=2)
    parser.add_argument("--t_values", type=int, nargs="+", default=[50, 100, 200, 400])
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--wait_for_gpu", action="store_true")
    parser.add_argument("--min_free_gpu_mb", type=int, default=9000)
    parser.add_argument("--gpu_poll_seconds", type=int, default=60)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "outputs" / f"original_graphsolid_followup_{args.suite}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cli_args in experiment_plan(args):
        if args.only and name not in args.only:
            continue
        if args.wait_for_gpu and args.device.startswith("cuda") and not args.dry_run:
            wait_for_gpu(args.min_free_gpu_mb, args.gpu_poll_seconds)
        rows.append(run_one(name, cli_args, out_dir, dry_run=args.dry_run))

    csv_path = out_dir / "summary.csv"
    preferred = [
        "name", "status", "returncode", "seconds", "test_acc_mean", "test_acc_se",
        "test_acc_std", "bacc_mean", "bacc_se", "test_bacc_mean", "test_bacc_std",
        "macro_f1_mean", "macro_f1_se", "test_macro_f1_mean", "test_macro_f1_std",
        "minority_recall_mean", "minority_recall_se", "majority_recall_mean",
        "minority_recall_std", "majority_recall_se", "majority_recall_std",
        "best_epoch_mean", "best_epoch_std", "run_seconds_mean", "run_seconds_std",
        "generation_seconds_mean", "generation_seconds_std", "peak_memory_mb_mean",
        "peak_memory_mb_std", "config", "seed_results", "log",
    ]
    extras = sorted({key for row in rows for key in row.keys()} - set(preferred))
    fieldnames = preferred + extras
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSummary: {csv_path}")


if __name__ == "__main__":
    sys.exit(main())