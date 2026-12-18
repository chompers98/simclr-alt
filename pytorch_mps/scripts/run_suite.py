"""Run and summarize the SimCLR color-shortcut vs. task-difficulty experiment suite.

Runs pretrain -> 1-seed matched linear eval for each (seed, experiment), iterating
seed-outer so all conditions complete early seeds first.

Examples (run from pytorch_mps/):
  # Balanced hardware split (recommended):
  #   AWS g5.xlarge (seeds 0, 1, 2):
  python -u scripts/run_suite.py --seeds 0 1 2 --num_workers 4
  #   Local RTX 3060 (seeds 3, 4):
  python -u scripts/run_suite.py --seeds 3 4 --num_workers 6

  # Include optional 3rd (medium) cutout strength:
  python -u scripts/run_suite.py --seeds 0 1 2 --num_workers 4 --include_med

  # Run a subset of experiments or preview commands:
  python -u scripts/run_suite.py --exps exp7_equalize_gaussian_noise
  python -u scripts/run_suite.py --exps exp5a_equalize_cutout_weak exp5b_equalize_cutout_strong --seeds 0 1 2
  python -u scripts/run_suite.py --seeds 0 1 2 --dry_run

  # Aggregate results (from one or merged runs/hyp/ folders):
  python scripts/run_suite.py --summary_only
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

CORE_EXPS = [
    "exp1_no_color",
    "exp2_simclr",
    "exp3_equalize",
    "exp4_equalize_color",
    "exp5a_equalize_cutout_weak",
    "exp5b_equalize_cutout_strong",
]
MED_EXP = "exp5m_equalize_cutout_med"
ALL_EXPS = CORE_EXPS + [MED_EXP]  # weak -> strong -> med order
EXTRA_EXPS = ["exp6_simclr_color1.0", "exp7_equalize_gaussian_noise"]


def resolve_exps(exps, include_med):
    if exps:
        return exps
    return ALL_EXPS if include_med else CORE_EXPS


def summary_exps(runs_root):
    extras = [e for e in EXTRA_EXPS if os.path.isdir(os.path.join(runs_root, e))]
    return ALL_EXPS + extras


def run_cmd(cmd, dry_run=False):
    print("$ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def summarize(runs_root, exps):
    rows = []
    for exp in exps:
        seed_dirs = sorted(glob.glob(os.path.join(runs_root, exp, "seed_*")))
        accs, knns, losses, seeds = [], [], [], []
        for sd in seed_dirs:
            ev_path = os.path.join(sd, "linear_eval.json")
            if not os.path.exists(ev_path):
                continue
            ev = json.load(open(ev_path))
            accs.append(float(ev["mean"]))
            seeds.append(os.path.basename(sd).replace("seed_", ""))
            log_path = os.path.join(sd, "log.csv")
            if os.path.exists(log_path):
                log_rows = list(csv.DictReader(open(log_path)))
                if log_rows:
                    losses.append(float(log_rows[-1]["loss"]))
                    if log_rows[-1].get("knn_acc"):
                        knns.append(float(log_rows[-1]["knn_acc"]))
        if not accs:
            rows.append((exp, 0, "", None, None, None, None))
        else:
            mean = float(np.mean(accs))
            std = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
            knn_m = float(np.mean(knns)) if knns else None
            loss_m = float(np.mean(losses)) if losses else None
            rows.append((exp, len(accs), ",".join(seeds), mean, std, knn_m, loss_m))

    lines = [
        "# Hypothesis Suite Summary",
        "",
        "| Experiment | N | Seeds | Linear Eval Top-1 (mean ± std) | Final kNN | Final Loss |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for exp, n, seeds, mean, std, knn_m, loss_m in rows:
        if n == 0:
            lines.append(f"| `{exp}` | 0 | — | pending | — | — |")
        else:
            knn_s = f"{knn_m:.2%}" if knn_m is not None else "—"
            loss_s = f"{loss_m:.4f}" if loss_m is not None else "—"
            lines.append(f"| `{exp}` | {n} | {seeds} | **{mean:.2%} ± {std:.2%}** | {knn_s} | {loss_s} |")
    md = "\n".join(lines) + "\n"
    print("\n" + md, flush=True)

    os.makedirs(runs_root, exist_ok=True)
    with open(os.path.join(runs_root, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(runs_root, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "n_seeds", "seeds", "linear_eval_mean", "linear_eval_std",
                    "final_knn_mean", "final_loss_mean"])
        for exp, n, seeds, mean, std, knn_m, loss_m in rows:
            w.writerow([exp, n, seeds,
                        "" if mean is None else f"{mean:.6f}",
                        "" if std is None else f"{std:.6f}",
                        "" if knn_m is None else f"{knn_m:.6f}",
                        "" if loss_m is None else f"{loss_m:.6f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", help="Subset of experiment names in configs/hyp/")
    ap.add_argument("--include_med", action="store_true",
                    help="Also include optional exp5m_equalize_cutout_med (3 cutout strengths)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, help="Override pretrain epochs (default: config value 100)")
    ap.add_argument("--eval_epochs", type=int, default=100)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--runs_root", default="runs/hyp")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--summary_only", action="store_true")
    a = ap.parse_args()

    exps = resolve_exps(a.exps, a.include_med)
    if a.summary_only:
        summarize(a.runs_root, a.exps or summary_exps(a.runs_root))
        return

    py = sys.executable
    for seed in a.seeds:
        for exp in exps:
            cfg_path = os.path.join("configs", "hyp", f"{exp}.yaml")
            if not os.path.exists(cfg_path):
                raise FileNotFoundError(f"Missing config: {cfg_path}")
            out_dir = os.path.join(a.runs_root, exp, f"seed_{seed}")
            enc_path = os.path.join(out_dir, "encoder.pt")
            ckpt_path = os.path.join(out_dir, "last.pt")
            eval_path = os.path.join(out_dir, "linear_eval.json")

            if os.path.exists(eval_path):
                print(f"[SKIP] {exp} seed {seed} already evaluated ({eval_path})", flush=True)
                continue

            if not os.path.exists(enc_path):
                cmd = [
                    py, "-u", "-m", "simclr_torch.pretrain",
                    "--config", cfg_path,
                    "--seed", str(seed),
                    "--num_workers", str(a.num_workers),
                    "--out_dir", out_dir,
                ]
                if a.epochs is not None:
                    cmd += ["--epochs", str(a.epochs)]
                if os.path.exists(ckpt_path):
                    cmd.append("--resume")
                run_cmd(cmd, a.dry_run)

            eval_cmd = [
                py, "-u", "-m", "simclr_torch.linear_eval",
                "--ckpt", enc_path,
                "--seeds", str(seed),
                "--epochs", str(a.eval_epochs),
                "--num_workers", str(a.num_workers),
            ]
            run_cmd(eval_cmd, a.dry_run)
            if not a.dry_run:
                # Keep completed comparisons in the summary during follow-up runs.
                summarize(a.runs_root, list(dict.fromkeys(summary_exps(a.runs_root) + exps)))


if __name__ == "__main__":
    main()
