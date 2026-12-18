"""Plot pooled color-histogram retrieval from scripts/check_shortcut.py.

Run from pytorch_mps with: python scripts/plot_shortcut.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from . import plot_hypothesis as report
else:
    import plot_hypothesis as report


def read_scores(path):
    """Require both descriptors for each condition, from one common sample."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    samples = {(int(r["images"]), int(r["queries"]), int(r["seed"])) for r in rows}
    if len(samples) != 1:
        raise ValueError("Expected one sample size and seed in the shortcut CSV")
    (images, queries, seed), = samples
    if queries != 2 * images or images < 2:
        raise ValueError("Expected two queries per test image")
    chance = 100 / (queries - 1)
    conditions = {c.folder: c for c in report.CONDITIONS}
    scores = {}
    for row in rows:
        condition = conditions[row["experiment"]]
        kind = row["histogram"]
        rate = 100 * float(row["pooled_top1"])
        if not 0 <= rate <= 100 or not np.isclose(100 * float(row["pooled_chance"]), chance):
            raise ValueError(f"Invalid retrieval or chance rate for {condition.folder}")
        pair = scores.setdefault(condition, {})
        if kind in pair:
            raise ValueError(f"Duplicate {kind} for {condition.folder}")
        pair[kind] = rate
    if any(set(pair) != {"marginal_3x32", "joint_8x8x8"} for pair in scores.values()):
        raise ValueError("Expected one marginal and one joint result per condition")
    return images, seed, chance, scores


def plot(path, out):
    images, seed, chance, scores = read_scores(path)
    conditions = [c for c in report.CONDITIONS if c in scores]
    y = np.arange(len(conditions))
    ink, gray = report.INK, report.GRAY
    fig, ax = report.plt.subplots(figsize=(10.8, 0.43 * len(y) + 1.15))
    fig.subplots_adjust(left=0.24, right=0.748, bottom=0.16, top=0.86)
    ax.set_ylim(len(y) - 0.5, -0.5)
    ax.set_yticks(y, [c.label for c in conditions], fontsize=10.5)
    ax.tick_params(length=0, pad=7, labelcolor=ink)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d7e0e7", lw=0.7)
    for i, condition in enumerate(conditions):
        if condition == report.EQ or i % 2 == 0:
            color = "#d9f2eb" if condition == report.EQ else "#f2f5f8"
            ax.axhspan(i - 0.5, i + 0.5, xmin=-0.44, xmax=1.49,
                       color=color, lw=0, clip_on=False, zorder=0)
        if condition == report.EQ:
            ax.get_yticklabels()[i].set_weight("bold")

    marginal = np.array([scores[c]["marginal_3x32"] for c in conditions])
    joint = np.array([scores[c]["joint_8x8x8"] for c in conditions])
    # Use a linear scale if a future run has any zero-hit conditions.
    low = min(marginal.min(), joint.min(), chance)
    if low > 0:
        ax.set_xscale("log")
        ax.minorticks_off()
        ticks = [v for v in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
                 if v >= low * 0.95]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_xlim(low / 1.55, 120)
    else:
        ax.set_xlim(-2, 102)
    ax.set_xlabel("Same-image top-1 retrieval (%)" + ("  ·  log scale" if low > 0 else ""),
                  fontsize=11, labelpad=8, color=ink)
    ax.axvline(chance, ls="--", color=gray, lw=1.3)
    ax.hlines(y, marginal, joint, color="#9aabba", lw=1.6)
    header = dict(transform=ax.transAxes, fontsize=10.5, weight="bold", va="bottom")
    ax.text(-0.02, 1.04, "Pretraining augmentation", ha="right", color=ink, **header)
    ax.text(0.045, 1.04, f"Chance {chance:.2f}%", ha="left", color=gray, **header)
    for values, marker, color, label, x in (
        (marginal, "o", report.BLUE, "Separate RGB", 1.13),
        (joint, "D", "#b54a16", "Joint RGB", 1.38),
    ):
        ax.scatter(values, y, s=46, marker=marker, color=color, edgecolor="white", lw=0.8, zorder=4)
        ax.plot(x - (0.109 if marker == "o" else 0.087), 1.065, marker=marker, ms=6,
                color=color, transform=ax.transAxes, clip_on=False)
        ax.text(x + 0.014, 1.04, label, color=color, ha="center", **header)
        for i, value in enumerate(values):
            ax.text(x, i, f"{value:.2f}%", transform=ax.get_yaxis_transform(), ha="center",
                    va="center", color=color, fontsize=10.5,
                    weight="bold" if conditions[i] == report.EQ else "normal")
    caption = (
        f"Figure 5. Color histogram retrieval on {images:,} CIFAR-10 test images (seed {seed}). Each of {2*images:,} views was matched\n"
        f"to its nearest neighbor among the other {2*images-1:,} views by Hellinger distance. Circles show separate histograms\n"
        "for red, green and blue (32 bins each). Diamonds show a joint RGB histogram (8 × 8 × 8 bins)."
    )
    out.mkdir(parents=True, exist_ok=True)
    report.save(fig, out, "fig5_histogram_shortcut", caption)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=report.ROOT / "runs/hyp/shortcut_check.csv")
    parser.add_argument("--out-dir", type=Path, default=report.ROOT / "figures")
    args = parser.parse_args()
    report.plt.rcParams["pdf.fonttype"] = 42
    plot(args.csv, args.out_dir)
    print(f"Saved Figure 5 to {args.out_dir}")
