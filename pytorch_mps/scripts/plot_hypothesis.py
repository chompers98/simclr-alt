"""Plot the CIFAR-10 color-shortcut experiments from per-seed results.

Run `python scripts/plot_hypothesis.py` from pytorch_mps (NumPy + Matplotlib).
Writes plain and captioned vector PDFs and 300 dpi PNGs alongside Figs. 1-2.
Medium cutout and Gaussian noise are each included once all five seeds finish.
"""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(5)
EPOCHS = 100
GRAY = "#526170"
BLUE = "#1464a2"
TEAL = "#007867"
INK = "#192939"


@dataclass(frozen=True)
class Condition:
    folder: str
    label: str
    color: str
    # Only the controlled comparisons after histogram equalization go in Fig. 4.
    curve_label: str = ""
    marker: str = "o"
    linestyle: str = "-"


CROP = Condition("exp1_no_color", "Crop + flip only", GRAY)
SIMCLR = Condition("exp2_simclr", "SimCLR (s = 0.5)", BLUE)
STRONG_COLOR = Condition("exp6_simclr_color1.0", "SimCLR (s = 1.0)", BLUE)
EQ = Condition("exp3_equalize", "Equalize only", TEAL, "Equalize only")
COLOR = Condition("exp4_equalize_color", "Equalize + color (s = 0.5)", BLUE,
                  "+ Color distortion", "s")
WEAK = Condition("exp5a_equalize_cutout_weak", "Equalize + weak cutout", "#a46200",
                 "+ Weak cutout", "^", "--")
MEDIUM = Condition("exp5m_equalize_cutout_med", "Equalize + medium cutout", "#81529b",
                   "+ Medium cutout", "D", ":")
STRONG = Condition("exp5b_equalize_cutout_strong", "Equalize + strong cutout", "#bd4025",
                   "+ Strong cutout", "v", "-.")
NOISE = Condition("exp7_equalize_gaussian_noise", "Equalize + Gaussian noise", "#9b3276",
                  "+ Gaussian noise", "P", "--")
CONDITIONS = (CROP, SIMCLR, STRONG_COLOR, EQ, COLOR, WEAK, MEDIUM, STRONG, NOISE)


@dataclass
class Results:
    # Percentages. Rows always follow SEEDS, so comparisons use matched seeds.
    linear: np.ndarray
    matching: np.ndarray
    knn: np.ndarray


def load_results(root):
    results = {}
    for condition in CONDITIONS:
        paths = [root / condition.folder / f"seed_{seed}" for seed in SEEDS]
        missing = [p.name for p in paths if not (p / "linear_eval.json").is_file()]
        if missing:
            message = f"{condition.folder}: missing linear evaluation for {', '.join(missing)}"
            if condition in (MEDIUM, NOISE):
                print(f"Skipping optional {message}")
                continue
            raise FileNotFoundError(message)

        linear, matching, knn = [], [], []
        for seed, path in zip(SEEDS, paths):
            ev = json.loads((path / "linear_eval.json").read_text())
            if ev["seeds"] != [seed] or len(ev["accs"]) != 1 or ev["args"]["epochs"] != EPOCHS:
                raise ValueError(f"{path}: expected one matched {EPOCHS}-epoch linear evaluation")
            with (path / "log.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            if [int(r["epoch"]) for r in rows] != list(range(1, EPOCHS + 1)):
                raise ValueError(f"{path}: expected consecutive pretraining epochs 1-{EPOCHS}")
            linear.append(ev["accs"][0])
            matching.append([float(r["contrast_acc"]) for r in rows])
            knn.append([float(r["knn_acc"]) for r in rows[9::10]])

        arrays = [100 * np.asarray(a) for a in (linear, matching, knn)]
        if any(not np.all((0 <= a) & (a <= 100)) for a in arrays):
            raise ValueError(f"{condition.folder}: invalid accuracy")
        results[condition] = Results(*arrays)
    return results


def save(fig, out, name, caption):
    for suffix in ("", "_captioned"):
        if suffix:
            fig.text(0.5, -0.015, caption, ha="center", va="top", fontsize=9.5,
                     linespacing=1.4, color=INK)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}{suffix}.{ext}", dpi=300,
                        bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_endpoints(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 0.43 * len(results) + 0.8))
    fig.subplots_adjust(left=0.236, right=0.866, top=0.88, bottom=0.11, wspace=0.59)
    positions = np.arange(len(results))
    offsets = np.linspace(-0.34, 0.34, len(SEEDS))
    for ax, title, ticks in zip(axes, ("Pair matching (%)", "Linear probe top-1 (%)"),
                                (range(55, 96, 10), range(60, 86, 5))):
        ax.set_ylim(len(results) - 0.5, -0.5)
        ax.set_yticks(positions)
        ax.set_xticks(ticks)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#d9e1e6", lw=0.7)
        ax.set_title(title, pad=10)
        ax.text(1.29, 1.04, "Mean ± SD", transform=ax.transAxes, ha="center",
                va="bottom", weight="bold", fontsize=10.5)
        left = -0.89 if ax == axes[0] else -0.03
        for y, (condition, run) in enumerate(results.items()):
            if y % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, xmin=left, xmax=1.56,
                           color="#f1f5f8", lw=0, zorder=0, clip_on=False)
            values = run.matching[:, -1] if ax == axes[0] else run.linear
            ax.scatter(values, y + offsets, s=14, linewidths=0, color=condition.color, zorder=3)
            ax.text(1.29, y, f"{values.mean():.2f} ± {values.std(ddof=1):.2f}",
                    transform=ax.get_yaxis_transform(), ha="center", va="center",
                    fontsize=10.5)
        # Leave room for follow-up results beyond the original tick range.
        low, high = ax.dataLim.intervalx
        ax.set_xlim(min(ticks[0], low - 1), max(ticks[-1], high + 1))
    axes[0].set_yticklabels([c.label for c in results], fontsize=10.5)
    axes[0].text(-0.05, 1.04, "Pretraining augmentation", ha="right",
                 transform=axes[0].transAxes, weight="bold", fontsize=10.5)
    axes[1].tick_params(labelleft=False)

    caption = (
        "Figure 3. CIFAR-10 results after 100 epochs of ResNet-18 pretraining. Dots show seeds 0–4 from top to bottom.\n"
        "We report final-epoch crop matching and test accuracy of a linear classifier trained on frozen features. All runs\n"
        "used crop and flip. The SimCLR and equalize + color conditions combined jitter of strength s with random grayscale."
    )
    save(fig, out, "fig3_hypothesis_accuracy", caption)


def plot_dynamics(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.0))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.15, top=0.79, wspace=0.23)
    for ax, title, ylabel in zip(axes, ("(a) Contrastive pair matching", "(b) CIFAR-10 classification"),
                                 ("Pair-matching accuracy (%)", "kNN test top-1 accuracy (%)")):
        ax.set_title(title, pad=8)
        ax.set_xlabel("Pretraining epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 103)
        ax.set_xticks(range(0, 101, 20))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.7, color="#d9e1e6")
        ax.set_axisbelow(True)
        for condition, run in results.items():
            if not condition.curve_label:
                continue
            if ax == axes[0]:
                x, values, markevery = np.arange(1, EPOCHS + 1), run.matching, (9, 10)
            else:
                x, values, markevery = np.arange(10, EPOCHS + 1, 10), run.knn, 1
            mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color=condition.color, alpha=0.19, lw=0)
            ax.plot(x, mean, label=condition.curve_label, color=condition.color, lw=1.8,
                    linestyle=condition.linestyle, marker=condition.marker, ms=5,
                    markevery=markevery, markeredgecolor="white", markeredgewidth=0.55)
    for ax, low in zip(axes, (0, 40)):
        bottom, top = ax.dataLim.intervaly
        ax.set_ylim(min(low, max(0, bottom - 1)), max(80, top + 1))
    handles, labels = axes[0].get_legend_handles_labels()
    if len(handles) > 4:
        fig.subplots_adjust(top=0.74)
    fig.legend(handles, labels, ncol=3 if len(handles) > 4 else len(handles), loc="upper center", frameon=False,
               fontsize=10.5, columnspacing=1.6)
    match_gap = abs((results[COLOR].matching[:, -1] - results[STRONG].matching[:, -1]).mean())
    knn_gap = (results[COLOR].knn[:, -1] - results[STRONG].knn[:, -1]).mean()
    caption = (
        "Figure 4. Each treatment used histogram equalization after cropping. Lines show five-seed means and bands\n"
        "show ±1 sample SD. At epoch 100, pair-matching accuracy differed by "
        f"{match_gap:.2f} percentage points between color\n"
        f"distortion and strong cutout. The kNN classifier scored {knn_gap:.2f} percentage points higher with color distortion."
    )
    save(fig, out, "fig4_hypothesis_dynamics", caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs" / "hyp")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    results = load_results(args.runs_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.edgecolor": GRAY,
        "xtick.color": GRAY, "ytick.color": INK, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "pdf.fonttype": 42,
    })
    plot_endpoints(results, args.out_dir)
    plot_dynamics(results, args.out_dir)
    print(f"Saved figures for {len(results)} conditions to {args.out_dir}")


if __name__ == "__main__":
    main()
