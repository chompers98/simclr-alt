"""Generate publication-ready figures for the 400-epoch SimCLR CIFAR-10 verification run.

Outputs (PNG 300 dpi + vector PDF) to pytorch_mps/figures/:
  - fig1_repro_learning_curves.{png,pdf} : Pretrain loss/pretext acc + kNN trajectory & linear eval vs official ~91%
  - fig2_repro_comparison.{png,pdf}      : Final top-1 accuracy vs official README (R18) and Paper App. B.9 (R50)

Usage (from pytorch_mps/):
  python scripts/plot_reproduction.py
"""
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = "runs/cifar10_r18_bs512_e400"
OUT_DIR = "figures"


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def main():
    style()
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = list(csv.DictReader(open(os.path.join(RUN_DIR, "log.csv"))))
    ev = json.load(open(os.path.join(RUN_DIR, "linear_eval.json")))

    epochs = np.array([int(r["epoch"]) for r in rows])
    losses = np.array([float(r["loss"]) for r in rows])
    caccs = np.array([float(r["contrast_acc"]) * 100 for r in rows])
    knn_ep = np.array([int(r["epoch"]) for r in rows if r["knn_acc"]])
    knn_acc = np.array([float(r["knn_acc"]) * 100 for r in rows if r["knn_acc"]])

    lin_mean = ev["mean"] * 100
    lin_std = ev["std"] * 100
    lin_accs = [a * 100 for a in ev["accs"]]

    # --- Figure 1: Two-panel training & representation trajectory ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left panel: Contrastive loss + Pretext accuracy
    c_loss, c_acc = "#1f77b4", "#d95f02"
    l1 = ax1.plot(epochs, losses, color=c_loss, lw=1.8, label="NT-Xent Loss (left)")
    ax1.set_xlabel("Pretraining Epoch")
    ax1.set_ylabel("NT-Xent Loss (sum of 2 views)", color=c_loss)
    ax1.tick_params(axis="y", labelcolor=c_loss)
    ax1.set_xlim(0, 405)
    ax1.set_ylim(10.2, 13.0)
    ax1.spines["top"].set_visible(False)

    ax1r = ax1.twinx()
    l2 = ax1r.plot(epochs, caccs, color=c_acc, lw=1.8, label="Contrastive Acc (right)")
    ax1r.set_ylabel("Contrastive Pretext Accuracy (%)", color=c_acc)
    ax1r.tick_params(axis="y", labelcolor=c_acc)
    ax1r.set_ylim(0, 85)
    ax1r.grid(False)
    ax1r.spines["top"].set_visible(False)

    ax1.axvline(10, color="#888888", ls=":", lw=1.0)
    ax1.text(14, 12.78, "Warmup\n(10 ep)", fontsize=8, color="#555555", va="top")

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True,
               facecolor="white", framealpha=0.9)
    ax1.set_title("(a) Pretraining Optimization (ResNet-18, bs=512)")

    # Right panel: Monitor kNN trajectory + final 5-seed linear eval vs official ~91%
    c_knn, c_lin, c_ref = "#1b9e77", "#7570b3", "#444444"
    ax2.plot(knn_ep, knn_acc, "-o", color=c_knn, lw=1.8, ms=3.5, label="Monitor kNN Top-1")

    # Highlight epoch 100 (justifies 100-epoch ablation budget)
    ep100_val = knn_acc[knn_ep == 100][0]
    ax2.axvline(100, color="#aaaaaa", ls=":", lw=1.1)
    ax2.scatter([100], [ep100_val], color=c_knn, edgecolor="black", zorder=5, s=42)
    ax2.annotate(f"Ep 100: {ep100_val:.1f}%", xy=(100, ep100_val),
                 xytext=(128, ep100_val - 5.5),
                 arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
                 fontsize=8.5, color="#222222")

    # Final 5-seed linear eval point
    ax2.errorbar([400], [lin_mean], yerr=[lin_std], fmt="*", color=c_lin,
                 ms=11, capsize=3, zorder=6,
                 label=f"Linear Eval (5 seeds): {lin_mean:.2f}% ± {lin_std:.2f}%")
    ax2.annotate(f"{lin_mean:.2f}%", xy=(394, lin_mean), xytext=(318, 89.1),
                 arrowprops=dict(arrowstyle="->", color=c_lin, lw=0.9),
                 fontsize=8.5, fontweight="bold", color=c_lin)

    # Official README reference line (~91% @ 1000 ep)
    ax2.axhline(91.0, color=c_ref, ls="--", lw=1.2,
                label="Official TF1 README (~91% @ 1000 ep)")

    ax2.set_xlabel("Pretraining Epoch")
    ax2.set_ylabel("CIFAR-10 Test Top-1 Accuracy (%)")
    ax2.set_xlim(0, 420)
    ax2.set_ylim(55, 95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax2.set_title("(b) Representation Quality vs. Official Reference")

    fig.tight_layout(w_pad=2.4)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig1_repro_learning_curves.{ext}"), bbox_inches="tight")

    cap1 = (
        "Figure 1: CIFAR-10 pretraining verification for our PyTorch port (ResNet-18, batch size 512, 400 epochs).\n"
        "(a) Training NT-Xent loss and contrastive accuracy over 400 epochs with 10-epoch warmup. (b) Periodic kNN top-1 accuracy\n"
        f"reaches 79.5% at epoch 100 and 87.6% at epoch 400. Five-seed linear evaluation reaches {lin_mean:.2f}% ± {lin_std:.2f}%, "
        "close to the ~91% official 1000-epoch README."
    )
    fig.text(0.5, -0.02, cap1, ha="center", va="top", fontsize=8.8, color="#222222", linespacing=1.35)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig1_repro_learning_curves_captioned.{ext}"),
                    bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # --- Figure 2: Comparison bar chart ---
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = [
        "Ours (kNN)\nR18, bs 512\n400 ep",
        "Ours (Linear Eval)\nR18, bs 512\n400 ep (5 seeds)",
        "Official README\nR18, bs 512\n1000 ep (TF1)",
        "Paper App. B.9\nR50, bs 1024\n1000 ep (TF1)",
    ]
    vals = [knn_acc[-1], lin_mean, 91.0, 94.0]
    errs = [0.0, lin_std, 0.0, 0.0]
    colors = ["#66c2a5", "#7570b3", "#8da0cb", "#b3b3b3"]
    x = np.arange(len(labels))

    bars = ax.bar(x, vals, width=0.56, color=colors, edgecolor="#333333", linewidth=0.7)
    ax.errorbar([1], [lin_mean], yerr=[lin_std], fmt="none", ecolor="black", capsize=4, lw=1.2, zorder=5)
    # Show individual 5 eval seeds as jittered dots
    rng = np.random.default_rng(0)
    ax.scatter(1 + rng.uniform(-0.08, 0.08, len(lin_accs)), lin_accs,
               color="#222222", s=14, zorder=6, label="Individual eval seeds (n=5)")

    for i, (b, v) in enumerate(zip(bars, vals)):
        txt = f"{v:.2f}%\n(±{lin_std:.2f})" if i == 1 else (f"~{v:.0f}%" if i == 2 else f"{v:.2f}%" if i == 0 else f"{v:.1f}%")
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, txt, ha="center", va="bottom",
                fontsize=8.5, fontweight="bold" if i == 1 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("CIFAR-10 Test Top-1 Accuracy (%)")
    ax.set_ylim(82, 97.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("PyTorch/MPS Port Verification vs. Official SimCLR References")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig2_repro_comparison.{ext}"), bbox_inches="tight")

    cap2 = (
        "Figure 2: CIFAR-10 top-1 accuracy of our 400-epoch PyTorch run (kNN and 5-seed linear evaluation,\n"
        "with individual seed scores plotted) compared to the official ResNet-18 README (~91% at 1000 epochs)\n"
        "and the paper's Appendix B.9 ResNet-50 result (94.0%, batch size 1024, 1000 epochs)."
    )
    fig.text(0.5, -0.02, cap2, ha="center", va="top", fontsize=8.8, color="#222222", linespacing=1.35)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig2_repro_comparison_captioned.{ext}"),
                    bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    print("Saved figures to", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
