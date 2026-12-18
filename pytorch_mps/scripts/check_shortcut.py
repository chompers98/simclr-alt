"""Test same-image retrieval from color histograms alone, without an encoder.

From pytorch_mps:
  python scripts/check_shortcut.py
  python scripts/check_shortcut.py --exps exp1_no_color exp3_equalize --out comparison.csv
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.datasets import CIFAR10
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from simclr_torch.augment import build_augmentation


def histograms(view):
    """Discard spatial positions. Return marginal RGB and joint RGB counts."""
    rgb = view.numpy().reshape(3, -1)
    # Map [0,1] to uniform bins, including a value of exactly 1 in the last bin.
    channels = np.minimum((rgb * 32).astype(np.int64), 31)
    marginal = np.concatenate([np.bincount(c, minlength=32) for c in channels])
    r, g, b = channels // 4
    joint = np.bincount((r * 8 + g) * 8 + b, minlength=8**3)
    return marginal, joint


def describe_views(images, seeds, transform):
    """Keep pairs adjacent. Reuse the same geometry for each experiment."""
    features = []
    for image, pair in zip(images, seeds):
        source = Image.fromarray(image)
        for seed in pair:
            # Crop and flip come first in every pipeline. Reseed the CPU RNG
            # per view so later transforms cannot shift the next view's crop.
            torch.default_generator.manual_seed(int(seed))
            features.append(histograms(transform(source)))
    return np.stack([f[0] for f in features]), np.stack([f[1] for f in features])


def retrieval(hist):
    """Top-1 rates among all other views and among opposite-view candidates."""
    # The dot product of square roots ranks normalized histograms by
    # increasing Hellinger distance. One row per view, ordered A0,B0,A1,B1,...
    roots = np.sqrt(hist / hist.sum(axis=1, keepdims=True))
    similarity = roots @ roots.T
    np.fill_diagonal(similarity, -np.inf)
    rows = np.arange(len(hist))
    mate = rows ^ 1

    def score():
        # Expected credit under uniform tie breaking, including identical views.
        winners = np.isclose(similarity, similarity.max(axis=1, keepdims=True),
                             rtol=0, atol=1e-12)
        return float(np.mean(winners[rows, mate] / winners.sum(axis=1)))

    pooled = score()
    # Also match the pretraining metric's A vs B candidate pool, both ways.
    similarity[::2, ::2] = -np.inf
    similarity[1::2, 1::2] = -np.inf
    return pooled, score()


def main():
    configs = {p.stem: p for p in sorted((ROOT / "configs/hyp").glob("*.yaml"))}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exps", nargs="+", choices=configs, default=list(configs))
    parser.add_argument("--num_images", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/hyp/shortcut_check.csv")
    args = parser.parse_args()

    test = CIFAR10(root=args.data_dir, train=False, download=False)
    n = args.num_images
    if not 2 <= n <= len(test):
        parser.error(f"--num_images must be between 2 and {len(test)}")
    rng = np.random.default_rng(args.seed)
    images = test.data[rng.choice(len(test), n, replace=False)]
    seeds = rng.integers(0, 2**32, size=(n, 2))
    print(f"{n} CIFAR-10 test images, {2*n} queries, seed {args.seed}")
    print(f"Chance: {1/(2*n-1):.3%} pooled, {1/n:.3%} cross-view")
    print(f"{'Experiment':34} {'Histogram':16} {'Pooled':>9} {'Cross-view':>12}")
    rows = []
    for name in args.exps:
        cfg = yaml.safe_load(configs[name].read_text(encoding="utf-8"))
        transform = build_augmentation(cfg["aug"], size=cfg["image_size"], **cfg)
        features = describe_views(images, seeds, transform)
        for kind, hist in zip(("marginal_3x32", "joint_8x8x8"), features):
            pooled, cross = retrieval(hist)
            print(f"{name:34} {kind:16} {pooled:9.2%} {cross:12.2%}", flush=True)
            rows.append(dict(experiment=name, histogram=kind, seed=args.seed, images=n,
                             queries=2*n, pooled_top1=pooled, pooled_chance=1/(2*n-1),
                             cross_view_top1=cross, cross_view_chance=1/n))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
