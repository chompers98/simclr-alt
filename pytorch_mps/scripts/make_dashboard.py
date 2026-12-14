"""Regenerate a markdown status dashboard from the pretrain log.

python scripts/make_dashboard.py [--run runs/cifar10_r18_bs512_e400] [--out STATUS.md]
"""
import argparse
import csv
import datetime as dt
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/cifar10_r18_bs512_e400")
    ap.add_argument("--out", default="STATUS.md")
    ap.add_argument("--total_epochs", type=int, default=400)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(a.run, "log.csv"))))
    last = rows[-1]
    ep = int(last["epoch"])
    secs = [float(r["epoch_sec"]) for r in rows[-20:]]
    sec = sum(secs) / len(secs)
    remain_h = (a.total_epochs - ep) * sec / 3600
    eta = dt.datetime.now() + dt.timedelta(hours=remain_h)
    pct = 100 * ep / a.total_epochs
    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))

    knn = [(int(r["epoch"]), float(r["knn_acc"])) for r in rows if r["knn_acc"]]
    sample = rows[:: max(1, len(rows) // 40)]
    if sample[-1] is not last:
        sample.append(last)
    xs = ", ".join(r["epoch"] for r in sample)
    loss = ", ".join(f"{float(r['loss']):.3f}" for r in sample)
    acc = ", ".join(f"{float(r['contrast_acc']):.3f}" for r in sample)

    md = f"""# SimCLR CIFAR-10 Reproduction — Status Dashboard

_Updated: {dt.datetime.now():%Y-%m-%d %H:%M} (regenerate: `python scripts/make_dashboard.py`)_

## Pretrain progress
`{bar}` **{ep}/{a.total_epochs} epochs ({pct:.1f}%)**

| Metric | Value |
|---|---|
| Config | ResNet-18, CIFAR-10, bs512, LARS, tau 0.5, 400 ep (official: 1000) |
| Device | Apple M5 Pro (MPS), fp32 |
| Speed | {sec:.1f} s/epoch (last 20 avg) |
| Remaining | ~{remain_h:.1f} h  →  ETA {eta:%a %b %d %H:%M} |
| Latest loss | {float(last['loss']):.4f} |
| Contrastive acc | {float(last['contrast_acc']):.3f} |
| Current LR | {float(last['lr']):.4f} |
| kNN acc (monitor) | {'; '.join(f'ep{e}: {k:.1%}' for e, k in knn[-3:]) or 'n/a yet'} |

```mermaid
xychart-beta
    title "Contrastive loss (sum of 2 views)"
    x-axis "epoch" [{xs}]
    y-axis "loss"
    line [{loss}]
```

```mermaid
xychart-beta
    title "Contrastive accuracy (train)"
    x-axis "epoch" [{xs}]
    y-axis "acc"
    line [{acc}]
```

## Pipeline
| # | Step | Status |
|---|---|---|
| 1 | Clone fork, MPS env (uv, py3.11, torch) | ✅ done |
| 2 | Port official TF logic to PyTorch (`pytorch_mps/`) | ✅ done |
| 3 | Unit tests (8) + MPS/CPU consistency | ✅ pass |
| 4 | Smoke test (2 ep, ~75 s/ep) | ✅ done |
| 5 | Pretrain 400 ep | 🔄 {ep}/{a.total_epochs} |
| 6 | Linear eval x3 seeds (100 ep) | ⏳ after pretrain |
| 7 | Compare to paper, fill `REPRODUCTION.md` | ⏳ |
| 8 | Add alternative hypothesis (team decides) | ⏳ pending decision |
| 9 | Push to fork (needs `seongminlee-usc` login) | ⏳ on request |

## Deviations from the official recipe (report these)
- 400 epochs vs 1000; one pretrain seed (linear eval: 3 seeds)
- torchvision (PIL) augmentation instead of `tf.image`
- Linear-eval encoder BN in eval mode
- Single device; schedule steps = steps/epoch x epochs

## Commands
```
cd pytorch_mps
scripts/run_pretrain.sh --resume                 # continue if interrupted
scripts/run_linear_eval.sh runs/cifar10_r18_bs512_e400/encoder.pt
tail -f runs/pretrain_e400.log                   # live log
```
"""
    open(a.out, "w").write(md)
    print(f"wrote {a.out}: epoch {ep}/{a.total_epochs}")


if __name__ == "__main__":
    main()
