# SimCLR (official recipe) — PyTorch/MPS reproduction on CIFAR-10

Port of `google-research/simclr` (TF1) logic to PyTorch for Apple Silicon (MPS). Code in `pytorch_mps/simclr_torch/`;
the original TF files in the repo root are untouched.

## Setup
```
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r pytorch_mps/requirements.txt
cd pytorch_mps && python -m pytest tests -q          # 8 tests
```
Versions: torch 2.15.0, torchvision 0.29.2, Python 3.11, MacBook Pro (M5 Pro, 24GB).

## Run
```
cd pytorch_mps
scripts/run_pretrain.sh            # add --resume to continue after interruption
scripts/run_linear_eval.sh runs/cifar10_r18_bs512_e400/encoder.pt
```

## Faithful to official (file -> official counterpart)
| Item | Value | Source |
|---|---|---|
| Loss | NT-Xent, tau=0.5, L2-normalized, loss = loss_a + loss_b | `objective.py` |
| Optimizer | LARS (classic momentum 0.9, eeta 1e-3, wd 1e-4; BN/bias excluded) | `lars_optimizer.py` |
| LR | base 1.0, linear scaling (x bs/256 = 2.0 @ bs512), 10-ep warmup, cosine | `model_util.py` |
| Augment | crop(0.08-1, 3/4-4/3, bicubic), flip, jitter(0.5; p=.8), gray(.2), no blur | `data_util.py` |
| Model | ResNet-18 CIFAR stem (3x3, no pool), zero-init last BN gamma, 3-layer head (128-d) | `resnet.py`, `model_util.py` |
| Linear eval | frozen encoder, Nesterov SGD lr 0.1*bs/256, wd 0, 100 ep, bs512, crop+flip | README |

## Known deviations (state in report)
- **Epochs: 400 (official README: 1000)** due to the local compute / deadline budget.
- Single device; BN stats over the full 2x512 batch (equivalent to the official global BN).
- LR schedule total steps = steps_per_epoch x epochs (drop-last batches; official uses N*epochs//bs + 1).
- Linear eval runs the frozen encoder in eval-mode BN (official TF graph keeps train-mode BN).
- Augmentation by torchvision (PIL) instead of tf.image: jitter/crop are equivalent in spec, not bit-identical.
- One pretrain seed; linear eval over 5 seeds (`0, 1, 2, 3, 4`).

## Results (M5 Pro MPS, ResNet-18, CIFAR-10, bs=512, 400 epochs)

### Pretraining trajectory (`runs/cifar10_r18_bs512_e400/log.csv`)
Total wall-clock time: **8.28 h** (avg **73.2 s/epoch** on Apple M5 Pro, MPS, fp32, `num_workers=8`).

| Epoch | Loss (`loss_a + loss_b`) | Contrastive Acc | LR | Monitor kNN Top-1 |
|---:|---:|---:|---:|---:|
| 1 | 12.8044 | 6.0% | 0.1979 | — |
| 10 | 11.3367 | 36.1% | 1.9979 | 58.29% |
| 50 | 10.8766 | 57.8% | 1.9486 | 74.90% |
| 100 | 10.7823 | 62.4% | 1.7486 | 79.55% |
| 200 | 10.6470 | 68.5% | 1.0403 | 84.49% |
| 300 | 10.5420 | 73.0% | 0.3073 | 86.71% |
| 400 | 10.5021 | 74.9% | 0.0000 | **87.56%** |

### Linear evaluation (`runs/cifar10_r18_bs512_e400/linear_eval.json`)
Frozen encoder + linear head trained for 100 epochs (Nesterov SGD, `lr=0.1 * bs/256 = 0.2`, `wd=0`, `bs=512`), 5 seeds (**1h 22m** total: `49m 54s` for seeds 0–2 + `32m 19s` for seeds 3–4):
- Seed 0: **89.56%**
- Seed 1: **89.51%**
- Seed 2: **89.59%**
- Seed 3: **89.58%**
- Seed 4: **89.59%**
- **Mean ± Std: `89.57% ± 0.03%`**

### Comparison with official SimCLR references
| Setup | Backbone | Batch Size | Epochs | CIFAR-10 Linear Eval Top-1 | Source |
|---|---|---:|---:|---:|---|
| **Ours (PyTorch/MPS)** | ResNet-18 | 512 | 400 | **89.57% ± 0.03%** | This run (5 eval seeds, 1 pretrain seed) |
| Official TF1 README | ResNet-18 | 512 | 1000 | ~91% | `google-research/simclr` README |
| Official Paper (App. B.9) | ResNet-50 | 1024 | 1000 | 94.0% | Chen et al. (2020), Appendix B.9 |

The ~1.43 pp gap relative to the official ResNet-18 README reference (~91%) is consistent with training for 400 epochs instead of 1000 epochs (cf. Appendix B.9, Figure B.7, showing continued gains between 400 and 1000 epochs on CIFAR-10). The ~4.43 pp gap to the paper's 94.0% headline CIFAR-10 number additionally reflects the smaller backbone (ResNet-18 vs. ResNet-50) and smaller batch size (512 vs. 1024).
