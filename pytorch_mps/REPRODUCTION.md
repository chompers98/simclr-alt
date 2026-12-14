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
- One pretrain seed; linear eval over 3 seeds.

## Results
(filled after the run)
