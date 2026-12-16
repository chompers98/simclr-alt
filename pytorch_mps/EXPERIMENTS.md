# Alternative Hypothesis Experiments — Hyperparameter & Design Spec

## 1. Research Question
- **Paper claim (SimCLR, Section 3.1 & Fig. 6):** Without color distortion, two random crops from the same image share similar color histograms, allowing the model to cheat via a **color-histogram shortcut** instead of learning semantic features.
- **Alternative hypothesis:** Color distortion mainly helps because it increases **contrastive task difficulty** (harder positive-pair matching / regularization), rather than specifically removing a color-histogram shortcut.

All experiments below change **only the pretraining augmentation pipeline** while keeping every other hyperparameter identical ("change one thing at a time").

---

## 2. Shared Fixed Hyperparameters (Identical Across All Conditions)

| Category | Hyperparameter | Value | Notes |
|---|---|---|---|
| **Data** | Dataset / Image Size | CIFAR-10 (50k train / 10k test), `32×32` | `[0, 1]` range, no mean/std normalization (matches official `data_util.py`) |
| **Model** | Backbone | CIFAR ResNet-18 | `3×3` conv stem (stride 1), no max-pool, zero-init last BN gamma |
| | Projection Head | 3-layer nonlinear MLP → `128-d` | Final BN has no bias/center (matches official `run.py` default) |
| **Pretrain** | Epochs / Batch Size | **`100`** / **`512`** | `drop_last=True` (97 steps/epoch, 9,700 total steps) |
| | Loss | NT-Xent (`tau=0.5`, `hidden_norm=True`) | `loss_a + loss_b` |
| | Optimizer | LARS (`momentum=0.9`, `eeta=1e-3`, `wd=1e-4`) | BN & bias parameters excluded from WD and layer adaptation |
| | Learning Rate | `base_lr=1.0` × linear scaling (`bs/256 = 2.0`) | 10-epoch linear warmup → cosine decay to `0` |
| | Precision | `fp32` (no AMP) | Consistent with verified 400-ep baseline (`89.55% ± 0.04%`) |
| | **Pretrain Seeds** | **`0, 1, 2, 3, 4` (5 independent runs)** | Report `mean ± std` across pretrain seeds |
| **Linear Eval** | Protocol | Frozen encoder (eval BN) + zero-init linear head | Identical evaluation benchmark across all conditions |
| | Epochs / Batch Size | `100` / `512` | — |
| | Optimizer / LR | Nesterov SGD (`momentum=0.9`, `wd=0.0`), `lr=0.1 × bs/256 = 0.2` | No warmup, cosine decay to `0` |
| | Eval Augmentations | Train: RandomResizedCrop + Flip / Test: Raw `32×32` | Identical for all models (no equalization at eval time) |
| | Eval Seed | 1 matched seed (`seed = pretrain_seed`) | 5 fully independent end-to-end runs (eval-only seed std is `±0.04%`) |
| **Runtime** | `num_workers` | AWS `g5.xlarge`: `4`, Local RTX 3060: `6` | Performance tuning only; identical math |

---

## 3. Experimental Conditions (Pretrain Augmentation Only)

Every condition starts with the same geometric transforms:
`RandomResizedCrop(32, scale=(0.08, 1.0), ratio=(3/4, 4/3), bicubic)` → `RandomHorizontalFlip(p=0.5)`

| # | Config Name (`aug`) | Additional Transforms (Exact Order) | Role in Experiment |
|---|---|---|---|
| **1** | `no_color` | *(none)* → `ToTensor()` | Lower baseline with color shortcut intact |
| **2** | `simclr` | `RandomApply(ColorJitter(0.5), p=0.8)` → `RandomGrayscale(p=0.2)` → `ToTensor()` | **Paper baseline** *(unchanged from verified implementation)* |
| **3** | `equalize` | `RandomEqualize(p=1.0)` → `ToTensor()` | Removes per-channel color histogram shortcut |
| **4** | `equalize_color` | `RandomEqualize(p=1.0)` → `RandomApply(ColorJitter(0.5), p=0.8)` → `RandomGrayscale(p=0.2)` → `ToTensor()` | **Safety check** (verifies equalization itself does not destroy signal) |
| **5a** | `equalize_cutout_weak` | `RandomEqualize(p=1.0)` → `ToTensor()` → `RandomErasing(p=0.8, scale=(0.05, 0.20), ratio=(0.5, 2.0), value=0.5)` | Non-color task difficulty (weak: 5–20% area masked) |
| **5b** | `equalize_cutout_strong` | `RandomEqualize(p=1.0)` → `ToTensor()` → `RandomErasing(p=0.8, scale=(0.25, 0.50), ratio=(0.5, 2.0), value=0.5)` | Non-color task difficulty (strong: 25–50% area masked) |

> **Optional 3rd (medium) cutout strength:** `configs/hyp/exp5m_equalize_cutout_med.yaml` (`aug: equalize_cutout_med`, `scale=(0.15, 0.35)`) is pre-configured and can be included at any time via `--include_med` or `--exps exp5m_equalize_cutout_med`. You can also pass custom `cutout_p` / `cutout_scale` / `cutout_ratio` / `cutout_value` keys in any YAML config using `aug: equalize_cutout`.

### Key Implementation Details
- **`RandomEqualize(p=1.0)` right after crop:** PyTorch's default is `p=0.5`, which leaves the shortcut intact on 25% of pairs and creates asymmetric pairs on 50%. Applying `p=1.0` after cropping equalizes each crop's per-channel histogram deterministically. *(Note: Baseline #2 does not use equalize, so existing #2 runs remain valid.)*
- **Order for #5 (`Equalize → ToTensor → RandomErasing`):** Masking must occur *after* equalization so constant mask pixels do not distort the histogram equalization step.
- **Cutout parameters (`p=0.8`, `value=0.5`):** `p=0.8` matches `ColorJitter`'s application probability (`p=0.8`). `value=0.5` equals the exact mean of a uniform `[0, 1]` equalized image, avoiding artificial brightness bias from black (`0.0`) boxes.
- **Linear evaluation consistency:** All models are evaluated on identical standard CIFAR-10 inputs (without equalization) so test accuracy measures representation quality on the same task. *(If #3 drops relative to #4, potential input-distribution / BN shift between equalized pretraining and raw evaluation will be noted in Discussion/Limitations.)*

---

## 4. Discriminating Prediction Table

| Condition | Paper Hypothesis (Color Shortcut) | Alternative Hypothesis (Task Difficulty) |
|---|---|---|
| **1 (`no_color`)** | Low | Low |
| **2 (`simclr`)** | High | High |
| **3 (`equalize`)** | **High (close to #2)** | **Low (near #1 or slight gain)** |
| **4 (`equalize_color`)** | High (close to #2 — safety check) | High (close to #2 — safety check) |
| **5a / 5b (`equalize + cutout`)** | Similar to #3 (or drops if over-masked) | **Rises substantially over #3 toward #2** |

---

## 5. Compute, Balanced Hardware Split & Commands
- **Measured pretrain speed:** AWS `g5.xlarge` = `~30 s/epoch` (`~1.0 h/run` incl. 1-seed linear eval); Local RTX 3060 = `~50 s/epoch` (`~1.6 h/run` incl. eval).
- **Balanced hardware split (avoids hardware confounding):** Instead of assigning different conditions to different GPUs, every condition runs **seeds `0, 1, 2` on AWS** and **seeds `3, 4` on RTX 3060**. That gives the exact same 3:2 hardware ratio across all conditions and finishes both machines almost simultaneously (~18–19 hours for 6 core configs):

```bash
cd pytorch_mps

# On AWS g5.xlarge (18 runs ≈ 18h; seeds 0, 1, 2 across all 6 conditions):
python -u scripts/run_suite.py --seeds 0 1 2 --num_workers 4

# On Local RTX 3060 (12 runs ≈ 19h; seeds 3, 4 across all 6 conditions):
python -u scripts/run_suite.py --seeds 3 4 --num_workers 6
```

- **3rd cutout strength (`med`, run after `weak` and `strong`):** Either pass `--include_med` (runs `weak → strong → med` per seed), or chain it after the 6 core configs so all seeds of `weak` and `strong` finish first:
```bash
# AWS g5.xlarge (all 6 core configs across seeds 0,1,2 first, then med):
python -u scripts/run_suite.py --seeds 0 1 2 --num_workers 4 && python -u scripts/run_suite.py --exps exp5m_equalize_cutout_med --seeds 0 1 2 --num_workers 4

# Local RTX 3060 (all 6 core configs across seeds 3,4 first, then med):
python -u scripts/run_suite.py --seeds 3 4 --num_workers 6 && python -u scripts/run_suite.py --exps exp5m_equalize_cutout_med --seeds 3 4 --num_workers 6
```
- **Crash recovery & seed-first ordering:** `run_suite.py` iterates **seed-outer** (completing all 6 conditions for seed 0 before seed 1, etc.), automatically skips already-evaluated runs, and automatically passes `--resume` if interrupted mid-pretrain.
- **Aggregating results:** Copy the `runs/hyp/*/seed_*/` folders from both machines into one `runs/hyp/` directory and run:
```bash
python scripts/run_suite.py --summary_only
```
This prints and writes `runs/hyp/summary.md` and `runs/hyp/summary.csv` with `mean ± std` across all 5 seeds per condition.
