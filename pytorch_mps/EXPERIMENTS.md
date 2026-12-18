# Alternative Hypothesis Experiments — Hyperparameter & Run Guide

> **Purpose:** Compare the color-shortcut and task-difficulty hypotheses using crop and flip, color distortion, histogram equalization, cutout, and Gaussian noise.

## Quick Start (Run Alternative Hypothesis Suite)

**1. Pull latest code & verify tests**
```bash
git pull origin pytorch-mps && cd pytorch_mps
python -m pytest tests -q    # Two MPS-only tests skip on CUDA and CPU
```

**2. Run balanced 5-seed split** *(same 3:2 AWS/3060 ratio across all conditions; finishes all 6 core configs `weak → strong` first, then `med`)*
```bash
# On AWS g5.xlarge (seeds 0, 1, 2 — ~18h core + ~3h med):
python -u scripts/run_suite.py --seeds 0 1 2 --num_workers 4 && python -u scripts/run_suite.py --exps exp5m_equalize_cutout_med --seeds 0 1 2 --num_workers 4

# On Local RTX 3060 (seeds 3, 4 — ~19h core + ~3h med):
python -u scripts/run_suite.py --seeds 3 4 --num_workers 6 && python -u scripts/run_suite.py --exps exp5m_equalize_cutout_med --seeds 3 4 --num_workers 6
```
*(Optional: pass `--include_med` to run `weak → strong → med` within each seed instead, or `--dry_run` to preview commands.)*

**3. Aggregate all 5 seeds** *(after merging `runs/hyp/` from both machines)*
```bash
python scripts/run_suite.py --summary_only
```

**4. Follow-up Exp 6 — Stronger color jitter (`strength=1.0`)** *(runs separately from the default suite above; auto-included by `--summary_only` once run)*
```bash
# AWS (seeds 0,1,2 ≈ 3h):
python -u scripts/run_suite.py --exps exp6_simclr_color1.0 --seeds 0 1 2 --num_workers 4
# RTX 3060 (seeds 3,4 ≈ 3.2h):
python -u scripts/run_suite.py --exps exp6_simclr_color1.0 --seeds 3 4 --num_workers 6
```

**5. Follow-up Exp 7 — Histogram equalization followed by Gaussian noise**

```bash
# AWS
python -u scripts/run_suite.py --exps exp7_equalize_gaussian_noise --seeds 0 1 2 --num_workers 4
# Local RTX 3060
python -u scripts/run_suite.py --exps exp7_equalize_gaussian_noise --seeds 3 4 --num_workers 6
```

For a single machine, run `python -u scripts/run_suite.py --exps exp7_equalize_gaussian_noise` for all five seeds. Add `--dry_run` to preview. After merging the results, run `python scripts/run_suite.py --summary_only` and `python scripts/plot_hypothesis.py`. Figures 3 and 4 include Exp 7 once all five matched linear evaluations are complete.

---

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
| | Precision | `fp32` (no AMP) | Consistent with verified 400-ep baseline (`89.57% ± 0.03%`) |
| | **Pretrain Seeds** | **`0, 1, 2, 3, 4` (5 independent runs)** | Report `mean ± std` across pretrain seeds |
| **Linear Eval** | Protocol | Frozen encoder (eval BN) + zero-init linear head | Identical evaluation benchmark across all conditions |
| | Epochs / Batch Size | `100` / `512` | — |
| | Optimizer / LR | Nesterov SGD (`momentum=0.9`, `wd=0.0`), `lr=0.1 × bs/256 = 0.2` | No warmup, cosine decay to `0` |
| | Eval Augmentations | Train: RandomResizedCrop + Flip / Test: Raw `32×32` | Identical for all models (no equalization at eval time) |
| | Eval Seed | 1 matched seed (`seed = pretrain_seed`) | 5 fully independent end-to-end runs (eval-only seed std is `±0.03%`) |
| **Runtime** | `num_workers` | AWS `g5.xlarge`: `4`, Local RTX 3060: `6` | Performance tuning only; identical math |

---

## 3. Experimental Conditions (Pretrain Augmentation Only)

Every condition starts with the same geometric transforms:
`RandomResizedCrop(32, scale=(0.08, 1.0), ratio=(3/4, 4/3), bicubic)` → `RandomHorizontalFlip(p=0.5)`

| # | Config Name (`aug`) | Additional Transforms (Exact Order) | Role in Experiment |
|---|---|---|---|
| **1** | `no_color` | *(none)* → `ToTensor()` | Lower baseline with color shortcut intact |
| **2** | `simclr` | `RandomApply(ColorJitter(0.5), p=0.8)` → `RandomGrayscale(p=0.2)` → `ToTensor()` | **Paper baseline** *(unchanged from verified implementation)* |
| **3** | `equalize` | `RandomEqualize(p=1.0)` → `ToTensor()` | Tests whether reducing per-channel histogram differences improves representations |
| **4** | `equalize_color` | `RandomEqualize(p=1.0)` → `RandomApply(ColorJitter(0.5), p=0.8)` → `RandomGrayscale(p=0.2)` → `ToTensor()` | **Safety check** (verifies equalization itself does not destroy signal) |
| **5a** | `equalize_cutout_weak` | `RandomEqualize(p=1.0)` → `ToTensor()` → `RandomErasing(p=0.8, scale=(0.05, 0.20), ratio=(0.5, 2.0), value=0.5)` | Non-color task difficulty (weak: 5–20% area masked) |
| **5b** | `equalize_cutout_strong` | `RandomEqualize(p=1.0)` → `ToTensor()` → `RandomErasing(p=0.8, scale=(0.25, 0.50), ratio=(0.5, 2.0), value=0.5)` | Non-color task difficulty (strong: 25–50% area masked) |
| **6** | `simclr` (`exp6_simclr_color1.0.yaml`) | `RandomApply(ColorJitter(1.0), p=0.8)` → `RandomGrayscale(p=0.2)` → `ToTensor()` | **Follow-up:** tests whether stronger color distortion (`1.0` vs `0.5`) further helps via higher task difficulty |
| **7** | `equalize_gaussian_noise` | `RandomEqualize(p=1.0)` → `ToTensor()` → Gaussian noise with probability 0.8 and standard deviation 0.10 | Compare with equalization alone (#3) to measure the effect of noise. Cutout (#5) uses the same baseline. |

> **Optional 3rd (medium) cutout strength:** `configs/hyp/exp5m_equalize_cutout_med.yaml` (`aug: equalize_cutout_med`, `scale=(0.15, 0.35)`) is pre-configured and can be included at any time via `--include_med` or `--exps exp5m_equalize_cutout_med`. You can also pass custom `cutout_p` / `cutout_scale` / `cutout_ratio` / `cutout_value` keys in any YAML config using `aug: equalize_cutout`.
>
> Experiments 6 and 7 run only when selected with `--exps`. The full summary includes each follow-up once its directory exists in `runs/hyp/`.

### Key Implementation Details
- **Gaussian noise:** Each view independently receives noise with probability `noise_p=0.8`. Each pixel gets an independent zero-mean Gaussian offset with `noise_std=0.10` on the [0, 1] scale. The offset is shared across RGB channels. Clipping to [0, 1] can still change channel differences and histograms. Use the observed pair-matching accuracy to assess difficulty. The chosen noise level has not been calibrated to match cutout or jitter. For a different strength, use a new config filename with `--exps` to avoid resuming or skipping existing runs.
- **`RandomEqualize(p=1.0)` right after crop:** PyTorch's default is `p=0.5`, which leaves the shortcut intact on 25% of pairs and creates asymmetric pairs on 50%. Applying `p=1.0` after cropping equalizes each crop's per-channel histogram deterministically. *(Note: Baseline #2 does not use equalize, so existing #2 runs remain valid.)*
- **Order for #5 (`Equalize → ToTensor → RandomErasing`):** Masking must occur *after* equalization so constant mask pixels do not distort the histogram equalization step.
- **Cutout parameters (`p=0.8`, `value=0.5`):** `p=0.8` matches `ColorJitter`'s application probability (`p=0.8`). `value=0.5` equals the exact mean of a uniform `[0, 1]` equalized image, avoiding artificial brightness bias from black (`0.0`) boxes.
- **Linear evaluation consistency:** All models are evaluated on identical standard CIFAR-10 inputs (without equalization) so test accuracy measures representation quality on the same task. *(If #3 drops relative to #4, potential input-distribution / BN shift between equalized pretraining and raw evaluation will be noted in Discussion/Limitations.)*

---

### Color histogram shortcut check

Run `python scripts/check_shortcut.py` from `pytorch_mps/` with CIFAR-10 available under `data/`. This writes [the results](runs/hyp/shortcut_check.csv) for every configuration without training a model. To check selected augmentations separately, use

```bash
python scripts/check_shortcut.py --exps exp1_no_color exp3_equalize --out runs/hyp/crop_vs_equalize.csv
```

We sampled 1,000 distinct CIFAR-10 test images without replacement (seed 0) and drew two independent views per image. Each condition used the same images, crop coordinates and flips. For each of the 2,000 views, we selected the other view with minimum Hellinger distance between normalized color histograms. A match counts only if both views came from the same source image. Tied nearest neighbors split credit equally. No class labels, spatial coordinates or encoder features enter the match.

| Pretraining augmentation | Separate R, G, B histograms (32 bins each) | Joint RGB histogram (8 × 8 × 8 bins) |
|---|---:|---:|
| Random match among 1,999 candidates | 0.05% | 0.05% |
| Crop and flip | 58.40% | 79.55% |
| SimCLR color distortion (s = 0.5) | 5.20% | 8.60% |
| Equalization | 0.85% | 30.25% |
| Equalization + color distortion | 0.20% | 1.30% |

The joint histogram counts which red, green and blue intensities occur together at a pixel. Equalization substantially reduced retrieval from individual channels, yet the joint histogram still identified the correct partner for 605 of 2,000 queries. These results show that color information remains available after equalization. Whether a trained encoder uses it is a separate question.

The CSV stores rates as fractions. `pooled_top1` is the measure above. `cross_view_top1` restricts each query to the 1,000 views in the opposite set and averages both directions (chance 0.10%). Both measures use the same two views per image.

Run `python scripts/plot_shortcut.py` to generate Figure 5 from the pooled results. The script writes captioned and uncaptioned PDFs and 300 dpi PNGs to `figures/`.

## 4. Discriminating Prediction Table

| Condition | Paper Hypothesis (Color Shortcut) | Alternative Hypothesis (Task Difficulty) |
|---|---|---|
| **1 (`no_color`)** | Low | Low |
| **2 (`simclr`)** | High | High |
| **3 (`equalize`)** | **High (close to #2)** | **Low (near #1 or slight gain)** |
| **4 (`equalize_color`)** | High (close to #2 — safety check) | High (close to #2 — safety check) |
| **5a / 5b (`equalize + cutout`)** | Similar to #3 (or drops if over-masked) | **Rises substantially over #3 toward #2** |
| **7 (`equalize_gaussian_noise`)** | Limited gain over #3 if equalization already disrupted the shortcut | Improves over #3 if noise makes matching harder while preserving useful image content |

---

## 5. Compute, Balanced Hardware Split & Recovery Notes
- **Measured pretrain speed:** AWS `g5.xlarge` = `~30 s/epoch` (`~1.0 h/run` incl. 1-seed linear eval); Local RTX 3060 = `~50 s/epoch` (`~1.6 h/run` incl. eval).
- **Balanced hardware split (avoids hardware confounding):** Instead of assigning different conditions to different GPUs, every condition runs **seeds `0, 1, 2` on AWS** and **seeds `3, 4` on RTX 3060** (exact same 3:2 hardware ratio across every condition, finishing both machines at roughly the same time).
- **Crash recovery & seed-first ordering:** `run_suite.py` iterates **seed-outer** (completing all conditions for seed 0 before seed 1, etc.), automatically skips already-evaluated runs (`linear_eval.json`), skips pretrain if `encoder.pt` exists, and automatically passes `--resume` if interrupted mid-pretrain (`last.pt`).
- **Aggregation output:** `python scripts/run_suite.py --summary_only` writes `runs/hyp/summary.md` and `runs/hyp/summary.csv` with `mean ± std` across all completed seeds per condition.
