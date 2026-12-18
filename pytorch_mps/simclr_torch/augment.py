"""Augmentation pipelines (pluggable via AUGMENTATIONS registry).

Mirrors official data_util.py for the paper baseline ('simclr'):
  pretrain: random_crop_with_resize (area 0.08-1, aspect 3/4-4/3, bicubic)
            -> random flip -> color jitter (p=0.8, strength s: b/c/s=0.8s, hue=0.2s,
            random order) -> random grayscale (p=0.2). No blur for CIFAR-10.
  finetune: crop + flip, no color distortion. Eval: identity (no crop for 32px).
Inputs stay in [0, 1]; no mean/std normalization (as in the official code).

Alternative-hypothesis conditions (color-shortcut vs. task-difficulty):
  1. no_color               : Crop + Flip (color shortcut intact)
  2. simclr                 : Crop + Flip + ColorJitter(0.5) + Grayscale (paper)
  3. equalize               : Crop + Flip + Equalize(p=1.0)
  4. equalize_color         : Crop + Flip + Equalize(p=1.0) + ColorJitter + Grayscale
  5. equalize_cutout_weak   : Crop + Flip + Equalize(p=1.0) + RandomErasing(scale 0.05-0.20)
     equalize_cutout_med    : Crop + Flip + Equalize(p=1.0) + RandomErasing(scale 0.15-0.35) [optional]
     equalize_cutout_strong : Crop + Flip + Equalize(p=1.0) + RandomErasing(scale 0.25-0.50)
     equalize_cutout        : Parametric version controlled by cutout_* config keys
  7. equalize_gaussian_noise: Crop + Flip + Equalize(p=1.0) + Gaussian noise shared across RGB
"""
import math
from functools import partial

import torch
from torchvision import transforms as T

BICUBIC = T.InterpolationMode.BICUBIC


def _base_geo(size):
    return [
        T.RandomResizedCrop(size, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3),
                            interpolation=BICUBIC),
        T.RandomHorizontalFlip(),
    ]


def _color_ops(strength):
    s = strength
    return [
        T.RandomApply([T.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)], p=0.8),
        T.RandomGrayscale(p=0.2),
    ]


def _maybe_blur(size, use_blur):
    if not use_blur:
        return []
    k = int(0.1 * size) // 2 * 2 + 1
    return [T.RandomApply([T.GaussianBlur(k, sigma=(0.1, 2.0))], p=0.5)]


def no_color_pretrain(size=32, **_):
    """Exp 1: Crop + Flip only (no color distortion, no equalization)."""
    return T.Compose(_base_geo(size) + [T.ToTensor()])


def simclr_pretrain(size=32, color_jitter_strength=0.5, use_blur=False, **_):
    """Exp 2: Official SimCLR CIFAR-10 pretrain augmentation."""
    ops = (_base_geo(size) + _color_ops(color_jitter_strength)
           + _maybe_blur(size, use_blur) + [T.ToTensor()])
    return T.Compose(ops)


def equalize_pretrain(size=32, **_):
    """Exp 3: Crop + Flip + deterministic histogram equalization (p=1.0)."""
    return T.Compose(_base_geo(size) + [T.RandomEqualize(p=1.0), T.ToTensor()])


def equalize_color_pretrain(size=32, color_jitter_strength=0.5, use_blur=False, **_):
    """Exp 4 (safety check): Equalize(p=1.0) followed by SimCLR color distortion."""
    ops = (_base_geo(size) + [T.RandomEqualize(p=1.0)]
           + _color_ops(color_jitter_strength)
           + _maybe_blur(size, use_blur) + [T.ToTensor()])
    return T.Compose(ops)


def equalize_cutout_pretrain(size=32, cutout_p=0.8, cutout_scale=(0.05, 0.20),
                             cutout_ratio=(0.5, 2.0), cutout_value=0.5, **_):
    """Exp 5: Equalize(p=1.0) -> ToTensor -> RandomErasing (Cutout).

    Masking runs AFTER equalization so constant mask pixels do not distort the
    equalized histogram. value=0.5 matches the exact mean of uniform [0, 1].
    """
    return T.Compose([
        *_base_geo(size),
        T.RandomEqualize(p=1.0),
        T.ToTensor(),
        T.RandomErasing(p=cutout_p, scale=tuple(cutout_scale),
                        ratio=tuple(cutout_ratio), value=cutout_value),
    ])


def _add_gaussian_noise(image, std):
    # One independent draw per pixel, broadcast over RGB to avoid color jitter.
    noise = torch.randn_like(image[:1]) * std
    return (image + noise).clamp(0, 1)


def equalize_gaussian_noise_pretrain(size=32, noise_p=0.8, noise_std=0.10, **_):
    """Exp 7: start with the Exp 3 equalized tensor, then sample noise per view."""
    if not 0 <= noise_p <= 1:
        raise ValueError("noise_p must be in [0, 1]")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    return T.Compose([
        equalize_pretrain(size),
        T.RandomApply([partial(_add_gaussian_noise, std=noise_std)], p=noise_p),
    ])


def finetune_train(size=32, **_):
    return T.Compose(_base_geo(size) + [T.ToTensor()])


def eval_transform(size=32, **_):
    return T.ToTensor()


AUGMENTATIONS = {
    "no_color": no_color_pretrain,
    "simclr": simclr_pretrain,
    "equalize": equalize_pretrain,
    "equalize_color": equalize_color_pretrain,
    "equalize_gaussian_noise": equalize_gaussian_noise_pretrain,
    "equalize_cutout": equalize_cutout_pretrain,
    "equalize_cutout_weak": partial(equalize_cutout_pretrain, cutout_scale=(0.05, 0.20)),
    "equalize_cutout_med": partial(equalize_cutout_pretrain, cutout_scale=(0.15, 0.35)),
    "equalize_cutout_strong": partial(equalize_cutout_pretrain, cutout_scale=(0.25, 0.50)),
    "finetune": finetune_train,
    "eval": eval_transform,
}


def build_augmentation(name, **kwargs):
    return AUGMENTATIONS[name](**kwargs)
