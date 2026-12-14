"""Augmentation pipelines (pluggable via AUGMENTATIONS registry).

Mirrors official data_util.py:
  pretrain: random_crop_with_resize (area 0.08-1, aspect 3/4-4/3, bicubic)
            -> random flip -> color jitter (p=0.8, strength s: b/c/s=0.8s, hue=0.2s,
            random order) -> random grayscale (p=0.2). No blur for CIFAR-10.
  finetune: crop + flip, no color distortion. Eval: identity (no crop for 32px).
Inputs stay in [0, 1]; no mean/std normalization (as in the official code).
"""
from torchvision import transforms as T

BICUBIC = T.InterpolationMode.BICUBIC


def simclr_pretrain(size=32, color_jitter_strength=0.5, use_blur=False):
    s = color_jitter_strength
    ops = [
        T.RandomResizedCrop(size, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3),
                            interpolation=BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)], p=0.8),
        T.RandomGrayscale(p=0.2),
    ]
    if use_blur:
        k = int(0.1 * size) // 2 * 2 + 1
        ops.append(T.RandomApply([T.GaussianBlur(k, sigma=(0.1, 2.0))], p=0.5))
    ops.append(T.ToTensor())
    return T.Compose(ops)


def finetune_train(size=32, **_):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3),
                            interpolation=BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])


def eval_transform(size=32, **_):
    return T.ToTensor()


AUGMENTATIONS = {
    "simclr": simclr_pretrain,        # <- hypothesis hook: register new pipelines here
    "finetune": finetune_train,
    "eval": eval_transform,
}


def build_augmentation(name, **kwargs):
    return AUGMENTATIONS[name](**kwargs)
