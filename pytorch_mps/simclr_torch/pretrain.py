"""SimCLR pretraining on CIFAR-10 (single device, MPS/CUDA/CPU).

python -m simclr_torch.pretrain --config configs/cifar10_r18_bs512.yaml [--epochs N] [--resume]
"""
import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import yaml

from . import augment
from .data import TwoViewDataset, OneViewDataset, load_cifar10, make_loader
from .device import get_device, synchronize
from .knn import extract_features, knn_accuracy
from .lars import LARS
from .losses import contrastive_loss
from .resnet import SimCLR
from .schedule import lr_at_step


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--max_steps", type=int, help="stop early after N steps (smoke test)")
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out_dir")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k in ["epochs", "batch_size", "num_workers", "seed", "out_dir"]:
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    return cfg, a


def save_ckpt(path, model, opt, epoch, step, cfg):
    tmp = path + ".tmp"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch,
                    step=step, cfg=cfg), tmp)
    os.replace(tmp, path)


def main():
    cfg, args = parse()
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    os.makedirs(cfg["out_dir"], exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(cfg["out_dir"], "config.yaml"), "w"))
    print(f"device={device} torch={torch.__version__}", flush=True)

    bs = cfg["batch_size"]
    x_tr, y_tr = load_cifar10(cfg["data_dir"], train=True)
    x_te, y_te = load_cifar10(cfg["data_dir"], train=False)
    aug_keys = ("cutout_p", "cutout_scale", "cutout_ratio", "cutout_value", "noise_p", "noise_std")
    extra_aug = {k: cfg[k] for k in aug_keys if k in cfg}
    tf = augment.build_augmentation(
        cfg["aug"], size=cfg["image_size"],
        color_jitter_strength=cfg["color_jitter_strength"], use_blur=cfg["use_blur"],
        **extra_aug)
    train_loader = make_loader(TwoViewDataset(x_tr, y_tr, tf), bs, True, True,
                               cfg["num_workers"], cfg["seed"])
    ev = augment.build_augmentation("eval")
    knn_tr = make_loader(OneViewDataset(x_tr, y_tr, ev), 1000, False, False, 0)
    knn_te = make_loader(OneViewDataset(x_te, y_te, ev), 1000, False, False, 0)

    model = SimCLR(cfg["proj_out_dim"], cfg["num_proj_layers"]).to(device)
    opt = LARS(model.parameters(), lr=0.0, momentum=cfg["momentum"],
               weight_decay=cfg["weight_decay"])

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = int(round(cfg["warmup_epochs"] * steps_per_epoch))
    ckpt_path = os.path.join(cfg["out_dir"], "last.pt")
    start_epoch, step = 0, 0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, step = ck["epoch"], ck["step"]
        print(f"resumed from epoch {start_epoch}", flush=True)

    log_path = os.path.join(cfg["out_dir"], "log.csv")
    new_log = not os.path.exists(log_path) or start_epoch == 0
    logf = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["epoch", "step", "loss", "contrast_acc", "lr", "epoch_sec", "knn_acc"])

    t_start = time.time()
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, loss_sum, acc_sum, n = time.time(), 0.0, 0.0, 0
        for x1, x2, _ in train_loader:
            lr = lr_at_step(step, cfg["learning_rate"], bs, total_steps, warmup_steps,
                            cfg["learning_rate_scaling"])
            for g in opt.param_groups:
                g["lr"] = lr
            x = torch.cat([x1, x2]).to(device, non_blocking=True)
            _, z = model(x)
            loss, logits_ab, labels = contrastive_loss(
                z, cfg["temperature"], cfg["hidden_norm"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += loss.item()
            acc_sum += (logits_ab.argmax(1) == labels).float().mean().item()
            n += 1
            if not np.isfinite(loss_sum):
                raise RuntimeError("non-finite loss")
            if args.max_steps and step >= args.max_steps:
                break
        synchronize(device)
        sec = time.time() - t0
        knn = ""
        if cfg["knn_every"] and ((epoch + 1) % cfg["knn_every"] == 0 or epoch + 1 == cfg["epochs"]):
            ftr, ytr = extract_features(model.encoder, knn_tr, device)
            fte, yte = extract_features(model.encoder, knn_te, device)
            knn = f"{knn_accuracy(ftr, ytr, fte, yte):.4f}"
        row = [epoch + 1, step, loss_sum / n, acc_sum / n, lr, round(sec, 1), knn]
        log.writerow(row)
        logf.flush()
        elapsed = (time.time() - t_start) / 3600
        print(f"epoch {epoch+1}/{cfg['epochs']} loss {loss_sum/n:.4f} acc {acc_sum/n:.3f} "
              f"lr {lr:.4f} {sec:.1f}s knn {knn} elapsed {elapsed:.2f}h", flush=True)
        save_ckpt(ckpt_path, model, opt, epoch + 1, step, cfg)
        if args.max_steps and step >= args.max_steps:
            break
    torch.save(dict(encoder=model.encoder.state_dict(), cfg=cfg),
               os.path.join(cfg["out_dir"], "encoder.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
