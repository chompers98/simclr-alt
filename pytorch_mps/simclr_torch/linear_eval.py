"""Linear evaluation: frozen pretrained encoder + linear head, official finetune settings.

Official (README): fine_tune_after_block=4, zero_init_logits_layer, momentum(Nesterov) optimizer,
lr=0.1 (x bs/256, linear scaling), wd=0, 100 epochs, bs512, warmup 0, cosine decay;
train preprocessing = random crop + flip (no color distortion); eval = raw image.
Deviation: encoder BN runs in eval mode (running stats) since it is frozen.

python -m simclr_torch.linear_eval --ckpt runs/.../encoder.pt --seeds 0 1 2
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import augment
from .data import OneViewDataset, load_cifar10, make_loader
from .device import get_device
from .pretrain import set_seed
from .resnet import ResNet18
from .schedule import lr_at_step


@torch.no_grad()
def evaluate(encoder, head, loader, device):
    head.eval()
    correct = total = 0
    for x, y in loader:
        logits = head(encoder(x.to(device)))
        correct += (logits.argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / total


def run_seed(encoder, device, args, seed, x_tr, y_tr, x_te, y_te):
    set_seed(seed)
    head = nn.Linear(encoder.out_dim, 10).to(device)
    nn.init.zeros_(head.weight)  # zero_init_logits_layer
    nn.init.zeros_(head.bias)
    tr_tf = augment.build_augmentation("finetune", size=32)
    loader = make_loader(OneViewDataset(x_tr, y_tr, tr_tf), args.batch_size, True, True,
                         args.num_workers, seed)
    te_loader = make_loader(OneViewDataset(x_te, y_te, augment.build_augmentation("eval")),
                            1000, False, False, 0)
    opt = torch.optim.SGD(head.parameters(), lr=0.0, momentum=0.9, nesterov=True,
                          weight_decay=args.weight_decay)
    total = len(loader) * args.epochs
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        head.train()
        for x, y in loader:
            lr = lr_at_step(step, args.lr, args.batch_size, total, 0, "linear")
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.no_grad():
                h = encoder(x.to(device))
            loss = F.cross_entropy(head(h), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            acc = evaluate(encoder, head, te_loader, device)
            print(f"seed {seed} epoch {epoch+1} loss {loss.item():.3f} test_acc {acc:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out")
    args = ap.parse_args()

    device = get_device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu")
    encoder = ResNet18()
    encoder.load_state_dict(ck["encoder"])
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    x_tr, y_tr = load_cifar10(args.data_dir, True)
    x_te, y_te = load_cifar10(args.data_dir, False)

    accs = [run_seed(encoder, device, args, s, x_tr, y_tr, x_te, y_te) for s in args.seeds]
    res = dict(seeds=args.seeds, accs=accs, mean=float(np.mean(accs)),
               std=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, args=vars(args))
    print(json.dumps(res, indent=2))
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "linear_eval.json")
    json.dump(res, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
