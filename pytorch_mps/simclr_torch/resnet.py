"""CIFAR ResNet-18 + SimCLR projection head, following official resnet.py/model_util.py.

- cifar_stem: 3x3 conv stride 1, no max-pool.
- BN: eps 1e-5, TF decay 0.9 -> torch momentum 0.1; last BN in each block zero-init gamma.
- Convs use variance-scaling (fan_in) init; projection-head dense layers use N(0, 0.01).
- Projection head ('nonlinear', 3 layers): [Dense(no bias)+BN+ReLU] x2, then Dense(no bias)+BN(no center).
"""
import torch
import torch.nn as nn

BN_EPS = 1e-5
BN_MOMENTUM = 0.1


def _bn(c, zero_gamma=False):
    bn = nn.BatchNorm2d(c, eps=BN_EPS, momentum=BN_MOMENTUM)
    if zero_gamma:
        nn.init.zeros_(bn.weight)
    return bn


class BasicBlock(nn.Module):
    def __init__(self, inp, planes, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, planes, 3, stride, 1, bias=False)
        self.bn1 = _bn(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = _bn(planes, zero_gamma=True)
        self.shortcut = None
        if stride != 1 or inp != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inp, planes, 1, stride, 0, bias=False), _bn(planes))

    def forward(self, x):
        sc = x if self.shortcut is None else self.shortcut(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + sc)


class ResNet18(nn.Module):
    out_dim = 512

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False), _bn(64), nn.ReLU(inplace=True))
        cfg = [(64, 1), (128, 2), (256, 2), (512, 2)]
        layers, inp = [], 64
        for planes, stride in cfg:
            layers.append(BasicBlock(inp, planes, stride))
            layers.append(BasicBlock(planes, planes, 1))
            inp = planes
        self.layers = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        # kaiming re-init must not undo zero-gamma (BN not touched above).

    def forward(self, x):
        x = self.layers(self.stem(x))
        return x.mean(dim=(2, 3))


class ProjectionHead(nn.Module):
    def __init__(self, in_dim=512, out_dim=128, num_layers=3):
        super().__init__()
        mods, d = [], in_dim
        for j in range(num_layers):
            last = j == num_layers - 1
            dim = out_dim if last else in_dim
            lin = nn.Linear(d, dim, bias=False)
            nn.init.normal_(lin.weight, std=0.01)
            bn = nn.BatchNorm1d(dim, eps=BN_EPS, momentum=BN_MOMENTUM)
            if last:  # official: use_bias=False -> BN has scale but no center
                nn.init.zeros_(bn.bias)
                bn.bias.requires_grad_(False)
            mods += [lin, bn]
            if not last:
                mods.append(nn.ReLU(inplace=True))
            d = dim
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class SimCLR(nn.Module):
    def __init__(self, proj_out_dim=128, num_proj_layers=3):
        super().__init__()
        self.encoder = ResNet18()
        self.head = ProjectionHead(self.encoder.out_dim, proj_out_dim, num_proj_layers)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h)
