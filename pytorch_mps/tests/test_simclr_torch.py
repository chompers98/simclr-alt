import math

import numpy as np
import pytest
import torch

from simclr_torch import augment
from simclr_torch.device import get_device
from simclr_torch.lars import LARS
from simclr_torch.losses import contrastive_loss
from simclr_torch.resnet import SimCLR, ResNet18
from simclr_torch.schedule import lr_at_step


def ref_loss(h, tau):
    """Naive numpy NT-Xent, written independently of the TF formulation.
    Official loss = loss_a + loss_b, each a mean over N anchors of -log softmax
    over {2N-1 others (excluding self)} for the positive."""
    h = h / np.linalg.norm(h, axis=1, keepdims=True)
    n = len(h) // 2
    total = 0.0
    for i in range(2 * n):
        pos = (i + n) % (2 * n)
        sims = np.array([h[i] @ h[j] / tau for j in range(2 * n) if j != i])
        pos_s = h[i] @ h[pos] / tau
        total += -(pos_s - np.log(np.exp(sims).sum()))
    return total / n  # sum of two per-view means == (sum over 2N anchors)/N


def test_loss_matches_naive_reference():
    torch.manual_seed(0)
    h = torch.randn(16, 8, dtype=torch.float64)
    loss, logits_ab, labels = contrastive_loss(h, 0.5)
    assert loss.item() == pytest.approx(ref_loss(h.numpy(), 0.5), rel=1e-6)
    assert logits_ab.shape == (8, 8) and labels.tolist() == list(range(8))


def test_loss_perfect_alignment_low():
    z = torch.eye(8)
    z = torch.cat([z, z])
    loss, ab, lab = contrastive_loss(z, 0.1)
    assert loss.item() < 1e-2 and (ab.argmax(1) == lab).all()


def test_lars_single_step_matches_hand_computation():
    w = torch.nn.Parameter(torch.tensor([[3.0, 4.0]]))   # ndim 2 -> adapted + wd
    b = torch.nn.Parameter(torch.tensor([1.0, 2.0]))     # ndim 1 -> excluded
    w.grad = torch.tensor([[0.3, 0.4]])
    b.grad = torch.tensor([0.5, 0.5])
    opt = LARS([w, b], lr=0.1, momentum=0.9, weight_decay=0.01, eeta=0.001)
    w0, b0 = w.detach().clone(), b.detach().clone()
    opt.step()
    g = torch.tensor([[0.3, 0.4]]) + 0.01 * w0
    trust = 0.001 * w0.norm() / g.norm()
    assert torch.allclose(w.detach(), w0 - 0.1 * trust * g, atol=1e-7)
    assert torch.allclose(b.detach(), b0 - 0.1 * torch.tensor([0.5, 0.5]), atol=1e-7)
    # second step: momentum accumulates
    w.grad = torch.tensor([[0.3, 0.4]])
    w1 = w.detach().clone()
    opt.step()
    g2 = torch.tensor([[0.3, 0.4]]) + 0.01 * w1
    v1 = 0.1 * trust * g
    v2 = 0.9 * v1 + 0.1 * (0.001 * w1.norm() / g2.norm()) * g2
    assert torch.allclose(w.detach(), w1 - v2, atol=1e-7)


def test_schedule_shape():
    peak = 1.0 * 512 / 256
    kw = dict(base_lr=1.0, batch_size=512, total_steps=1000, warmup_steps=100)
    assert lr_at_step(0, **kw) == 0.0
    assert lr_at_step(50, **kw) == pytest.approx(peak / 2)
    assert lr_at_step(100, **kw) == pytest.approx(peak)
    assert lr_at_step(550, **kw) == pytest.approx(peak / 2)
    assert lr_at_step(1000, **kw) == pytest.approx(0.0, abs=1e-9)


def test_model_shapes_and_params():
    m = SimCLR()
    n_enc = sum(p.numel() for p in m.encoder.parameters())
    assert 11.1e6 < n_enc < 11.3e6  # CIFAR ResNet-18 ~11.17M
    h, z = m(torch.randn(4, 3, 32, 32))
    assert h.shape == (4, 512) and z.shape == (4, 128)
    # zero-init last BN gamma in blocks
    assert m.encoder.layers[0].bn2.weight.abs().sum() == 0
    # last projection BN has no trainable center
    assert not m.head.net[-1].bias.requires_grad


def test_augment_two_views_differ_and_range():
    from PIL import Image
    img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
    tf = augment.build_augmentation("simclr", size=32, color_jitter_strength=0.5)
    a, b = tf(img), tf(img)
    assert a.shape == (3, 32, 32) and 0 <= a.min() and a.max() <= 1
    assert not torch.allclose(a, b)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu_forward_and_loss():
    torch.manual_seed(0)
    m = SimCLR().train()
    x = torch.rand(16, 3, 32, 32)
    _, z_cpu = m(x)
    l_cpu, _, _ = contrastive_loss(z_cpu, 0.5)
    m2 = SimCLR().train()
    m2.load_state_dict(m.state_dict())
    m2 = m2.to("mps")
    _, z_mps = m2(x.to("mps"))
    l_mps, _, _ = contrastive_loss(z_mps, 0.5)
    assert l_mps.item() == pytest.approx(l_cpu.item(), rel=1e-3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_train_steps_no_nan_and_loss_decreases():
    torch.manual_seed(0)
    dev = get_device()
    m = SimCLR().to(dev).train()
    opt = LARS(m.parameters(), lr=0.5, weight_decay=1e-4)
    x = torch.rand(64, 3, 32, 32, device=dev)
    losses = []
    for _ in range(15):
        _, z = m(torch.cat([x, x.flip(3)]))
        loss, _, _ = contrastive_loss(z, 0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(math.isfinite(l) for l in losses)
    assert losses[-1] < losses[0]
