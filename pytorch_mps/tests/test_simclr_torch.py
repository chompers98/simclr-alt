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


def test_hypothesis_augmentations_shape_and_range():
    from PIL import Image
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    names = [
        "no_color", "simclr", "equalize", "equalize_color",
        "equalize_cutout", "equalize_cutout_weak", "equalize_cutout_med",
        "equalize_cutout_strong", "equalize_gaussian_noise",
    ]
    for name in names:
        tf = augment.build_augmentation(name, size=32, color_jitter_strength=0.5)
        out = tf(img)
        assert out.shape == (3, 32, 32), name
        assert 0.0 <= out.min().item() and out.max().item() <= 1.0, name


def test_no_color_preserves_solid_rgb():
    from PIL import Image
    arr = np.full((32, 32, 3), [200, 100, 50], dtype=np.uint8)
    tf = augment.build_augmentation("no_color", size=32)
    out = tf(Image.fromarray(arr))
    expected = torch.tensor([200, 100, 50], dtype=torch.float32)[:, None, None] / 255.0
    assert torch.allclose(out, expected, atol=1e-2)


def test_equalize_is_deterministic_p1():
    from PIL import Image
    # Low-contrast gradient spanning [100, 131]; equalize(p=1.0) must always stretch range.
    grad = np.linspace(100, 131, 32, dtype=np.uint8)[None, :, None]
    arr = np.broadcast_to(grad, (32, 32, 3)).copy()
    img = Image.fromarray(arr)
    tf = augment.build_augmentation("equalize", size=32)
    for _ in range(10):
        out = tf(img)
        assert (out.max() - out.min()).item() > 0.8


def test_cutout_strength_ordering_and_fill_value():
    from PIL import Image
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    weak = augment.build_augmentation("equalize_cutout_weak", size=32, cutout_p=1.0)
    strong = augment.build_augmentation("equalize_cutout_strong", size=32, cutout_p=1.0)
    torch.manual_seed(0)
    w_frac = np.mean([(weak(img) == 0.5).all(dim=0).float().mean().item() for _ in range(40)])
    s_frac = np.mean([(strong(img) == 0.5).all(dim=0).float().mean().item() for _ in range(40)])
    assert 0.04 < w_frac < s_frac < 0.55


def test_gaussian_noise_is_independent_per_view_and_shared_across_rgb():
    from PIL import Image

    img = Image.new("RGB", (32, 32), (128, 128, 128))
    tf = augment.build_augmentation("equalize_gaussian_noise", noise_p=1, noise_std=0.05)
    torch.manual_seed(7)
    a, b = tf(img), tf(img)
    torch.manual_seed(7)
    assert torch.equal(a, tf(img))
    assert not torch.equal(a, b)
    assert torch.equal(a, a[:1].expand_as(a))
    assert a.mean().item() == pytest.approx(128 / 255, abs=0.01)
    assert a.std().item() == pytest.approx(0.05, abs=0.005)
    noisy = augment.build_augmentation("equalize_gaussian_noise", noise_p=1, noise_std=2)
    clipped = noisy(img)
    assert clipped.min() == 0 and clipped.max() == 1


def test_gaussian_noise_disabled_matches_equalization():
    from PIL import Image

    # Use a narrow range so skipping equalization would fail the comparison.
    img = Image.fromarray(np.random.default_rng(7).integers(100, 132, (32, 32, 3), dtype=np.uint8))
    torch.manual_seed(3)
    reference = augment.build_augmentation("equalize")(img)
    for kwargs in ({"noise_p": 0}, {"noise_p": 1, "noise_std": 0}):
        torch.manual_seed(3)
        tf = augment.build_augmentation("equalize_gaussian_noise", **kwargs)
        assert torch.equal(tf(img), reference)


@pytest.mark.parametrize("kwargs", [{"noise_p": -0.1}, {"noise_p": 1.1}, {"noise_std": -1},
                                    {"noise_std": float("nan")}])
def test_gaussian_noise_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        augment.build_augmentation("equalize_gaussian_noise", **kwargs)


def test_hyp_configs_share_identical_fixed_hyperparameters():
    import glob
    import os
    import yaml

    cfg_dir = os.path.join(os.path.dirname(__file__), "..", "configs", "hyp")
    from scripts.run_suite import ALL_EXPS, EXTRA_EXPS
    core_paths = [os.path.join(cfg_dir, name + ".yaml") for name in ALL_EXPS]
    assert len(core_paths) == 7
    assert set(glob.glob(os.path.join(cfg_dir, "*.yaml"))) == {
        os.path.join(cfg_dir, name + ".yaml") for name in ALL_EXPS + EXTRA_EXPS
    }
    shared_keys = [
        "image_size", "batch_size", "epochs", "learning_rate",
        "learning_rate_scaling", "warmup_epochs", "weight_decay", "momentum",
        "temperature", "hidden_norm", "proj_out_dim", "num_proj_layers",
        "use_blur", "knn_every",
    ]
    cfgs = [yaml.safe_load(open(p)) for p in core_paths]
    ref = {k: cfgs[0][k] for k in shared_keys}
    for p, c in zip(core_paths, cfgs):
        assert {k: c[k] for k in shared_keys} == ref, f"Mismatch in {p}"
        assert c["color_jitter_strength"] == 0.5, f"Unexpected color_jitter in {p}"
        assert c["aug"] in augment.AUGMENTATIONS

    # Optional follow-up: identical fixed hyperparameters except color_jitter_strength=1.0
    exp6 = yaml.safe_load(open(os.path.join(cfg_dir, "exp6_simclr_color1.0.yaml")))
    assert {k: exp6[k] for k in shared_keys} == ref
    assert exp6["aug"] == "simclr" and exp6["color_jitter_strength"] == 1.0

    exp7 = yaml.safe_load(open(os.path.join(cfg_dir, "exp7_equalize_gaussian_noise.yaml")))
    assert {k: exp7[k] for k in shared_keys} == ref
    assert exp7["aug"] == "equalize_gaussian_noise"
    assert exp7["noise_p"] == 0.8 and exp7["noise_std"] == 0.10


def test_run_suite_dry_run(tmp_path):
    import os
    import subprocess
    import sys

    root = os.path.join(os.path.dirname(__file__), "..")
    res6 = subprocess.run(
        [sys.executable, "scripts/run_suite.py", "--runs_root", str(tmp_path),
         "--seeds", "0", "--dry_run"],
        cwd=root, capture_output=True, text=True, check=True,
    )
    assert res6.stdout.count("-m simclr_torch.pretrain") == 6
    assert res6.stdout.count("-m simclr_torch.linear_eval") == 6

    res7 = subprocess.run(
        [sys.executable, "scripts/run_suite.py", "--runs_root", str(tmp_path),
         "--seeds", "0", "--include_med", "--dry_run"],
        cwd=root, capture_output=True, text=True, check=True,
    )
    assert res7.stdout.count("-m simclr_torch.pretrain") == 7
    assert res7.stdout.count("-m simclr_torch.linear_eval") == 7
    # weak -> strong -> med ordering
    w_i = res7.stdout.index("exp5a_equalize_cutout_weak")
    s_i = res7.stdout.index("exp5b_equalize_cutout_strong")
    m_i = res7.stdout.index("exp5m_equalize_cutout_med")
    assert w_i < s_i < m_i
    assert "exp6_simclr_color1.0" not in res7.stdout
    assert "exp7_equalize_gaussian_noise" not in res7.stdout

    for exp in ("exp6_simclr_color1.0", "exp7_equalize_gaussian_noise"):
        extra = subprocess.run(
            [sys.executable, "scripts/run_suite.py", "--runs_root", str(tmp_path),
             "--exps", exp, "--seeds", "0", "--dry_run"],
            cwd=root, capture_output=True, text=True, check=True,
        )
        assert extra.stdout.count("-m simclr_torch.pretrain") == 1
        assert extra.stdout.count("-m simclr_torch.linear_eval") == 1
        assert exp + ".yaml" in extra.stdout


def test_noise_summary_includes_only_finished_seeds(tmp_path):
    import csv
    from scripts import run_suite

    name = "exp7_equalize_gaussian_noise"
    assert name not in run_suite.summary_exps(tmp_path)
    complete = tmp_path / name / "seed_0"
    complete.mkdir(parents=True)
    (complete / "linear_eval.json").write_text('{"mean": 0.75}')
    (tmp_path / name / "seed_1").mkdir()
    run_suite.summarize(tmp_path, run_suite.summary_exps(tmp_path))
    with (tmp_path / "summary.csv").open(newline="") as f:
        rows = {row["experiment"]: row for row in csv.DictReader(f)}
    assert "exp3_equalize" in rows
    assert rows[name]["seeds"] == "0"
    assert rows[name]["n_seeds"] == "1"
    assert float(rows[name]["linear_eval_mean"]) == 0.75
