import numpy as np
import pytest
import torch

from scripts.check_shortcut import describe_views, histograms, retrieval
from simclr_torch.augment import build_augmentation


def test_same_marginals_different_rgb_combinations():
    # Black/white and red/cyan have the same three individual histograms.
    bw = torch.tensor([[[0., 1.]], [[0., 1.]], [[0., 1.]]])
    rc = bw.clone()
    rc[0] = rc[0].flip(-1)
    marginal, joint = histograms(bw)
    other_marginal, other_joint = histograms(rc)
    assert np.array_equal(marginal, other_marginal)
    assert not np.array_equal(joint, other_joint)
    assert np.array_equal(joint, histograms(bw.flip(-1))[1])
    assert joint.sum() == 2 and marginal.sum() == 6


def test_retrieval_excludes_self_and_requires_same_source():
    pairs = np.repeat(np.eye(3), 2, axis=0)
    assert retrieval(pairs) == (1., 1.)
    assert retrieval(pairs[[0, 3, 2, 5, 4, 1]]) == (0., 0.)
    assert retrieval(np.ones((6, 3))) == pytest.approx((1/5, 1/3))


def test_pooled_and_cross_view_candidates_differ():
    # A0 and A1 are identical, as are B0 and B1. Cross-view pairs all tie.
    assert retrieval(np.tile(np.eye(2), (2, 1))) == (0., 0.5)


def test_equalized_views_use_matching_geometry_and_independent_seeds():
    from torchvision.transforms import functional as F

    rng = np.random.default_rng(4)
    images = rng.integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    seeds = rng.integers(0, 2**32, (3, 2))
    baseline = build_augmentation("no_color")
    equalized = build_augmentation("equalize")

    def equalize_same_crop(img):
        return F.to_tensor(F.equalize(F.to_pil_image(baseline(img))))

    actual = describe_views(images, seeds, equalized)
    expected = describe_views(images, seeds, equalize_same_crop)
    for got, ref in zip(actual, expected):
        np.testing.assert_array_equal(got, ref)
        assert not np.array_equal(got[0], got[1])
