
"""Tests for the minimal fixed-patch ViT."""

import pytest


@pytest.fixture
def model_dependencies():
    """Skip model tests when optional PyTorch is unavailable."""
    torch = pytest.importorskip("torch")

    from ep_apt.models.fixed_patch import TinyFixedPatchViT

    return torch, TinyFixedPatchViT


def test_tiny_vit_forward_and_backward(model_dependencies):
    torch, TinyFixedPatchViT = model_dependencies

    model = TinyFixedPatchViT(image_side=64)
    x = torch.randn(2, 3, 64, 64)

    y = model(x)

    assert y.shape == (2, 1)

    y.sum().backward()

    assert model.patch_embed.weight.grad is not None
    assert torch.isfinite(model.patch_embed.weight.grad).all()


def test_tiny_vit_rejects_shape(model_dependencies):
    torch, TinyFixedPatchViT = model_dependencies

    model = TinyFixedPatchViT(image_side=64)

    with pytest.raises(ValueError, match="Expected RGB"):
        model(torch.zeros(1, 1, 64, 64))
