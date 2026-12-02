import pytest

torch = pytest.importorskip("torch")

from ep_apt.models.fixed_patch import TinyFixedPatchViT


def test_tiny_vit_forward_and_backward():
    model = TinyFixedPatchViT(image_side=64)
    x = torch.randn(2, 3, 64, 64)
    y = model(x)
    assert y.shape == (2, 1)
    y.sum().backward()
    assert model.patch_embed.weight.grad is not None
    assert torch.isfinite(model.patch_embed.weight.grad).all()


def test_tiny_vit_rejects_shape():
    model = TinyFixedPatchViT(image_side=64)
    with pytest.raises(ValueError, match="Expected RGB"):
        model(torch.zeros(1, 1, 64, 64))
