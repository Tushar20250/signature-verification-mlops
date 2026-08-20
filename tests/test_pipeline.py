import torch
import pytest

from src.models import (
    ResNet50Encoder,
    SwinTinyEncoder,
    contrastive,
    triplet,
)

def test_contrastive_loss_is_finite():
    z1 = torch.nn.functional.normalize(torch.randn(4, 256), dim=1)
    z2 = torch.nn.functional.normalize(torch.randn(4, 256), dim=1)
    y = torch.tensor([1., 0., 1., 0.])
    loss = contrastive(z1, z2, y)
    assert torch.isfinite(loss)
    assert loss.item() >= 0

def test_triplet_loss_is_finite():
    a = torch.nn.functional.normalize(torch.randn(4, 256), dim=1)
    p = torch.nn.functional.normalize(torch.randn(4, 256), dim=1)
    n = torch.nn.functional.normalize(torch.randn(4, 256), dim=1)
    loss = triplet(a, p, n)
    assert torch.isfinite(loss)
    assert loss.item() >= 0

@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not required for unit test")
def test_resnet_output_dimension_cpu_or_gpu():
    model = ResNet50Encoder().eval()
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        z = model(x)
    assert z.shape == (1, 256)
    assert torch.isfinite(z).all()

def test_resnet_output_dimension():
    model = ResNet50Encoder().eval()
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        z = model(x)
    assert z.shape == (1, 256)
    assert torch.isfinite(z).all()

def test_swin_output_dimension():
    model = SwinTinyEncoder().eval()
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        z = model(x)
    assert z.shape == (1, 256)
    assert torch.isfinite(z).all()

def test_l2_normalized_embeddings():
    model = ResNet50Encoder().eval()
    x = torch.randn(2, 1, 224, 224)
    with torch.no_grad():
        z = model(x)
    norms = torch.linalg.vector_norm(z, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
