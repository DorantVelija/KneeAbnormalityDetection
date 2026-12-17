"""Unit tests for src/knee_abnormality/models.py (backbone factory, checkpoint I/O).

All tests use pretrained=False to avoid any network dependency (downloading ImageNet
weights) so the suite runs offline and in CI.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from knee_abnormality.models import create_model, load_checkpoint


@pytest.mark.parametrize("arch", ["resnet50", "densenet121"])
def test_create_model_forward_pass_shape(arch, pathology_cols):
    model = create_model(arch, num_classes=len(pathology_cols), pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, len(pathology_cols))


def test_create_model_unsupported_architecture_raises():
    with pytest.raises(ValueError):
        create_model("not_a_real_arch", num_classes=12, pretrained=False)


def test_create_model_with_dropout_inserts_dropout_layer():
    model = create_model("resnet50", num_classes=12, pretrained=False, dropout=0.5)
    assert isinstance(model.fc, nn.Sequential)
    assert any(isinstance(m, nn.Dropout) for m in model.fc)


def test_create_model_without_dropout_is_plain_linear():
    model = create_model("resnet50", num_classes=12, pretrained=False, dropout=0.0)
    assert isinstance(model.fc, nn.Linear)


def test_create_model_moves_to_requested_device():
    model = create_model("resnet50", num_classes=12, pretrained=False, device=torch.device("cpu"))
    assert next(model.parameters()).device.type == "cpu"


def test_load_checkpoint_round_trip(tmp_path):
    device = torch.device("cpu")
    model = create_model("resnet50", num_classes=12, pretrained=False, device=device)
    ckpt_path = tmp_path / "ckpt.pth"
    torch.save(model.state_dict(), ckpt_path)

    fresh = create_model("resnet50", num_classes=12, pretrained=False, device=device)
    load_checkpoint(fresh, ckpt_path, device)

    for (n1, p1), (n2, p2) in zip(model.state_dict().items(), fresh.state_dict().items()):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_load_checkpoint_missing_file_raises(tmp_path):
    model = create_model("resnet50", num_classes=12, pretrained=False)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(model, tmp_path / "does_not_exist.pth", torch.device("cpu"))
