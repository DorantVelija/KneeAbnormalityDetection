"""Backbone factory and checkpoint utilities for knee MRI classification."""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import DenseNet121_Weights, ResNet50_Weights


SUPPORTED_ARCHITECTURES = ("resnet50", "densenet121")


def _make_head(in_features: int, num_classes: int, dropout: float) -> nn.Module:
    if dropout > 0.0:
        return nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return nn.Linear(in_features, num_classes)


def create_model(
    arch: str = "resnet50",
    num_classes: int = 12,
    pretrained: bool = True,
    dropout: float = 0.0,
    device: torch.device | None = None,
) -> nn.Module:
    """Create a ResNet50 or DenseNet121 multi-label classification model."""
    arch_key = arch.lower()
    if arch_key == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = _make_head(model.fc.in_features, num_classes, dropout)
    elif arch_key == "densenet121":
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = _make_head(model.classifier.in_features, num_classes, dropout)
    else:
        raise ValueError(
            f"Unsupported architecture '{arch}'. Supported: {SUPPORTED_ARCHITECTURES}"
        )

    if device is not None:
        model = model.to(device)
    return model


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> nn.Module:
    """Load model weights safely across PyTorch versions and devices."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model
