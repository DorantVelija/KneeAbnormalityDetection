"""Grad-CAM explainability module supporting ResNet50 and DenseNet121."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Compute class-discriminative Grad-CAM heatmaps for CNN backbones."""

    def __init__(self, model: nn.Module, arch: str = "resnet50") -> None:
        self.model = model
        self.model.eval()
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None

        target_layer = self._resolve_target_layer(model, arch)
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = None

    @staticmethod
    def _resolve_target_layer(model: nn.Module, arch: str) -> nn.Module:
        arch_key = arch.lower()
        if arch_key == "resnet50" and hasattr(model, "layer4"):
            return model.layer4[-1].conv3
        if arch_key == "densenet121" and hasattr(model, "features"):
            return model.features[-1]
        raise ValueError(f"Cannot resolve Grad-CAM target layer for arch='{arch}'.")

    def _save_activation(self, _module, _inputs, output: torch.Tensor) -> None:
        self.activations = output.detach()
        if output.requires_grad:
            self._bwd_handle = output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def close(self) -> None:
        """Remove registered PyTorch hooks."""
        self._fwd_handle.remove()
        if self._bwd_handle is not None:
            self._bwd_handle.remove()

    def __call__(
        self,
        x: torch.Tensor,
        class_idx: int | None = None,
        output_size: tuple[int, int] = (224, 224),
    ) -> tuple[np.ndarray, int, np.ndarray]:
        logits = self.model(x)
        probs = torch.sigmoid(logits).detach().cpu().numpy()[0]

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        assert self.gradients is not None and self.activations is not None
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)
        heatmap = cam.squeeze().cpu().numpy()
        heatmap = heatmap - np.min(heatmap)
        heatmap = heatmap / (np.max(heatmap) + 1e-7)
        return heatmap, class_idx, probs
