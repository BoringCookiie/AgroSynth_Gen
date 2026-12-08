"""Petit classifieur différentiable réservé à la perte de cohérence de B."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.data.gan_dataset import CLASSES, REPO_ROOT


class AuxiliaryClassifier(nn.Module):
    def __init__(self, n_classes: int = len(CLASSES)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 3
        for width in (32, 64, 128, 128):
            layers.extend((nn.Conv2d(channels, width, 3, padding=1), nn.GroupNorm(8, width),
                           nn.LeakyReLU(0.2), nn.AvgPool2d(2)))
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(128 * 4 * 4, n_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, 64, 64):
            raise ValueError("Entrée attendue : NCHW RGB 64x64.")
        return self.head(self.features(images).flatten(1))


def image_float(images: torch.Tensor) -> torch.Tensor:
    """Convertit les uint8 réels en [0,1] sans modifier les données."""
    return images.float().div(255)


def classification_consistency(generator: nn.Module, classifier: nn.Module, z: torch.Tensor,
                               onehot: torch.Tensor, lambda_cls: float) -> torch.Tensor:
    """CE sur les classes conditionnelles ; même mise à l'échelle que les pixels réels."""
    if lambda_cls < 0:
        raise ValueError("lambda_cls doit être positif ou nul.")
    generated = generator(z, onehot)
    logits = classifier(((generated.float() + 1) / 2).clamp(0, 1))
    return F.cross_entropy(logits, onehot.argmax(dim=1)) * lambda_cls


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_auxiliary(path: Path, device: torch.device, *, expected_split: str) -> nn.Module:
    """Charge uniquement un auxiliaire entraîné sur le split autorisé et le gèle."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != CLASSES or checkpoint["train_split"] != expected_split:
        raise ValueError("Classes ou split d'entraînement incompatibles avec le modèle B.")
    if checkpoint.get("train_csv_sha256") != file_sha256(REPO_ROOT / expected_split):
        raise ValueError("Le CSV train_reduced diffère de celui utilisé pour l'auxiliaire.")
    model = AuxiliaryClassifier().to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False)
