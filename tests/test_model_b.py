"""Contrats CPU de B, sans données réelles ni sous-module StyleGAN2-ADA."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.train_auxiliary import load_aux_config
from src.data.gan_dataset import CLASSES
from src.models.auxiliary_classifier import AuxiliaryClassifier, classification_consistency, file_sha256, load_frozen_auxiliary
from src.training.stylegan2ada_trainer import load_config


class TinyGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(7, 3 * 64 * 64)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.projection(torch.cat((z, c), 1)).reshape(-1, 3, 64, 64).tanh()


def test_auxiliary_configuration_and_class_order(tmp_path: Path) -> None:
    cfg = load_aux_config(REPO_ROOT / "configs/auxiliary.yaml")
    b = load_config(REPO_ROOT / "configs/model_b.yaml")
    assert cfg["classes"] == b["data"]["classes"] == CLASSES
    assert cfg["train_split"] == b["data"]["train_split"]
    assert b["training"] == load_config(REPO_ROOT / "configs/model_a.yaml")["training"]
    bad = dict(cfg, train_split="data/splits/v2/train_pool.csv")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_aux_config(path)


def test_frozen_auxiliary_and_gradient_to_generator(tmp_path: Path) -> None:
    torch.manual_seed(4)
    checkpoint = tmp_path / "aux.pt"
    split = "data/splits/v2/train_reduced.csv"
    fingerprint = file_sha256(REPO_ROOT / split)
    torch.save(dict(model=AuxiliaryClassifier().state_dict(), classes=CLASSES,
                    train_split=split, train_csv_sha256=fingerprint), checkpoint)
    aux = load_frozen_auxiliary(checkpoint, torch.device("cpu"),
                                expected_split="data/splits/v2/train_reduced.csv")
    assert not aux.training and all(not p.requires_grad for p in aux.parameters())
    gen = TinyGenerator()
    z = torch.randn(2, 2)
    c = torch.eye(5)[:2]
    loss = classification_consistency(gen, aux, z, c, 0.1)
    loss.backward()
    assert torch.isfinite(loss) and gen.projection.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in aux.parameters())
    bad = tmp_path / "wrong.pt"
    torch.save(dict(model=AuxiliaryClassifier().state_dict(), classes=CLASSES[::-1],
                    train_split=split, train_csv_sha256=fingerprint), bad)
    with pytest.raises(ValueError):
        load_frozen_auxiliary(bad, torch.device("cpu"), expected_split="data/splits/v2/train_reduced.csv")
