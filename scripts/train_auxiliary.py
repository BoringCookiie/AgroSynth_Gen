"""Entraîne l'auxiliaire de B sur train_reduced v2 ; val v2 sert seulement à choisir best.pt."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.gan_dataset import CLASSES, load_split_images
from src.models.auxiliary_classifier import AuxiliaryClassifier, file_sha256, image_float


def load_aux_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg["classes"] != CLASSES or cfg["resolution"] != 64:
        raise ValueError("Classes ou résolution incompatibles avec A.")
    if cfg["train_split"] != "data/splits/v2/train_reduced.csv" or cfg["val_split"] != "data/splits/v2/val.csv":
        raise ValueError("Seuls train_reduced et val v2 sont autorisés.")
    if min(cfg["epochs"], cfg["batch_size"], cfg["patience"]) < 1:
        raise ValueError("epochs, batch_size et patience doivent être positifs.")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/auxiliary.yaml")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--max-epochs", type=int, default=None, help="Essai court ; sauvegarde dans --run-dir.")
    ap.add_argument("--run-dir", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_aux_config(args.config)
    epochs = min(cfg["epochs"], args.max_epochs) if args.max_epochs is not None else cfg["epochs"]
    if epochs < 1:
        ap.error("--max-epochs doit être positif")
    run_dir = args.run_dir or REPO_ROOT / "experiments" / cfg["run_name"]
    if (run_dir / "best.pt").exists():
        raise FileExistsError(f"Checkpoint déjà présent : {run_dir / 'best.pt'} ; choisir un autre --run-dir.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible.")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])

    train_path, val_path = (REPO_ROOT / cfg[k] for k in ("train_split", "val_split"))
    train_x, train_y, _ = load_split_images(train_path, 64)
    val_x, val_y, _ = load_split_images(val_path, 64)
    if len(train_x) != 500 or any(int((train_y == i).sum()) != 100 for i in range(5)):
        raise ValueError("train_reduced doit contenir exactement 100 images réelles par classe.")
    train = TensorDataset(image_float(torch.from_numpy(train_x).permute(0, 3, 1, 2)), torch.from_numpy(train_y))
    val = TensorDataset(image_float(torch.from_numpy(val_x).permute(0, 3, 1, 2)), torch.from_numpy(val_y))
    loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
    val_loader = DataLoader(val, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    model = AuxiliaryClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    best_score, best_loss, stale = -1.0, float("inf"), 0
    run_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
        model.eval()
        predictions, targets, val_loss = [], [], 0.0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                val_loss += criterion(logits, y.to(device)).item() * len(y)
                predictions.extend(logits.argmax(1).cpu().tolist())
                targets.extend(y.tolist())
        val_loss /= len(val)
        score = float(f1_score(targets, predictions, labels=list(range(5)), average="macro", zero_division=0))
        print(f"epoch={epoch} train_ce={train_loss / len(train):.4f} val_ce={val_loss:.4f} val_f1_macro={score:.4f}", flush=True)
        if score > best_score or (score == best_score and val_loss < best_loss):
            best_score, best_loss, stale = score, val_loss, 0
            checkpoint = dict(model=model.state_dict(), classes=CLASSES, train_split=cfg["train_split"],
                              train_csv_sha256=file_sha256(train_path), val_split=cfg["val_split"],
                              epoch=epoch, val_f1_macro=score, val_ce=val_loss, config=cfg)
            torch.save(checkpoint, run_dir / "best.pt")
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    (run_dir / "result.json").write_text(json.dumps(dict(best_epoch=torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["epoch"],
                                                        val_f1_macro=best_score, val_ce=best_loss, train_csv_sha256=file_sha256(train_path)), indent=2),
                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
