"""Construit l'archive d'entraînement du générateur (64x64 RGB + dataset.json).

Source : exclusivement ``data/splits/v2/train_reduced.csv``. Chaque fichier est contrôlé
contre son ``sha256`` figé, redimensionné en Lanczos (comme PlantDoc C1) et écrit dans un zip
reproductible (dates fixes, ordre du CSV) au format attendu par stylegan2-ada-pytorch.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["healthy", "early_blight", "late_blight", "septoria_leaf_spot", "tylcv"]
_FIXED_DATE = (2026, 1, 1, 0, 0, 0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_resized(path: Path, expected_sha256: str, resolution: int = 64) -> np.ndarray:
    """Charge une image, vérifie son empreinte, retourne un tableau HWC uint8 redimensionné."""
    raw = path.read_bytes()
    if sha256_bytes(raw) != expected_sha256:
        raise ValueError(f"Empreinte SHA-256 inattendue : {path}")
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        if rgb.size != (resolution, resolution):
            rgb = rgb.resize((resolution, resolution), Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def load_split_images(csv_path: Path, resolution: int = 64) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Retourne (images NHWC uint8, étiquettes int64, tableau) pour un CSV figé PlantVillage."""
    df = pd.read_csv(csv_path)
    unknown = set(df["class"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Classes inattendues dans {csv_path} : {unknown}")
    images = [load_resized(REPO_ROOT / str(p), str(s), resolution) for p, s in zip(df["path"], df["sha256"])]
    labels = np.array([CLASSES.index(c) for c in df["class"]], dtype=np.int64)
    return np.stack(images), labels, df


def build_train_zip(csv_path: Path, zip_path: Path, resolution: int = 64) -> dict:
    """Écrit le zip et retourne un résumé (effectifs, empreinte du zip)."""
    if csv_path.name != "train_reduced.csv":
        raise ValueError("Le générateur ne peut être entraîné que sur train_reduced.csv.")
    images, labels, _ = load_split_images(csv_path, resolution)
    counts = {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)}
    if set(counts.values()) != {100}:
        raise ValueError(f"Régime réduit attendu : 100 images par classe, obtenu {counts}")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".tmp.zip")
    label_list: list[list] = []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
        for i, (img, lab) in enumerate(zip(images, labels)):
            name = f"{CLASSES[lab]}/img_{i:04d}.png"
            buf = io.BytesIO()
            Image.fromarray(img, "RGB").save(buf, format="PNG", compress_level=6)
            zf.writestr(zipfile.ZipInfo(name, _FIXED_DATE), buf.getvalue())
            label_list.append([name, int(lab)])
        meta = json.dumps({"labels": label_list}, indent=0)
        zf.writestr(zipfile.ZipInfo("dataset.json", _FIXED_DATE), meta)
    tmp.replace(zip_path)
    return {"images": len(images), "counts": counts, "zip_sha256": sha256_bytes(zip_path.read_bytes())}
