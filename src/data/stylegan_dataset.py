"""Préparation déterministe des datasets 64x64 pour StyleGAN2-ADA (Phase 3).

Construit un dossier compatible avec ``training.dataset.ImageFolderDataset`` de
``NVlabs/stylegan2-ada-pytorch`` (images PNG 64x64 RGB + ``dataset.json`` avec
encodage entier canonique sur 5 classes) sans dépendre de ``pandas``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES: tuple[str, ...] = (
    "healthy",
    "early_blight",
    "late_blight",
    "septoria_leaf_spot",
    "tylcv",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}
DEFAULT_RESOLUTION = 64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split_rows(csv_path: Path) -> list[dict[str, str]]:
    """Lit un fichier CSV de partition figée (data/splits/v2/*.csv)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Fichier de partition introuvable : {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Partition vide : {csv_path}")
    return rows


def build_stylegan_dataset(
    csv_path: Path,
    output_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    resolution: int = DEFAULT_RESOLUTION,
    verify_sha256: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convertit un split CSV figé en dossier PNG 64x64 + ``dataset.json`` StyleGAN2-ADA.

    Parameters
    ----------
    csv_path:
        Chemin vers le CSV figé (ex. ``data/splits/v2/train_reduced.csv``).
    output_dir:
        Dossier cible (non versionné, sous ``data/processed/``).
    repo_root:
        Racine du dépôt permettant de résoudre les chemins relatifs du CSV.
    resolution:
        Résolution carrée cible (par défaut ``64``).
    verify_sha256:
        Si True, vérifie l'empreinte SHA-256 de chaque image source avant recadrage.
    overwrite:
        Si True, recrée intégralement ``output_dir`` s'il existe déjà.
    """
    rows = load_split_rows(csv_path)

    if output_dir.exists():
        if not overwrite:
            existing_json = output_dir / "dataset.json"
            existing_manifest = output_dir / "manifest.json"
            if existing_json.is_file() and existing_manifest.is_file():
                manifest = json.loads(existing_manifest.read_text(encoding="utf-8"))
                if (
                    manifest.get("source_csv_sha256") == sha256_file(csv_path)
                    and manifest.get("resolution") == resolution
                    and manifest.get("num_images") == len(rows)
                ):
                    manifest["reused_existing"] = True
                    return manifest
            raise FileExistsError(
                f"Le dossier {output_dir} existe déjà. Passez overwrite=True pour le reconstruire."
            )
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    labels_list: list[list[Any]] = []
    class_counts: Counter[str] = Counter()

    # Ordre déterministe : tri par (class_id, path) pour stabilité reproductible
    indexed_rows = []
    for row in rows:
        cls_name = row["class"].strip()
        if cls_name not in CLASS_TO_ID:
            raise ValueError(f"Classe inconnue dans {csv_path}: {cls_name!r}")
        indexed_rows.append((CLASS_TO_ID[cls_name], row["path"].strip(), cls_name, row))
    indexed_rows.sort(key=lambda item: (item[0], item[1]))

    for idx, (cls_id, rel_path, cls_name, row) in enumerate(indexed_rows):
        src_path = repo_root / rel_path
        if not src_path.is_file():
            raise FileNotFoundError(f"Image source introuvable : {src_path}")

        if verify_sha256 and row.get("sha256"):
            actual_sha = sha256_file(src_path)
            if actual_sha != row["sha256"].strip():
                raise ValueError(
                    f"Écart SHA-256 pour {rel_path} : attendu {row['sha256'][:12]}, "
                    f"obtenu {actual_sha[:12]}"
                )

        sub_dir_name = f"{cls_id:02d}_{cls_name}"
        sub_dir = output_dir / sub_dir_name
        sub_dir.mkdir(parents=True, exist_ok=True)

        fname = f"img_{idx:05d}.png"
        dst_path = sub_dir / fname
        rel_posix = f"{sub_dir_name}/{fname}"

        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (resolution, resolution):
                rgb = rgb.resize((resolution, resolution), Image.Resampling.LANCZOS)
            rgb.save(dst_path, format="PNG")

        labels_list.append([rel_posix, cls_id])
        class_counts[cls_name] += 1

    dataset_json_path = output_dir / "dataset.json"
    dataset_json_path.write_text(
        json.dumps({"labels": labels_list}, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "source_csv": str(csv_path.relative_to(repo_root).as_posix())
        if csv_path.resolve().is_relative_to(repo_root.resolve())
        else str(csv_path),
        "source_csv_sha256": sha256_file(csv_path),
        "output_dir": str(output_dir.relative_to(repo_root).as_posix())
        if output_dir.resolve().is_relative_to(repo_root.resolve())
        else str(output_dir),
        "resolution": resolution,
        "num_images": len(labels_list),
        "c_dim": len(CLASS_NAMES),
        "class_to_id": CLASS_TO_ID,
        "class_counts": {name: class_counts[name] for name in CLASS_NAMES},
        "reused_existing": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest
