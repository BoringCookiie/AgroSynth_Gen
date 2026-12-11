"""Construit les dossiers PNG 64x64 + dataset.json pour StyleGAN2-ADA (train_reduced & val).

Respecte strictement l'étanchéité Phase 2 v2 :
  - train : uniquement data/splits/v2/train_reduced.csv (500 images, 100/classe)
  - val   : uniquement data/splits/v2/val.csv (240 images, 48/classe, pour KID/FID & sélection)
  - test.csv et plantdoc_external.csv ne sont JAMAIS exportés ici.

Usage :
  python scripts/prepare_stylegan_dataset.py
  python scripts/prepare_stylegan_dataset.py --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.stylegan_dataset import DEFAULT_RESOLUTION, build_stylegan_dataset

DEFAULT_TRAIN_CSV = REPO_ROOT / "data" / "splits" / "v2" / "train_reduced.csv"
DEFAULT_VAL_CSV = REPO_ROOT / "data" / "splits" / "v2" / "val.csv"
DEFAULT_TRAIN_OUT = REPO_ROOT / "data" / "processed" / "stylegan2ada_train_reduced_64_v2"
DEFAULT_VAL_OUT = REPO_ROOT / "data" / "processed" / "stylegan2ada_val_64_v2"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prépare les dossiers 64x64 + dataset.json StyleGAN2-ADA depuis splits/v2."
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--val-out", type=Path, default=DEFAULT_VAL_OUT)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--skip-sha256", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print("=== Préparation des datasets StyleGAN2-ADA (64x64, c_dim=5) ===", flush=True)
    for split_name, csv_p, out_p in (
        ("train_reduced", args.train_csv, args.train_out),
        ("val", args.val_csv, args.val_out),
    ):
        manifest = build_stylegan_dataset(
            csv_path=csv_p,
            output_dir=out_p,
            repo_root=REPO_ROOT,
            resolution=args.resolution,
            verify_sha256=not args.skip_sha256,
            overwrite=args.overwrite,
        )
        status = "réutilisé (inchangé)" if manifest.get("reused_existing") else "généré"
        print(
            f"  [{split_name}] {status} -> {manifest['output_dir']} | "
            f"{manifest['num_images']} images | {manifest['resolution']}x{manifest['resolution']} | "
            f"c_dim={manifest['c_dim']} | counts={manifest['class_counts']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
