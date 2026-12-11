"""Génération conditionnelle d'images synthétiques depuis un checkpoint StyleGAN2-ADA (.pkl).

Usage :
  python scripts/generate_samples.py \
      --snapshot experiments/modelA_cal300/checkpoints/best-snapshot.pkl \
      --out-dir experiments/modelA_cal300/samples_100_per_class \
      --per-class 100 --seed 42 --allow-reference-fallback
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.stylegan_dataset import CLASS_NAMES
from src.training.stylegan_trainer import save_labeled_class_grid
from src.utils.native_ops import add_native_ops_cli_args, ensure_native_ops


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Génère des images synthétiques 64x64 équilibrées par classe depuis un snapshot .pkl."
    )
    parser.add_argument("--snapshot", type=Path, required=True, help="Chemin vers network-snapshot-*.pkl ou best-snapshot.pkl.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Dossier de sortie des PNG et du manifeste.")
    parser.add_argument("--per-class", type=int, default=100, help="Nombre d'images synthétiques par classe (défaut: 100).")
    parser.add_argument("--truncation-psi", type=float, default=1.0, help="Paramètre truncation_psi (défaut: 1.0).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-cols", type=int, default=8)
    add_native_ops_cli_args(parser)
    return parser


@torch.no_grad()
def generate_class_balanced_samples(
    snapshot_pkl: Path,
    out_dir: Path,
    *,
    per_class: int = 100,
    truncation_psi: float = 1.0,
    batch_size: int = 64,
    seed: int = 42,
    grid_cols: int = 8,
    native_ops_config: Path | None = None,
    allow_reference_fallback: bool = False,
) -> dict:
    logger = logging.getLogger("agrosynth.generate_samples")
    ops_report = ensure_native_ops(
        config_path=native_ops_config,
        allow_reference_fallback=allow_reference_fallback,
        logger=logger,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA requis pour la génération StyleGAN2-ADA.")

    device = torch.device("cuda", 0)
    with snapshot_pkl.open("rb") as f:
        data = pickle.load(f)
    G_ema = data["G_ema"].eval().requires_grad_(False).to(device)

    c_dim = int(G_ema.c_dim)
    z_dim = int(G_ema.z_dim)
    if c_dim != len(CLASS_NAMES):
        raise ValueError(f"c_dim inattendu : {c_dim} (attendu {len(CLASS_NAMES)})")

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    labels_entries: list[list] = []
    grid_images: list[np.ndarray] = []

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        cls_dir_name = f"{cls_id:02d}_{cls_name}"
        cls_dir = out_dir / cls_dir_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        z_all = rng.standard_normal((per_class, z_dim)).astype(np.float32)
        c_onehot = np.zeros((per_class, c_dim), dtype=np.float32)
        c_onehot[:, cls_id] = 1.0

        generated_cls: list[np.ndarray] = []
        for start in range(0, per_class, batch_size):
            z_b = torch.from_numpy(z_all[start : start + batch_size]).to(device)
            c_b = torch.from_numpy(c_onehot[start : start + batch_size]).to(device)
            imgs = G_ema(z=z_b, c=c_b, truncation_psi=truncation_psi, noise_mode="const")
            imgs_np = imgs.to(torch.float32).cpu().numpy()
            generated_cls.append(imgs_np)

        cls_imgs_nchw = np.concatenate(generated_cls, axis=0)
        for i in range(per_class):
            arr = np.rint((cls_imgs_nchw[i] + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            hwc = arr.transpose(1, 2, 0)
            fname = f"syn_{cls_name}_{i:05d}.png"
            Image.fromarray(hwc, mode="RGB").save(cls_dir / fname, format="PNG")
            labels_entries.append([f"{cls_dir_name}/{fname}", cls_id])

        if per_class >= grid_cols:
            grid_images.append(cls_imgs_nchw[:grid_cols])

    (out_dir / "dataset.json").write_text(
        json.dumps({"labels": labels_entries}, indent=2),
        encoding="utf-8",
    )

    if len(grid_images) == c_dim:
        save_labeled_class_grid(
            np.concatenate(grid_images, axis=0),
            out_dir / "sample_grid.png",
            num_classes=c_dim,
            cols=grid_cols,
            drange=(-1.0, 1.0),
            header_text=f"Generated samples | {snapshot_pkl.name} | psi={truncation_psi} | seed={seed}",
        )

    manifest = {
        "snapshot_pkl": str(snapshot_pkl),
        "out_dir": str(out_dir),
        "per_class": per_class,
        "total_images": len(labels_entries),
        "truncation_psi": truncation_psi,
        "seed": seed,
        "ops_mode": ops_report["mode"],
    }
    (out_dir / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Génération terminée : {len(labels_entries)} images ({per_class}/classe) -> {out_dir}",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    generate_class_balanced_samples(
        snapshot_pkl=args.snapshot,
        out_dir=args.out_dir,
        per_class=args.per_class,
        truncation_psi=args.truncation_psi,
        batch_size=args.batch_size,
        seed=args.seed,
        grid_cols=args.grid_cols,
        native_ops_config=args.native_ops_config,
        allow_reference_fallback=args.allow_reference_fallback,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
