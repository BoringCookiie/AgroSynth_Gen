"""Point d'entrée CLI pour l'entraînement StyleGAN2-ADA conditionnel (Modèle A / Modèle B).

Usage (Modèle A — calibration 300 kimg ou run complet 1 000 kimg) :
  python scripts/train_stylegan2ada.py --run-name modelA_cal300 --total-kimg 300 --allow-reference-fallback
  python scripts/train_stylegan2ada.py --run-name modelA_cal300 --total-kimg 1000 \
      --resume-state experiments/modelA_cal300/checkpoints/latest-state.pt --allow-reference-fallback
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.stylegan_trainer import AUGPIPE_SPECS, StyleGANTrainConfig, run_stylegan2ada_training
from src.utils.native_ops import add_native_ops_cli_args

DEFAULT_SEEDS_YAML = REPO_ROOT / "configs" / "seeds.yaml"
DEFAULT_TRAIN_DIR = REPO_ROOT / "data" / "processed" / "stylegan2ada_train_reduced_64_v2"
DEFAULT_VAL_DIR = REPO_ROOT / "data" / "processed" / "stylegan2ada_val_64_v2"
DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "experiments"


def _load_default_seeds() -> tuple[int, int]:
    if DEFAULT_SEEDS_YAML.is_file():
        data = yaml.safe_load(DEFAULT_SEEDS_YAML.read_text(encoding="utf-8")) or {}
        gen = data.get("generator") or {}
        return int(gen.get("train_seed", 42)), int(gen.get("sample_seed", 42))
    return 42, 42


def build_parser() -> argparse.ArgumentParser:
    train_seed, sample_seed = _load_default_seeds()
    parser = argparse.ArgumentParser(
        description="Entraîne StyleGAN2-ADA conditionnel (c_dim=5, 64x64, from scratch)."
    )
    parser.add_argument("--run-name", type=str, required=True, help="Nom du dossier sous experiments/.")
    parser.add_argument("--experiments-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--train-data-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--val-data-dir", type=Path, default=DEFAULT_VAL_DIR)
    parser.add_argument("--total-kimg", type=int, default=1000, help="Budget cumulé cible en kimg (défaut: 1000).")
    parser.add_argument("--snapshot-kimg", type=int, default=40, help="Intervalle checkpoints/grilles/val en kimg (défaut: 40).")
    parser.add_argument("--kimg-per-tick", type=int, default=4, help="Intervalle de log en kimg (défaut: 4).")
    parser.add_argument("--batch-size", type=int, default=32, help="Taille de batch GPU (défaut: 32).")
    parser.add_argument("--seed", type=int, default=train_seed)
    parser.add_argument("--sample-seed", type=int, default=sample_seed)
    parser.add_argument("--no-mirror", action="store_true", default=False, help="Désactive x-flip sur le dataset.")
    parser.add_argument("--aug-mode", choices=("ada", "fixed", "noaug"), default="ada")
    parser.add_argument("--augpipe", choices=tuple(AUGPIPE_SPECS.keys()), default="bgc")
    parser.add_argument("--ada-target", type=float, default=0.6)
    parser.add_argument("--ada-kimg", type=int, default=100)
    parser.add_argument("--augment-p", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--r1-gamma", type=float, default=None)
    parser.add_argument("--fp32", action="store_true", default=False)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-val-metrics", action="store_true", default=False)
    parser.add_argument("--eval-gen-per-class", type=int, default=100)
    parser.add_argument("--auto-early-stop", action="store_true", default=False)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument(
        "--aux-classifier-ckpt",
        type=Path,
        default=None,
        help="(Modèle B) Chemin vers best_aux_classifier.pt (ResNet-18 gelé sur train_reduced).",
    )
    parser.add_argument(
        "--aux-cls-weight",
        type=float,
        default=0.0,
        help="(Modèle B) Poids lambda de la perte légère de cohérence de classe (défaut: 0.0 = Modèle A).",
    )
    parser.add_argument(
        "--aux-warmup-kimg",
        type=float,
        default=0.0,
        help="(Modèle B) Rampe linéaire en kimg avant plein poids auxiliaire (défaut: 0.0).",
    )
    parser.add_argument(
        "--resume-state",
        type=str,
        default=None,
        help="Chemin local vers un checkpoints/training-state-*.pt pour reprendre une session.",
    )
    add_native_ops_cli_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)

    run_dir = args.experiments_dir / args.run_name
    cfg = StyleGANTrainConfig(
        run_dir=str(run_dir),
        train_data_dir=str(args.train_data_dir),
        val_data_dir=None if args.no_val_metrics else str(args.val_data_dir),
        total_kimg=args.total_kimg,
        snapshot_kimg=args.snapshot_kimg,
        kimg_per_tick=args.kimg_per_tick,
        batch_size=args.batch_size,
        seed=args.seed,
        sample_seed=args.sample_seed,
        mirror=not args.no_mirror,
        aug_mode=args.aug_mode,
        augpipe=args.augpipe,
        ada_target=args.ada_target,
        ada_kimg=args.ada_kimg,
        augment_p=args.augment_p,
        lr=args.lr,
        r1_gamma=args.r1_gamma,
        fp32=args.fp32,
        num_workers=args.num_workers,
        eval_val_metrics=not args.no_val_metrics,
        eval_gen_per_class=args.eval_gen_per_class,
        auto_early_stop=args.auto_early_stop,
        early_stop_patience=args.early_stop_patience,
        aux_classifier_ckpt=str(args.aux_classifier_ckpt) if args.aux_classifier_ckpt else None,
        aux_cls_weight=args.aux_cls_weight,
        aux_warmup_kimg=args.aux_warmup_kimg,
        native_ops_config=str(args.native_ops_config) if args.native_ops_config else None,
        allow_reference_fallback=args.allow_reference_fallback,
        resume_state=args.resume_state,
    )

    aux_model = None
    aux_mean = (0.5, 0.5, 0.5)
    aux_std = (0.5, 0.5, 0.5)
    if args.aux_cls_weight > 0.0:
        if args.aux_classifier_ckpt is None or not args.aux_classifier_ckpt.is_file():
            raise FileNotFoundError(
                f"Modèle B demandé (--aux-cls-weight={args.aux_cls_weight}) mais checkpoint auxiliaire introuvable : "
                f"{args.aux_classifier_ckpt}"
            )
        import torch
        from src.models.classifiers import AuxResNet18

        ckpt = torch.load(args.aux_classifier_ckpt, map_location="cpu", weights_only=False)
        aux_model = AuxResNet18(
            num_classes=int(ckpt["num_classes"]),
            dropout=float(ckpt.get("dropout", 0.2)),
        )
        aux_model.load_state_dict(ckpt["state_dict"])
        aux_model.eval().requires_grad_(False)
        aux_mean = tuple(ckpt.get("norm_mean", (0.5, 0.5, 0.5)))
        aux_std = tuple(ckpt.get("norm_std", (0.5, 0.5, 0.5)))

    run_stylegan2ada_training(
        cfg,
        aux_classifier=aux_model,
        aux_norm_mean=aux_mean,
        aux_norm_std=aux_std,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
