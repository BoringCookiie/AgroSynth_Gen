"""Entraîne le Modèle A (StyleGAN2-ADA conditionnel from scratch) ou le reprend.

Usage :
    python scripts/train_model_a.py --allow-reference-fallback              # nouveau run ou reprise automatique
    python scripts/train_model_a.py --allow-reference-fallback --stop-kimg 8 --run-dir experiments/smoke

Codes de retour : 0 terminé, 3 divergence numérique, autre = erreur (relançable par supervise_model_a.py).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.gan_metrics import GanEvaluator
from src.data.gan_dataset import load_split_images
from src.training.stylegan2ada_trainer import EXIT_DIVERGED, Diverged, Trainer, load_config
from src.utils.native_ops import add_native_ops_cli_args


def main(default_config: Path = REPO_ROOT / "configs/model_a.yaml") -> int:
    description = __doc__ if default_config.name == "model_a.yaml" else "Entraîne le Modèle B avec une perte de cohérence auxiliaire."
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=default_config)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--stop-kimg", type=float, default=None, help="Arrêt avant le plafond (tests).")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="Refuse de reprendre : exige un dossier vide de checkpoints.")
    add_native_ops_cli_args(ap)
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_dir = args.run_dir or REPO_ROOT / "experiments" / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "train.log.txt", encoding="utf-8")])

    trainer = Trainer(cfg, run_dir, allow_reference_fallback=args.allow_reference_fallback, stop_kimg=args.stop_kimg,
                      enable_eval=not args.no_eval)
    ck = trainer.latest_checkpoint()
    if ck is not None:
        if args.fresh:
            raise SystemExit("Checkpoints présents : reprise refusée avec --fresh.")
        trainer.resume(ck)
    evaluator = None
    if not args.no_eval:
        val_imgs, val_labels, _ = load_split_images(REPO_ROOT / cfg["data"]["val_split"], cfg["data"]["resolution"])
        # L'évaluateur utilise ses propres graines : il ne touche pas aux RNG d'entraînement.
        evaluator = GanEvaluator(train_imgs=trainer.train_imgs_np, train_labels=trainer.train_labels_np, val_imgs=val_imgs,
                                 val_labels=val_labels, nets_dir=REPO_ROOT / "experiments/metric_nets",
                                 nets_sha256=cfg["metric_nets"], cfg=cfg["evaluation"], n_classes=len(cfg["data"]["classes"]),
                                 device=trainer.device)
    try:
        return trainer.run(evaluator)
    except Diverged as err:
        logging.error("%s", err)
        return EXIT_DIVERGED


if __name__ == "__main__":
    raise SystemExit(main())
