"""Vérification CLI de l'environnement GPU et des ops CUDA natives StyleGAN2-ADA.

Usage :
    python scripts/check_native_ops.py
    python scripts/check_native_ops.py --allow-reference-fallback

Code de retour :
    0 si Python/PyTorch/CUDA/GPU et ensure_native_ops() sont valides ;
    1 sinon.
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.native_ops import (
    NativeOpsError,
    add_native_ops_cli_args,
    check_pyd_presence,
    ensure_native_ops,
    load_native_ops_config,
    resolve_plugin_dirs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vérifie la disponibilité GPU et le chargement CUDA natif de StyleGAN2-ADA."
    )
    add_native_ops_cli_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    logger = logging.getLogger("agrosynth.check_native_ops")

    args = build_parser().parse_args(argv)

    print("=== AgroSynth Gen — Vérification des ops CUDA natives ===")
    print(f"Date        : {datetime.datetime.now().isoformat(timespec='seconds')}")
    print(f"Python      : {sys.version.splitlines()[0]}")
    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA (torch): {torch.version.cuda}")

    cuda_ok = torch.cuda.is_available()
    print(f"CUDA dispo  : {cuda_ok}")
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        print(
            f"GPU         : {torch.cuda.get_device_name(0)} "
            f"(sm_{props.major}{props.minor}, {props.total_memory / (1024**3):.2f} Go VRAM)"
        )
    else:
        print("GPU         : AUCUN GPU CUDA DETECTE")

    cfg = load_native_ops_config(args.native_ops_config)
    plugin_dirs = resolve_plugin_dirs(cfg)
    pyd_status = check_pyd_presence(plugin_dirs)

    print(f"\nConfiguration : {cfg['config_path']}")
    print(f"Cache root    : {cfg['cache_root']}")
    print(f"Tag env       : {cfg['python_tag']}_{cfg['cuda_tag']}")
    print(f"Repli autorisé: {args.allow_reference_fallback}")

    print("\n--- Présence des binaires compilés (.pyd) ---")
    for name, info in pyd_status.items():
        state = f"PRESENT ({info['size_bytes']} octets)" if info["exists"] else "ABSENT"
        print(f"  - {name}: {state} -> {info['binary_path']}")

    if not cuda_ok and not args.allow_reference_fallback:
        print("\nRESULTAT : ECHEC (CUDA indisponible sur PyTorch).")
        return 1

    print("\n--- Résultat de ensure_native_ops() ---")
    try:
        res = ensure_native_ops(
            config_path=args.native_ops_config,
            allow_reference_fallback=args.allow_reference_fallback,
            logger=logger,
        )
    except NativeOpsError as exc:
        print(f"ERREUR : {exc}")
        print("\nRESULTAT : ECHEC (code 1)")
        return 1

    print(f"Mode actif : {res['mode']} (fallback={res['fallback']})")
    for op_name, op_info in res["ops"].items():
        print(f"  - {op_name}: _init()={op_info['init']} | _plugin={op_info['plugin']!r}")

    if res["mode"] == "cuda" and cuda_ok:
        print("\nRESULTAT : OK (mode CUDA natif actif, code 0)")
        return 0
    if res["mode"] == "ref" and args.allow_reference_fallback:
        print("\nRESULTAT : OK avec repli explicite (--allow-reference-fallback, code 0)")
        return 0

    print("\nRESULTAT : ECHEC (code 1)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
