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
from typing import Any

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
    parser.add_argument(
        "--verbose-ops",
        action="store_true",
        default=False,
        help="Active custom_ops.verbosity='full' pour afficher la sortie ninja complète.",
    )
    return parser


def _print_detected_block(detected: dict[str, dict[str, Any]]) -> None:
    print("\n--- État détecté (avant bascule) ---")
    for op_name in ("upfirdn2d", "bias_act"):
        info = detected.get(op_name)
        if not info:
            print(f"  - {op_name}: non évalué")
            continue
        status = info.get("status")
        if status == "cuda":
            print(
                f"  - {op_name}: natif chargé ({info.get('pyd_path')}) | "
                f"_init()={info.get('init')} | warnings_repli={info.get('fallback_warnings', 0)}"
            )
        elif status == "missing":
            print(
                f"  - {op_name}: absent ({info.get('error_summary')}) | "
                f"_init()={info.get('init')} | warnings_repli={info.get('fallback_warnings', 0)}"
            )
        else:
            err = info.get("error_summary") or "échec du chargement natif"
            print(
                f"  - {op_name}: échec ({err}) | "
                f"_init()={info.get('init')} | warnings_repli={info.get('fallback_warnings', 0)}"
            )


def _print_effective_block(effective: dict[str, dict[str, Any]]) -> None:
    print("\n--- État effectif (après garde-fou) ---")
    for op_name in ("upfirdn2d", "bias_act"):
        info = effective.get(op_name, {})
        mode = info.get("mode", "inconnu")
        if mode == "cuda":
            print(f"  - {op_name}: cuda (natif : {info.get('pyd_path')})")
        elif info.get("forced_ref"):
            print(f"  - {op_name}: ref (forcé, cause : {info.get('reason')})")
        else:
            print(f"  - {op_name}: ref (cause : {info.get('reason')})")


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

    if args.verbose_ops:
        sg_str = str(cfg["stylegan2ada_dir"])
        if sg_str not in sys.path:
            sys.path.insert(0, sg_str)
        from torch_utils import custom_ops  # type: ignore[import-not-found]

        custom_ops.verbosity = "full"

    print(f"\nConfiguration : {cfg['config_path']}")
    print(f"Cache root    : {cfg['cache_root']}")
    print(f"StyleGAN2-ADA : {cfg['stylegan2ada_dir']}")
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
        if exc.detected:
            _print_detected_block(exc.detected)
        print("\n--- État effectif (après garde-fou) ---")
        print("  - Arrêt immédiat par garde-fou (aucun repli silencieux).")
        print(f"\nERREUR : {exc}")
        print("\nRESULTAT : ECHEC (code 1)")
        return 1

    _print_detected_block(res["detected"])
    _print_effective_block(res["effective"])

    print(f"\nMode actif : {res['mode']} (fallback={res['fallback']})")
    if res["mode"] == "cuda" and cuda_ok:
        print("RESULTAT : OK (mode CUDA natif actif, code 0)")
        return 0
    if res["mode"] == "ref" and args.allow_reference_fallback:
        print("RESULTAT : OK avec repli explicite homogène (--allow-reference-fallback, code 0)")
        return 0

    print("RESULTAT : ECHEC (code 1)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
