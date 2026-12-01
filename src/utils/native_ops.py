"""Chargement sécurisé et garde-fou pour les opérations CUDA natives de StyleGAN2-ADA.

Ce module implémente les décisions D06 et D07 :
- ajoute à ``sys.path`` les dossiers de cache des plugins précompilés
  (``upfirdn2d_plugin`` et ``bias_act_plugin``) sans modifier le sous-module amont
  ``src/models/stylegan2ada/`` ;
- impose un garde-fou explicite via :func:`ensure_native_ops` afin d'interdire tout
  repli silencieux vers l'implémentation PyTorch de référence (``ref``) ;
- autorise un repli explicite uniquement si ``--allow-reference-fallback`` est passé,
  avec trace d'avertissement obligatoire dans le journal du run.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "native_ops.yaml"
DEFAULT_PLUGINS = ("upfirdn2d_plugin", "bias_act_plugin")
FALLBACK_WARNING_FRAGMENT = "Falling back to slow reference implementation"

_LOGGER = logging.getLogger("agrosynth.native_ops")


class NativeOpsError(RuntimeError):
    """Erreur levée lorsque les opérations CUDA natives ne peuvent pas être chargées."""


def _default_cache_root() -> Path:
    """Calcule la racine par défaut du cache torch_extensions depuis %LOCALAPPDATA%."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "torch_extensions" / "torch_extensions" / "Cache"
    return Path.home() / ".cache" / "torch_extensions"


def _plugin_binary_name(plugin_name: str) -> str:
    ext = ".pyd" if os.name == "nt" else ".so"
    return f"{plugin_name}{ext}"


def load_native_ops_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Charge ``configs/native_ops.yaml`` et normalise les valeurs par défaut."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = REPO_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    raw_cache_root = raw.get("cache_root")
    if raw_cache_root:
        expanded = os.path.expandvars(os.path.expanduser(str(raw_cache_root)))
        resolved_cache_root = Path(expanded)
    else:
        resolved_cache_root = _default_cache_root()

    python_tag = raw.get("python_tag") or f"py{sys.version_info.major}{sys.version_info.minor}"
    cuda_tag = raw.get("cuda_tag") or "cu130"
    plugins = tuple(raw.get("plugins") or DEFAULT_PLUGINS)
    stylegan_rel = raw.get("stylegan2ada_dir") or "src/models/stylegan2ada"
    stylegan_dir = Path(stylegan_rel)
    if not stylegan_dir.is_absolute():
        stylegan_dir = REPO_ROOT / stylegan_dir

    return {
        "config_path": path,
        "cache_root": resolved_cache_root,
        "python_tag": str(python_tag),
        "cuda_tag": str(cuda_tag),
        "plugins": plugins,
        "stylegan2ada_dir": stylegan_dir,
        "allow_reference_fallback": bool(raw.get("allow_reference_fallback", False)),
        "reference_throughput_kimg_per_hour": float(
            raw.get("reference_throughput_kimg_per_hour", 85.23)
        ),
        "msvc": raw.get("msvc") or {},
    }


def resolve_plugin_dirs(
    config: dict[str, Any] | None = None,
    *,
    cache_root: Path | str | None = None,
) -> dict[str, Path]:
    """Résout les dossiers de cache attendus pour chaque plugin CUDA."""
    cfg = config if config is not None else load_native_ops_config()
    root = Path(cache_root) if cache_root is not None else Path(cfg["cache_root"])
    tag_dir = root / f"{cfg['python_tag']}_{cfg['cuda_tag']}"
    return {plugin: tag_dir / plugin for plugin in cfg["plugins"]}


def check_pyd_presence(plugin_dirs: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Vérifie l'existence du binaire compilé (.pyd/.so) pour chaque plugin."""
    status: dict[str, dict[str, Any]] = {}
    for plugin_name, plugin_dir in plugin_dirs.items():
        binary_path = plugin_dir / _plugin_binary_name(plugin_name)
        exists = binary_path.is_file()
        status[plugin_name] = {
            "dir": plugin_dir,
            "dir_exists": plugin_dir.is_dir(),
            "binary_path": binary_path,
            "exists": exists,
            "size_bytes": binary_path.stat().st_size if exists else 0,
        }
    return status


def add_plugin_dirs_to_sys_path(plugin_dirs: dict[str, Path]) -> list[Path]:
    """Ajoute à ``sys.path`` les dossiers de cache des plugins uniquement s'ils existent."""
    added: list[Path] = []
    for plugin_dir in plugin_dirs.values():
        if plugin_dir.is_dir():
            dir_str = str(plugin_dir)
            if dir_str not in sys.path:
                sys.path.insert(0, dir_str)
            added.append(plugin_dir)
    return added


def add_native_ops_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Ajoute les options CLI standardisées pour le garde-fou des ops CUDA natives."""
    group = parser.add_argument_group("CUDA native ops (StyleGAN2-ADA)")
    group.add_argument(
        "--native-ops-config",
        type=Path,
        default=None,
        help="Chemin vers configs/native_ops.yaml (par défaut : configs/native_ops.yaml).",
    )
    group.add_argument(
        "--allow-reference-fallback",
        action="store_true",
        default=False,
        help=(
            "Autorise explicitement le repli sur l'implémentation PyTorch de référence (ref) "
            "si les plugins CUDA natifs sont indisponibles. Désactivé par défaut."
        ),
    )
    return parser


def _import_stylegan_ops(stylegan2ada_dir: Path) -> tuple[Any, Any]:
    """Importe ``upfirdn2d`` et ``bias_act`` depuis le sous-module sans le modifier."""
    if not stylegan2ada_dir.is_dir():
        raise NativeOpsError(f"Sous-module StyleGAN2-ADA introuvable : {stylegan2ada_dir}")
    sg_str = str(stylegan2ada_dir)
    if sg_str not in sys.path:
        sys.path.insert(0, sg_str)

    from torch_utils.ops import bias_act, upfirdn2d  # type: ignore[import-not-found]

    return upfirdn2d, bias_act


def _handle_failure(
    reason: str,
    *,
    allow_reference_fallback: bool,
    log: logging.Logger,
    stylegan2ada_dir: Path,
    plugin_dirs: dict[str, Path],
    pyd_status: dict[str, dict[str, Any]],
    reference_throughput_kimg_per_hour: float = 85.23,
) -> dict[str, Any]:
    """Lève NativeOpsError par défaut, ou bascule explicitement sur ref avec avertissement."""
    if not allow_reference_fallback:
        raise NativeOpsError(
            f"{reason}\n"
            "Arrêt par garde-fou (aucun repli silencieux autorisé).\n"
            "Vérifiez que la session a chargé `vcvars64.bat -vcvars_ver=14.44` et que les .pyd "
            "peuvent être chargés (Smart App Control), ou passez explicitement "
            "`--allow-reference-fallback` pour activer le mode repli documenté (D07)."
        )

    expected_str = f"{reference_throughput_kimg_per_hour:.2f}".replace(".", ",")
    log.warning(
        "MODE REPLI EXPLICITE (--allow-reference-fallback) : utilisation de l'implémentation "
        "PyTorch de référence (ref). Débit attendu : %s kimg/h (batch_size=32, 64x64 px, FP16). "
        "Cause du repli : %s",
        expected_str,
        reason,
    )
    # Empêche upfirdn2d._init() de retenter une compilation à chaque appel (note D05/D06)
    try:
        upfirdn2d, bias_act = _import_stylegan_ops(stylegan2ada_dir)
        upfirdn2d._inited = True
        upfirdn2d._plugin = None
        bias_act._inited = True
        bias_act._plugin = None
    except Exception:
        pass

    return {
        "mode": "ref",
        "fallback": True,
        "reason": reason,
        "expected_throughput_kimg_per_hour": reference_throughput_kimg_per_hour,
        "plugin_dirs": plugin_dirs,
        "pyd_status": pyd_status,
        "ops": {
            "upfirdn2d": {"init": False, "plugin": None},
            "bias_act": {"init": False, "plugin": None},
        },
    }


def ensure_native_ops(
    config_path: Path | str | None = None,
    *,
    cache_root: Path | str | None = None,
    allow_reference_fallback: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Charge et vérifie les opérations CUDA natives ``upfirdn2d`` et ``bias_act``.

    Lève :class:`NativeOpsError` si un binaire ``.pyd`` est absent, si ``_init()``
    renvoie ``False``, si ``_plugin`` vaut ``None`` ou si un avertissement de repli
    est émis, sauf si ``allow_reference_fallback=True`` est explicitement fourni.
    """
    log = logger if logger is not None else _LOGGER
    cfg = load_native_ops_config(config_path)
    plugin_dirs = resolve_plugin_dirs(cfg, cache_root=cache_root)
    pyd_status = check_pyd_presence(plugin_dirs)
    add_plugin_dirs_to_sys_path(plugin_dirs)

    # 1. Contrôle préalable de présence des binaires compilés dans les dossiers configurés
    missing = [
        f"{name} ({info['binary_path']})"
        for name, info in pyd_status.items()
        if not info["exists"]
    ]
    if missing:
        reason = "Plugins CUDA natifs introuvables dans le cache configuré : " + ", ".join(missing)
        return _handle_failure(
            reason,
            allow_reference_fallback=allow_reference_fallback,
            log=log,
            stylegan2ada_dir=cfg["stylegan2ada_dir"],
            plugin_dirs=plugin_dirs,
            pyd_status=pyd_status,
            reference_throughput_kimg_per_hour=cfg["reference_throughput_kimg_per_hour"],
        )

    # 2. Import et initialisation via le sous-module officiel (sans le modifier)
    upfirdn2d, bias_act = _import_stylegan_ops(cfg["stylegan2ada_dir"])

    ops_results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for op_name, mod in (("upfirdn2d", upfirdn2d), ("bias_act", bias_act)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            init_ok = bool(mod._init())

        plugin_obj = getattr(mod, "_plugin", None)
        fallback_warnings = [
            str(w.message)
            for w in caught
            if FALLBACK_WARNING_FRAGMENT in str(w.message)
        ]

        ops_results[op_name] = {
            "init": init_ok,
            "plugin": plugin_obj,
            "warnings": [str(w.message) for w in caught],
        }

        if not init_ok or plugin_obj is None or fallback_warnings:
            detail = (
                f"{op_name}: _init()={init_ok}, _plugin={plugin_obj!r}, "
                f"fallback_warnings={len(fallback_warnings)}"
            )
            errors.append(detail)

    if errors:
        reason = "Échec du chargement CUDA natif : " + " ; ".join(errors)
        return _handle_failure(
            reason,
            allow_reference_fallback=allow_reference_fallback,
            log=log,
            stylegan2ada_dir=cfg["stylegan2ada_dir"],
            plugin_dirs=plugin_dirs,
            pyd_status=pyd_status,
            reference_throughput_kimg_per_hour=cfg["reference_throughput_kimg_per_hour"],
        )

    log.info(
        "Ops CUDA natives actives : upfirdn2d=%s, bias_act=%s",
        ops_results["upfirdn2d"]["plugin"],
        ops_results["bias_act"]["plugin"],
    )
    return {
        "mode": "cuda",
        "fallback": False,
        "plugin_dirs": plugin_dirs,
        "pyd_status": pyd_status,
        "ops": ops_results,
    }
