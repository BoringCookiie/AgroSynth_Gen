"""Chargement sécurisé et garde-fou pour les opérations CUDA natives de StyleGAN2-ADA.

Ce module implémente les décisions D06 et D07 :
- ajoute à ``sys.path`` les dossiers de cache des plugins précompilés
  (``upfirdn2d_plugin`` et ``bias_act_plugin``) sans modifier le sous-module amont
  ``src/models/stylegan2ada/`` ;
- normalise la casse des chemins sous Windows par rapport à ``build.ninja`` afin
  d'éviter toute recompilation silencieuse ;
- impose un garde-fou explicite via :func:`ensure_native_ops` afin d'interdire tout
  repli silencieux vers l'implémentation PyTorch de référence (``ref``) ;
- en cas de repli explicite (``--allow-reference-fallback``), applique une bascule
  homogène tout-en-``ref`` sur les deux ops tout en reportant séparément l'état
  réel détecté (``detected``) et l'état appliqué (``effective``).
"""

from __future__ import annotations

import argparse
import logging
import os
import re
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
_NINJA_DRIVE_RE = re.compile(r"([A-Za-z])\$:\\")


class NativeOpsError(RuntimeError):
    """Erreur levée lorsque les opérations CUDA natives ne peuvent pas être chargées."""

    def __init__(
        self,
        message: str,
        *,
        detected: dict[str, dict[str, Any]] | None = None,
        failed_ops: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.detected = detected or {}
        self.failed_ops = failed_ops or []


def _extract_ninja_drive_letter(build_ninja_path: Path | None) -> str | None:
    """Extrait la casse de la lettre de lecteur utilisée dans un fichier build.ninja."""
    if build_ninja_path is None or not build_ninja_path.is_file():
        return None
    try:
        content = build_ninja_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    match = _NINJA_DRIVE_RE.search(content)
    return match.group(1) if match else None


def normalize_path_case(
    path: Path | str,
    *,
    reference_build_ninja: Path | None = None,
) -> Path:
    """Normalise la casse d'un chemin sous Windows pour correspondre à build.ninja."""
    resolved = Path(path).resolve(strict=False)
    if os.name != "nt":
        return resolved

    path_str = str(resolved)
    if len(path_str) >= 2 and path_str[1] == ":":
        target_drive = _extract_ninja_drive_letter(reference_build_ninja)
        if target_drive and target_drive.lower() == path_str[0].lower():
            path_str = target_drive + path_str[1:]
        else:
            path_str = path_str[0].upper() + path_str[1:]
    return Path(path_str)


def _default_cache_root() -> Path:
    """Calcule la racine par défaut du cache torch_extensions depuis %LOCALAPPDATA%."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "torch_extensions" / "torch_extensions" / "Cache"
    return Path.home() / ".cache" / "torch_extensions"


def _plugin_binary_name(plugin_name: str) -> str:
    ext = ".pyd" if os.name == "nt" else ".so"
    return f"{plugin_name}{ext}"


def _extract_error_summary(warning_messages: list[str]) -> str | None:
    """Extrait une synthèse courte (ex. dernière ligne d'exception) des warnings de repli."""
    if not warning_messages:
        return None
    lines = [line.strip() for line in warning_messages[0].splitlines() if line.strip()]
    return lines[-1] if lines else warning_messages[0].strip()


def load_native_ops_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Charge ``configs/native_ops.yaml`` et normalise les chemins."""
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
        resolved_cache_root = normalize_path_case(expanded)
    else:
        resolved_cache_root = normalize_path_case(_default_cache_root())

    python_tag = str(raw.get("python_tag") or f"py{sys.version_info.major}{sys.version_info.minor}")
    cuda_tag = str(raw.get("cuda_tag") or "cu130")
    plugins = tuple(raw.get("plugins") or DEFAULT_PLUGINS)

    # Référence éventuelle de casse depuis build.ninja si déjà présent et lisible dans le cache
    ref_ninja: Path | None = None
    tag_dir = resolved_cache_root / f"{python_tag}_{cuda_tag}"
    for plugin in plugins:
        candidate = tag_dir / plugin / "build.ninja"
        try:
            if candidate.is_file():
                ref_ninja = candidate
                break
        except OSError:
            continue

    resolved_cache_root = normalize_path_case(resolved_cache_root, reference_build_ninja=ref_ninja)

    stylegan_rel = raw.get("stylegan2ada_dir") or "src/models/stylegan2ada"
    stylegan_dir = Path(stylegan_rel)
    if not stylegan_dir.is_absolute():
        stylegan_dir = REPO_ROOT / stylegan_dir
    stylegan_dir = normalize_path_case(stylegan_dir, reference_build_ninja=ref_ninja)

    return {
        "config_path": normalize_path_case(path),
        "cache_root": resolved_cache_root,
        "python_tag": python_tag,
        "cuda_tag": cuda_tag,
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
    root = normalize_path_case(cache_root) if cache_root is not None else Path(cfg["cache_root"])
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
            "Autorise explicitement le repli homogène tout-en-ref (implémentation PyTorch de "
            "référence) si au moins un plugin CUDA natif échoue. Désactivé par défaut."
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
    detected: dict[str, dict[str, Any]],
    failed_ops: list[str],
    allow_reference_fallback: bool,
    log: logging.Logger,
    stylegan2ada_dir: Path,
    plugin_dirs: dict[str, Path],
    pyd_status: dict[str, dict[str, Any]],
    reference_throughput_kimg_per_hour: float = 85.23,
    loaded_mods: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lève NativeOpsError par défaut, ou bascule les deux ops en ref (repli homogène).

    ``detected`` conserve intégralement l'état réel observé avant la bascule homogène.
    ``effective`` décrit l'état appliqué après la bascule (tout-ref).
    """
    if not allow_reference_fallback:
        raise NativeOpsError(
            f"{reason}\n"
            "Arrêt par garde-fou (aucun repli silencieux autorisé).\n"
            "Vérifiez que la session a chargé `vcvars64.bat -vcvars_ver=14.44` et que les .pyd "
            "peuvent être chargés (Smart App Control), ou passez explicitement "
            "`--allow-reference-fallback` pour activer le mode repli homogène documenté (D07).",
            detected=detected,
            failed_ops=failed_ops,
        )

    expected_str = f"{reference_throughput_kimg_per_hour:.2f}".replace(".", ",")
    log.warning(
        "MODE REPLI EXPLICITE (--allow-reference-fallback) : bascule homogène tout-en-ref "
        "(implémentation PyTorch de référence). Débit attendu : %s kimg/h "
        "(batch_size=32, 64x64 px, FP16). Cause du repli : %s",
        expected_str,
        reason,
    )

    # Bascule homogène en mémoire : les deux ops passent en ref (et on neutralise
    # les tentatives répétées de recompilation sur upfirdn2d._init()).
    mods = loaded_mods
    if mods is None:
        try:
            up_mod, ba_mod = _import_stylegan_ops(stylegan2ada_dir)
            mods = {"upfirdn2d": up_mod, "bias_act": ba_mod}
        except Exception:
            mods = {}

    effective: dict[str, dict[str, Any]] = {}
    for op_name in ("upfirdn2d", "bias_act"):
        mod = mods.get(op_name)
        if mod is not None:
            mod._inited = True
            mod._plugin = None

        det = detected.get(op_name, {})
        was_native = det.get("status") == "cuda"
        effective[op_name] = {
            "mode": "ref",
            "forced_ref": was_native,
            "reason": (
                "repli homogène (au moins une autre op en échec)"
                if was_native
                else (det.get("error_summary") or "échec du chargement natif")
            ),
            "init": False,
            "plugin": None,
            "pyd_path": None,
        }

    return {
        "mode": "ref",
        "fallback": True,
        "reason": reason,
        "failed_ops": list(failed_ops),
        "expected_throughput_kimg_per_hour": reference_throughput_kimg_per_hour,
        "plugin_dirs": plugin_dirs,
        "pyd_status": pyd_status,
        "detected": detected,
        "effective": effective,
    }


def ensure_native_ops(
    config_path: Path | str | None = None,
    *,
    cache_root: Path | str | None = None,
    allow_reference_fallback: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Charge et vérifie les opérations CUDA natives ``upfirdn2d`` et ``bias_act``.

    Évalue systématiquement les DEUX opérations et conserve leur état réel dans
    ``detected``. Si au moins une op échoue :
    - sans ``allow_reference_fallback``, lève :class:`NativeOpsError` en listant
      chaque op en échec ;
    - avec ``allow_reference_fallback=True``, bascule les deux ops en ``ref``
      (repli homogène, aucun mode hybride) et renvoie séparément ``detected`` et
      ``effective``.
    """
    log = logger if logger is not None else _LOGGER
    cfg = load_native_ops_config(config_path)
    plugin_dirs = resolve_plugin_dirs(cfg, cache_root=cache_root)
    pyd_status = check_pyd_presence(plugin_dirs)
    add_plugin_dirs_to_sys_path(plugin_dirs)

    op_to_plugin = {
        "upfirdn2d": "upfirdn2d_plugin",
        "bias_act": "bias_act_plugin",
    }

    # 1. Contrôle préalable de présence des binaires compilés dans les dossiers configurés
    missing_ops: list[str] = []
    for op_name, plugin_name in op_to_plugin.items():
        info = pyd_status.get(plugin_name)
        if info is None or not info["exists"]:
            missing_ops.append(op_name)

    if missing_ops:
        detected_missing: dict[str, dict[str, Any]] = {}
        missing_details: list[str] = []
        for op_name, plugin_name in op_to_plugin.items():
            info = pyd_status.get(plugin_name, {})
            exists = bool(info.get("exists", False))
            bin_path = info.get("binary_path")
            if exists:
                detected_missing[op_name] = {
                    "status": "present_not_loaded",
                    "init": False,
                    "plugin": None,
                    "pyd_path": str(bin_path),
                    "fallback_warnings": 0,
                    "warnings": [],
                    "error_summary": None,
                }
            else:
                detected_missing[op_name] = {
                    "status": "missing",
                    "init": False,
                    "plugin": None,
                    "pyd_path": None,
                    "fallback_warnings": 0,
                    "warnings": [],
                    "error_summary": f"absent du cache ({bin_path})",
                }
                missing_details.append(f"{op_name} / {plugin_name} ({bin_path})")

        reason = "Plugins CUDA natifs introuvables dans le cache configuré : " + " ; ".join(
            missing_details
        )
        return _handle_failure(
            reason,
            detected=detected_missing,
            failed_ops=missing_ops,
            allow_reference_fallback=allow_reference_fallback,
            log=log,
            stylegan2ada_dir=cfg["stylegan2ada_dir"],
            plugin_dirs=plugin_dirs,
            pyd_status=pyd_status,
            reference_throughput_kimg_per_hour=cfg["reference_throughput_kimg_per_hour"],
        )

    # 2. Import et évaluation systématique des DEUX ops via le sous-module officiel
    upfirdn2d, bias_act = _import_stylegan_ops(cfg["stylegan2ada_dir"])
    loaded_mods = {"upfirdn2d": upfirdn2d, "bias_act": bias_act}

    detected: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    failed_ops: list[str] = []

    for op_name, mod in (("upfirdn2d", upfirdn2d), ("bias_act", bias_act)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            init_ok = bool(mod._init())

        plugin_obj = getattr(mod, "_plugin", None)
        pyd_path = getattr(plugin_obj, "__file__", None) if plugin_obj is not None else None
        all_warnings = [str(w.message) for w in caught]
        fallback_warnings = [
            msg for msg in all_warnings if FALLBACK_WARNING_FRAGMENT in msg
        ]

        op_ok = init_ok and plugin_obj is not None and not fallback_warnings
        err_summary = None if op_ok else (
            _extract_error_summary(fallback_warnings)
            or f"_init()={init_ok}, _plugin={plugin_obj!r}"
        )

        detected[op_name] = {
            "status": "cuda" if op_ok else "failed",
            "init": init_ok,
            "plugin": plugin_obj,
            "pyd_path": str(pyd_path) if pyd_path else None,
            "fallback_warnings": len(fallback_warnings),
            "warnings": all_warnings,
            "error_summary": err_summary,
        }

        if not op_ok:
            failed_ops.append(op_name)
            errors.append(
                f"{op_name}: _init()={init_ok}, _plugin={plugin_obj!r}, "
                f"fallback_warnings={len(fallback_warnings)}"
                + (f" ({err_summary})" if err_summary else "")
            )

    if errors:
        reason = "Échec du chargement CUDA natif : " + " ; ".join(errors)
        return _handle_failure(
            reason,
            detected=detected,
            failed_ops=failed_ops,
            allow_reference_fallback=allow_reference_fallback,
            log=log,
            stylegan2ada_dir=cfg["stylegan2ada_dir"],
            plugin_dirs=plugin_dirs,
            pyd_status=pyd_status,
            reference_throughput_kimg_per_hour=cfg["reference_throughput_kimg_per_hour"],
            loaded_mods=loaded_mods,
        )

    effective = {
        op_name: {
            "mode": "cuda",
            "forced_ref": False,
            "reason": "natif chargé",
            "init": True,
            "plugin": detected[op_name]["plugin"],
            "pyd_path": detected[op_name]["pyd_path"],
        }
        for op_name in ("upfirdn2d", "bias_act")
    }

    log.info(
        "Ops CUDA natives actives : upfirdn2d=%s, bias_act=%s",
        effective["upfirdn2d"]["pyd_path"],
        effective["bias_act"]["pyd_path"],
    )
    return {
        "mode": "cuda",
        "fallback": False,
        "failed_ops": [],
        "plugin_dirs": plugin_dirs,
        "pyd_status": pyd_status,
        "detected": detected,
        "effective": effective,
    }
