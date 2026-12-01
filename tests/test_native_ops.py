"""Tests unitaires du lanceur sécurisé et du garde-fou CUDA natif (D07)."""

from __future__ import annotations

import argparse
import inspect
import logging
import sys
from pathlib import Path

import pytest

from scripts.check_native_ops import build_parser
from src.utils.native_ops import (
    NativeOpsError,
    add_native_ops_cli_args,
    add_plugin_dirs_to_sys_path,
    ensure_native_ops,
    load_native_ops_config,
    resolve_plugin_dirs,
)


def test_ensure_native_ops_fails_cleanly_when_pyd_missing(tmp_path: Path) -> None:
    """ensure_native_ops() doit lever NativeOpsError si les .pyd sont absents."""
    missing_cache = tmp_path / "cache_inexistant"
    with pytest.raises(NativeOpsError) as exc_info:
        ensure_native_ops(cache_root=missing_cache)

    msg = str(exc_info.value)
    assert "upfirdn2d_plugin" in msg
    assert "bias_act_plugin" in msg
    assert "repli silencieux" in msg


def test_allow_reference_fallback_is_disabled_by_default() -> None:
    """--allow-reference-fallback doit être désactivé par défaut (config, API et CLI)."""
    # 1. Configuration YAML
    cfg = load_native_ops_config()
    assert cfg["allow_reference_fallback"] is False

    # 2. Signature de ensure_native_ops()
    sig = inspect.signature(ensure_native_ops)
    assert sig.parameters["allow_reference_fallback"].default is False

    # 3. Helper CLI générique
    generic_parser = add_native_ops_cli_args(argparse.ArgumentParser())
    generic_args = generic_parser.parse_args([])
    assert generic_args.allow_reference_fallback is False

    # 4. Parser du script scripts/check_native_ops.py
    check_args = build_parser().parse_args([])
    assert check_args.allow_reference_fallback is False


def test_explicit_reference_fallback_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sans l'option le garde-fou échoue ; avec l'option il autorise le repli et journalise MODE REPLI EXPLICITE."""
    missing_cache = tmp_path / "cache_inexistant"
    # Évite d'altérer l'état global du sous-module pendant les tests unitaires
    monkeypatch.setattr(
        "src.utils.native_ops._import_stylegan_ops",
        lambda _dir: (type("FakeOp", (), {})(), type("FakeOp", (), {})()),
    )

    # 1. Sans option : refus explicite (aucun repli silencieux)
    with pytest.raises(NativeOpsError):
        ensure_native_ops(cache_root=missing_cache, allow_reference_fallback=False)

    # 2. Avec option explicite : repli autorisé + avertissement journalisé avec débit attendu
    test_logger = logging.getLogger("agrosynth.test_fallback")
    with caplog.at_level(logging.WARNING, logger="agrosynth.test_fallback"):
        res = ensure_native_ops(
            cache_root=missing_cache,
            allow_reference_fallback=True,
            logger=test_logger,
        )

    assert res["mode"] == "ref"
    assert res["fallback"] is True
    assert res["expected_throughput_kimg_per_hour"] == pytest.approx(85.23)
    assert any(
        "MODE REPLI EXPLICITE" in rec.message and "85,23 kimg/h" in rec.message
        for rec in caplog.records
    )


def test_add_plugin_dirs_only_adds_existing_directories(tmp_path: Path) -> None:
    """Seuls les dossiers existants doivent être ajoutés à sys.path."""
    existing_dir = tmp_path / "upfirdn2d_plugin"
    missing_dir = tmp_path / "bias_act_plugin"
    existing_dir.mkdir()

    plugin_dirs = {
        "upfirdn2d_plugin": existing_dir,
        "bias_act_plugin": missing_dir,
    }
    try:
        added = add_plugin_dirs_to_sys_path(plugin_dirs)
        assert added == [existing_dir]
        assert str(existing_dir) in sys.path
        assert str(missing_dir) not in sys.path
    finally:
        if str(existing_dir) in sys.path:
            sys.path.remove(str(existing_dir))


def test_resolve_plugin_dirs_uses_config_tags(tmp_path: Path) -> None:
    """Les chemins de plugins suivent <cache_root>/<python_tag>_<cuda_tag>/<plugin>."""
    cfg = load_native_ops_config()
    dirs = resolve_plugin_dirs(cfg, cache_root=tmp_path)
    expected_tag = f"{cfg['python_tag']}_{cfg['cuda_tag']}"
    assert dirs["upfirdn2d_plugin"] == tmp_path / expected_tag / "upfirdn2d_plugin"
    assert dirs["bias_act_plugin"] == tmp_path / expected_tag / "bias_act_plugin"
