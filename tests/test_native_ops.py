"""Tests unitaires du lanceur sécurisé et du garde-fou CUDA natif (D07)."""

from __future__ import annotations

import argparse
import inspect
import logging
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.check_native_ops import build_parser
from src.utils.native_ops import (
    FALLBACK_WARNING_FRAGMENT,
    NativeOpsError,
    add_native_ops_cli_args,
    add_plugin_dirs_to_sys_path,
    ensure_native_ops,
    load_native_ops_config,
    normalize_path_case,
    resolve_plugin_dirs,
)


def _create_fake_pyd_cache(tmp_path: Path) -> Path:
    """Crée un faux cache contenant les fichiers binaires attendus pour les tests."""
    cfg = load_native_ops_config()
    tag_dir = tmp_path / f"{cfg['python_tag']}_{cfg['cuda_tag']}"
    ext = ".pyd" if os.name == "nt" else ".so"
    for plugin in ("upfirdn2d_plugin", "bias_act_plugin"):
        pdir = tag_dir / plugin
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{plugin}{ext}").write_bytes(b"fake-binary")
    return tmp_path


def _make_fake_op(name: str, *, succeed: bool, pyd_path: str | None = None, err: str = "Application Control"):
    """Fabrique un module op factice (upfirdn2d / bias_act) simulant succès ou échec."""
    plugin_obj = SimpleNamespace(__file__=pyd_path or f"C:\\fake\\{name}_plugin.pyd") if succeed else None

    class FakeOpModule:
        _inited = False
        _plugin = None

        @classmethod
        def _init(cls) -> bool:
            if succeed:
                cls._inited = True
                cls._plugin = plugin_obj
                return True
            cls._plugin = None
            warnings.warn(
                f"Failed to build CUDA kernels for {name}. {FALLBACK_WARNING_FRAGMENT}. Details:\n\n"
                f"ImportError: DLL load failed while importing {name}_plugin: {err}"
            )
            return False

    return FakeOpModule


def test_ensure_native_ops_fails_cleanly_when_pyd_missing(tmp_path: Path) -> None:
    """ensure_native_ops() doit lever NativeOpsError en citant les deux ops si absentes."""
    missing_cache = tmp_path / "cache_inexistant"
    with pytest.raises(NativeOpsError) as exc_info:
        ensure_native_ops(cache_root=missing_cache)

    msg = str(exc_info.value)
    assert "upfirdn2d" in msg
    assert "bias_act" in msg
    assert "repli silencieux" in msg
    assert exc_info.value.detected["upfirdn2d"]["status"] == "missing"
    assert exc_info.value.detected["bias_act"]["status"] == "missing"


def test_allow_reference_fallback_is_disabled_by_default() -> None:
    """--allow-reference-fallback doit être désactivé par défaut (config, API et CLI)."""
    cfg = load_native_ops_config()
    assert cfg["allow_reference_fallback"] is False

    sig = inspect.signature(ensure_native_ops)
    assert sig.parameters["allow_reference_fallback"].default is False

    generic_parser = add_native_ops_cli_args(argparse.ArgumentParser())
    assert generic_parser.parse_args([]).allow_reference_fallback is False

    assert build_parser().parse_args([]).allow_reference_fallback is False


def test_explicit_reference_fallback_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sans l'option le garde-fou échoue ; avec l'option il autorise le repli et journalise MODE REPLI EXPLICITE."""
    missing_cache = tmp_path / "cache_inexistant"
    monkeypatch.setattr(
        "src.utils.native_ops._import_stylegan_ops",
        lambda _dir: (type("FakeOp", (), {})(), type("FakeOp", (), {})()),
    )

    with pytest.raises(NativeOpsError):
        ensure_native_ops(cache_root=missing_cache, allow_reference_fallback=False)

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


def test_bias_act_fails_upfirdn2d_succeeds_homogeneous_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bias_act échoue, upfirdn2d réussit : échec sans option ; tout-ref + detected honnête avec option."""
    cache = _create_fake_pyd_cache(tmp_path)
    up_path = r"C:\fake\upfirdn2d_plugin.pyd"

    monkeypatch.setattr(
        "src.utils.native_ops._import_stylegan_ops",
        lambda _dir: (
            _make_fake_op("upfirdn2d", succeed=True, pyd_path=up_path),
            _make_fake_op("bias_act", succeed=False),
        ),
    )

    with pytest.raises(NativeOpsError) as exc_info:
        ensure_native_ops(cache_root=cache, allow_reference_fallback=False)
    assert "bias_act" in str(exc_info.value)
    assert exc_info.value.failed_ops == ["bias_act"]
    assert exc_info.value.detected["upfirdn2d"]["status"] == "cuda"
    assert exc_info.value.detected["upfirdn2d"]["pyd_path"] == up_path
    assert exc_info.value.detected["bias_act"]["status"] == "failed"

    up_mod = _make_fake_op("upfirdn2d", succeed=True, pyd_path=up_path)
    ba_mod = _make_fake_op("bias_act", succeed=False)
    monkeypatch.setattr("src.utils.native_ops._import_stylegan_ops", lambda _dir: (up_mod, ba_mod))

    res = ensure_native_ops(cache_root=cache, allow_reference_fallback=True)
    assert res["mode"] == "ref"
    assert res["fallback"] is True
    # detected conserve la réalité avant bascule
    assert res["detected"]["upfirdn2d"]["status"] == "cuda"
    assert res["detected"]["upfirdn2d"]["pyd_path"] == up_path
    assert res["detected"]["upfirdn2d"]["fallback_warnings"] == 0
    assert res["detected"]["bias_act"]["status"] == "failed"
    assert res["detected"]["bias_act"]["fallback_warnings"] == 1
    # effective impose tout-ref homogène (et écrase le plugin en mémoire)
    assert res["effective"]["upfirdn2d"]["mode"] == "ref"
    assert res["effective"]["upfirdn2d"]["forced_ref"] is True
    assert res["effective"]["bias_act"]["mode"] == "ref"
    assert res["effective"]["bias_act"]["forced_ref"] is False
    assert up_mod._plugin is None and up_mod._inited is True
    assert ba_mod._plugin is None and ba_mod._inited is True


def test_upfirdn2d_fails_bias_act_succeeds_homogeneous_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """upfirdn2d échoue, bias_act réussit (cas réel Smart App Control) : tout-ref + detected conserve bias_act=natif."""
    cache = _create_fake_pyd_cache(tmp_path)
    ba_path = r"C:\fake\bias_act_plugin.pyd"

    monkeypatch.setattr(
        "src.utils.native_ops._import_stylegan_ops",
        lambda _dir: (
            _make_fake_op("upfirdn2d", succeed=False),
            _make_fake_op("bias_act", succeed=True, pyd_path=ba_path),
        ),
    )

    with pytest.raises(NativeOpsError) as exc_info:
        ensure_native_ops(cache_root=cache, allow_reference_fallback=False)
    assert "upfirdn2d" in str(exc_info.value)
    assert exc_info.value.failed_ops == ["upfirdn2d"]
    assert exc_info.value.detected["bias_act"]["status"] == "cuda"
    assert exc_info.value.detected["bias_act"]["pyd_path"] == ba_path

    up_mod = _make_fake_op("upfirdn2d", succeed=False)
    ba_mod = _make_fake_op("bias_act", succeed=True, pyd_path=ba_path)
    monkeypatch.setattr("src.utils.native_ops._import_stylegan_ops", lambda _dir: (up_mod, ba_mod))

    res = ensure_native_ops(cache_root=cache, allow_reference_fallback=True)
    assert res["mode"] == "ref"
    assert res["detected"]["upfirdn2d"]["status"] == "failed"
    assert res["detected"]["upfirdn2d"]["fallback_warnings"] == 1
    assert res["detected"]["bias_act"]["status"] == "cuda"
    assert res["detected"]["bias_act"]["pyd_path"] == ba_path
    assert res["detected"]["bias_act"]["fallback_warnings"] == 0
    assert res["effective"]["upfirdn2d"]["mode"] == "ref"
    assert res["effective"]["upfirdn2d"]["forced_ref"] is False
    assert res["effective"]["bias_act"]["mode"] == "ref"
    assert res["effective"]["bias_act"]["forced_ref"] is True
    assert up_mod._plugin is None and ba_mod._plugin is None


def test_both_ops_succeed_no_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si les deux ops réussissent : aucun repli, effective = cuda pour les deux."""
    cache = _create_fake_pyd_cache(tmp_path)
    up_path = r"C:\fake\upfirdn2d_plugin.pyd"
    ba_path = r"C:\fake\bias_act_plugin.pyd"

    monkeypatch.setattr(
        "src.utils.native_ops._import_stylegan_ops",
        lambda _dir: (
            _make_fake_op("upfirdn2d", succeed=True, pyd_path=up_path),
            _make_fake_op("bias_act", succeed=True, pyd_path=ba_path),
        ),
    )

    res = ensure_native_ops(cache_root=cache, allow_reference_fallback=False)
    assert res["mode"] == "cuda"
    assert res["fallback"] is False
    assert res["failed_ops"] == []
    assert res["detected"]["upfirdn2d"]["status"] == "cuda"
    assert res["detected"]["bias_act"]["status"] == "cuda"
    assert res["effective"]["upfirdn2d"]["mode"] == "cuda"
    assert res["effective"]["upfirdn2d"]["forced_ref"] is False
    assert res["effective"]["bias_act"]["mode"] == "cuda"
    assert res["effective"]["bias_act"]["forced_ref"] is False


def test_both_ops_fail_error_lists_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si les deux ops échouent : le message d'erreur cite explicitement upfirdn2d ET bias_act."""
    cache = _create_fake_pyd_cache(tmp_path)
    monkeypatch.setattr(
        "src.utils.native_ops._import_stylegan_ops",
        lambda _dir: (
            _make_fake_op("upfirdn2d", succeed=False),
            _make_fake_op("bias_act", succeed=False),
        ),
    )

    with pytest.raises(NativeOpsError) as exc_info:
        ensure_native_ops(cache_root=cache, allow_reference_fallback=False)

    msg = str(exc_info.value)
    assert "upfirdn2d" in msg
    assert "bias_act" in msg
    assert exc_info.value.failed_ops == ["upfirdn2d", "bias_act"]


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
    expected_root = normalize_path_case(tmp_path)
    assert dirs["upfirdn2d_plugin"] == expected_root / expected_tag / "upfirdn2d_plugin"
    assert dirs["bias_act_plugin"] == expected_root / expected_tag / "bias_act_plugin"


def test_normalize_path_case_matches_build_ninja(tmp_path: Path) -> None:
    """La normalisation aligne la casse du lecteur sur celle présente dans build.ninja."""
    if os.name != "nt":
        pytest.skip("Test spécifique Windows")
    ninja_file = tmp_path / "build.ninja"
    drive_lower = str(tmp_path.resolve())[0].lower()
    ninja_file.write_text(f"build x.o: compile {drive_lower}$:\\some\\file.cpp\n", encoding="utf-8")
    norm_lower = normalize_path_case(tmp_path, reference_build_ninja=ninja_file)
    assert str(norm_lower)[0] == drive_lower

    drive_upper = drive_lower.upper()
    ninja_file.write_text(f"build x.o: compile {drive_upper}$:\\some\\file.cpp\n", encoding="utf-8")
    norm_upper = normalize_path_case(tmp_path, reference_build_ninja=ninja_file)
    assert str(norm_upper)[0] == drive_upper
