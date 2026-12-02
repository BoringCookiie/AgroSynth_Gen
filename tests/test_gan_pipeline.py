"""Tests de la phase 3 (Modèle A) : données du générateur, échantillonneur, métriques, arrêt anticipé, configuration."""

from __future__ import annotations

import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.gan_dataset import CLASSES, build_train_zip, load_resized, load_split_images
from src.evaluation.gan_metrics import fid, kid, mmd2_unbiased
from src.training.early_stop import check_early_stop
from src.training.stylegan2ada_trainer import CyclicSampler, load_config

CFG = REPO_ROOT / "configs/model_a.yaml"
TRAIN_CSV = REPO_ROOT / "data/splits/v2/train_reduced.csv"
DATA_READY = (REPO_ROOT / "data/raw/plantvillage/raw/color").is_dir()
needs_data = pytest.mark.skipif(not DATA_READY, reason="données brutes absentes")


def test_config_matches_frozen_rules():
    cfg = load_config(CFG)
    seeds = yaml.safe_load((REPO_ROOT / "configs/seeds.yaml").read_text(encoding="utf-8"))
    t = cfg["training"]
    assert t["seed"] == seeds["generator"]["train_seed"] and cfg["sampling"]["seed"] == seeds["generator"]["sample_seed"]
    assert len(CLASSES) == 5 and cfg["data"]["resolution"] == 64 and t["batch_size"] == 32
    assert 1500 <= t["total_kimg"] <= 2000 and 40 <= t["checkpoint_kimg"] <= 50 and t["checkpoint_minutes"] <= 60
    assert t["r1_gamma"] == pytest.approx(0.0002 * 64**2 / 32)


def test_config_rejects_forbidden_splits(tmp_path):
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    cfg["data"]["train_split"] = "data/splits/v2/train_pool.csv"
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_train_source_is_disjoint_from_val_and_test():
    tr = pd.read_csv(TRAIN_CSV)
    for other in ("val", "test"):
        df = pd.read_csv(REPO_ROOT / f"data/splits/v2/{other}.csv")
        assert not set(tr["sha256"]) & set(df["sha256"])
        assert not set(tr["group_id"]) & set(df["group_id"])


def test_zip_refuses_other_splits(tmp_path):
    with pytest.raises(ValueError):
        build_train_zip(REPO_ROOT / "data/splits/v2/val.csv", tmp_path / "x.zip")


@needs_data
def test_zip_content_and_determinism(tmp_path):
    a = build_train_zip(TRAIN_CSV, tmp_path / "a.zip")
    b = build_train_zip(TRAIN_CSV, tmp_path / "b.zip")
    assert a["zip_sha256"] == b["zip_sha256"] and a["images"] == 500 and set(a["counts"].values()) == {100}
    with zipfile.ZipFile(tmp_path / "a.zip") as zf:
        labels = json.loads(zf.read("dataset.json"))["labels"]
        assert len(zf.namelist()) == 501
    assert [l for _, l in labels].count(4) == 100
    assert all(name.split("/")[0] == CLASSES[l] for name, l in labels)


@needs_data
def test_load_resized_rejects_bad_hash():
    row = pd.read_csv(TRAIN_CSV).iloc[0]
    img = load_resized(REPO_ROOT / row["path"], row["sha256"])
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    with pytest.raises(ValueError):
        load_resized(REPO_ROOT / row["path"], "0" * 64)


def test_sampler_equals_upstream_and_resumes():
    sys.path.insert(0, str(REPO_ROOT / "src/models/stylegan2ada"))
    from torch_utils import misc

    up = object.__new__(misc.InfiniteSampler)
    up.dataset, up.rank, up.num_replicas, up.shuffle, up.seed, up.window_size = range(500), 0, 1, True, 42, 0.5
    ref = [int(x) for x in itertools.islice(iter(up), 3200)]
    ours = CyclicSampler(500, 42)
    assert ours.next_batch(3200) == ref
    assert CyclicSampler(500, 42, skip=1600).next_batch(1600) == ref[1600:]


def test_kid_fid_behaviour():
    rng = np.random.RandomState(0)
    x, y, z = rng.randn(300, 16), rng.randn(300, 16), rng.randn(300, 16) + 2.0
    assert abs(mmd2_unbiased(x, y)) < 0.1 < mmd2_unbiased(x, z)
    assert fid(x, x) == pytest.approx(0, abs=1e-3) and fid(x, z) > 20
    assert kid(x, z, 5, 100)["kid"] > 0.1


def _h(kimg, kid_v, fid_v, p=0.3, div=0.9, nn=1.0):
    return dict(kimg=kimg, kid=kid_v, fid=fid_v, ada_p=p, diversity_ratio_vs_train=div, nn_ratio_vs_val=nn)


ES = load_config(CFG)["evaluation"]["early_stop"]


def test_early_stop_requires_both_kid_and_fid_stalled_three_times():
    hist = [_h(100 * i, 1.0 - 0.1 * i, 100 - 10 * i) for i in range(1, 6)]
    assert check_early_stop(hist, ES, 400) is None
    stalled = [_h(k, 0.5, 50) for k in (400, 500, 600, 700)]
    assert "sans nouveau minimum" in check_early_stop(stalled, ES, 400)
    stalled[-1]["fid"] = 40.0
    assert check_early_stop(stalled, ES, 400) is None
    assert check_early_stop([_h(k, 0.5, 50) for k in (100, 150, 200, 250)], ES, 400) is None


def test_early_stop_other_criteria():
    assert "proche voisin" in check_early_stop([_h(500, 1, 1, nn=0.2)], ES, 400)
    assert "non fini" in check_early_stop([_h(100, float("nan"), 1)], ES, 400)
    hist = [_h(400, 0.9, 90, 0.9, 1.0), _h(500, 0.8, 80, 0.9, 0.9), _h(600, 0.7, 70, 0.9, 0.8), _h(700, 0.6, 60, 0.9, 0.7)]
    assert "saturation ADA" in check_early_stop(hist, ES, 400)
