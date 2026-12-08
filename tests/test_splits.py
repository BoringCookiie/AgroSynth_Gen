"""Contrôles automatiques de fuite et d'intégrité des partitions Phase 2 v2 (5 classes — D08, D09)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.dedup import find_cross_hamming_pairs, find_hamming_pairs, image_to_phash_u64

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_V2_DIR = REPO_ROOT / "data" / "splits" / "v2"
SPLITS_V1_DIR = REPO_ROOT / "data" / "splits" / "v1"
LEAF_MAP_PATH = REPO_ROOT / "data" / "raw" / "plantvillage" / "leaf_grouping" / "leaf-map.json"
V1_TAG = "phase2-v1-4classes"

CLASSES = ["healthy", "early_blight", "late_blight", "septoria_leaf_spot", "tylcv"]
FOLDER_OF_CLASS = {
    "healthy": "Tomato___healthy",
    "early_blight": "Tomato___Early_blight",
    "late_blight": "Tomato___Late_blight",
    "septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "tylcv": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}

SPLIT_FILES = [
    "train_pool",
    "train_reduced",
    "val",
    "test",
    "plantdoc_external",
    "plantvillage_excluded",
]

REQUIRED_PV_COLS = ["path", "class", "source", "group_id", "group_source", "sha256"]
REQUIRED_PD_COLS = ["path", "class", "source", "group_id", "group_source", "sha256", "pd_split", "n_boxes"]


@pytest.fixture(scope="module")
def splits() -> dict[str, pd.DataFrame]:
    data = {}
    for name in SPLIT_FILES:
        csv_path = SPLITS_V2_DIR / f"{name}.csv"
        assert csv_path.is_file(), f"Liste figée v2 manquante : {csv_path}"
        data[name] = pd.read_csv(csv_path)
    return data


def test_required_columns_and_allowed_values(splits: dict[str, pd.DataFrame]) -> None:
    """Vérifie la présence des colonnes obligatoires, l'unicité des chemins et les valeurs autorisées."""
    for name in ("train_pool", "train_reduced", "val", "test"):
        df = splits[name]
        assert list(df.columns) == REQUIRED_PV_COLS, f"Colonnes inattendues dans {name}.csv"
        assert df["path"].is_unique, f"Chemins dupliqués dans {name}.csv"
        assert set(df["class"]) == set(CLASSES), f"Classes manquantes ou inattendues dans {name}.csv"
        assert set(df["source"]) == {"plantvillage"}
        assert set(df["group_source"]).issubset({"officiel", "surcharge", "pHash"})
        assert df["sha256"].str.len().eq(64).all()

    pd_df = splits["plantdoc_external"]
    assert list(pd_df.columns) == REQUIRED_PD_COLS
    assert pd_df["path"].is_unique, "Chemins de recadrages dupliqués dans plantdoc_external.csv"
    assert set(pd_df["class"]) == set(CLASSES), "Toutes les 5 classes doivent être présentes dans plantdoc_external.csv"
    assert set(pd_df["source"]) == {"plantdoc"}
    assert set(pd_df["pd_split"]).issubset({"TRAIN", "TEST"})
    assert (pd_df["n_boxes"] >= 1).all()
    assert pd_df["sha256"].str.len().eq(64).all()


def test_tylcv_present_in_every_active_split(splits: dict[str, pd.DataFrame]) -> None:
    """La classe tylcv doit être présente dans tous les splits actifs v2 (et PlantDoc >= 20 groupes)."""
    for name in ("train_pool", "train_reduced", "val", "test", "plantdoc_external"):
        df = splits[name]
        assert (df["class"] == "tylcv").any(), f"Classe tylcv absente de {name}.csv"

    pd_tylcv = splits["plantdoc_external"][splits["plantdoc_external"]["class"] == "tylcv"]
    assert pd_tylcv["group_id"].nunique() >= 20, "PlantDoc TYLCV doit compter >= 20 groupes"


def test_no_path_or_sha256_intersection_between_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Aucune intersection de path ou de sha256 entre train_pool, val, test et plantdoc_external."""
    disjoint_names = ["train_pool", "val", "test", "plantdoc_external"]
    for i in range(len(disjoint_names)):
        for j in range(i + 1, len(disjoint_names)):
            na, nb = disjoint_names[i], disjoint_names[j]
            paths_a, paths_b = set(splits[na]["path"]), set(splits[nb]["path"])
            sha_a, sha_b = set(splits[na]["sha256"]), set(splits[nb]["sha256"])
            assert not (paths_a & paths_b), f"Intersection de path entre {na} et {nb}"
            assert not (sha_a & sha_b), f"Intersection de sha256 entre {na} et {nb}"

    excl_paths = set(splits["plantvillage_excluded"]["path"])
    for name in ("train_pool", "train_reduced", "val", "test"):
        assert not (excl_paths & set(splits[name]["path"])), f"Image exclue trouvée dans {name}"


def test_no_group_id_straddling_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Aucun group_id ne doit être réparti sur deux splits différents."""
    disjoint_names = ["train_pool", "val", "test", "plantdoc_external"]
    for i in range(len(disjoint_names)):
        for j in range(i + 1, len(disjoint_names)):
            na, nb = disjoint_names[i], disjoint_names[j]
            ga, gb = set(splits[na]["group_id"]), set(splits[nb]["group_id"])
            assert not (ga & gb), f"group_id à cheval entre {na} et {nb}: {ga & gb}"


def test_train_reduced_strictly_included_in_train_pool(splits: dict[str, pd.DataFrame]) -> None:
    """train_reduced (500 images) doit être un sous-ensemble strict de train_pool (paths et sha256)."""
    pool = splits["train_pool"]
    red = splits["train_reduced"]
    assert len(red) == 500, f"train_reduced doit compter 500 images (5x100), trouvé {len(red)}"
    assert set(red["path"]).issubset(set(pool["path"]))
    assert set(red["sha256"]).issubset(set(pool["sha256"]))
    assert len(red) < len(pool)


def test_no_plantdoc_in_any_training_or_internal_split(splits: dict[str, pd.DataFrame]) -> None:
    """Aucune image PlantDoc ne doit figurer dans train_pool, train_reduced, val ou test."""
    for name in ("train_pool", "train_reduced", "val", "test"):
        df = splits[name]
        assert not df["source"].str.contains("plantdoc", case=False).any()
        assert not df["path"].str.contains("plantdoc", case=False).any()


def test_class_counts_conform_to_tolerance(splits: dict[str, pd.DataFrame]) -> None:
    """Effectifs conformes (5 classes) : train_reduced = 100/classe (500), test ≈ 150 (+6 toléré, 38 gr), val = 48 (12 gr)."""
    assert len(splits["train_reduced"]) == 500
    for cls in CLASSES:
        n_red = int((splits["train_reduced"]["class"] == cls).sum())
        n_pool = int((splits["train_pool"]["class"] == cls).sum())
        n_val = int((splits["val"]["class"] == cls).sum())
        n_test = int((splits["test"]["class"] == cls).sum())
        g_val = splits["val"][splits["val"]["class"] == cls]["group_id"].nunique()
        g_test = splits["test"][splits["test"]["class"] == cls]["group_id"].nunique()

        assert n_red == 100, f"{cls}: train_reduced={n_red} != 100"
        assert n_pool >= 100, f"{cls}: train_pool={n_pool} < 100"
        assert 45 <= n_val <= 55 and g_val == 12, f"{cls}: val={n_val} ({g_val} gr)"
        assert 145 <= n_test <= 156 and g_test == 38, f"{cls}: test={n_test} ({g_test} gr)"


def test_v1_archive_identical_to_tagged_release() -> None:
    """Les 6 CSV de data/splits/v1/ doivent être identiques octet pour octet au tag phase2-v1-4classes."""
    for name in SPLIT_FILES:
        v1_path = SPLITS_V1_DIR / f"{name}.csv"
        assert v1_path.is_file(), f"Archive v1 manquante : {v1_path}"
        proc = subprocess.run(
            ["git", "show", f"{V1_TAG}:data/splits/{name}.csv"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=True,
        )
        tagged_bytes = proc.stdout
        disk_bytes = v1_path.read_bytes()
        # Normaliser uniquement CRLF/LF si git autocrlf diffère sous Windows, sinon comparer brut
        if disk_bytes != tagged_bytes:
            assert disk_bytes.replace(b"\r\n", b"\n") == tagged_bytes.replace(b"\r\n", b"\n"), (
                f"Archive v1 divergente du tag {V1_TAG} pour {name}.csv"
            )
        else:
            assert hashlib.sha256(disk_bytes).hexdigest() == hashlib.sha256(tagged_bytes).hexdigest()


def test_no_out_of_json_plantvillage_image_in_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Aucune image PlantVillage hors leaf-map.json dans train_pool, train_reduced, val ou test v2."""
    if not LEAF_MAP_PATH.is_file():
        pytest.skip("data/raw/plantvillage/leaf_grouping/leaf-map.json absent de cet environnement")
    with LEAF_MAP_PATH.open("r", encoding="utf-8") as f:
        lmap = json.load(f)

    for name in ("train_pool", "train_reduced", "val", "test"):
        df = splits[name]
        for _, row in df.iterrows():
            p = Path(row["path"])
            folder = FOLDER_OF_CLASS[row["class"]]
            key = p.stem.split("___", 1)[1].lower() if "___" in p.stem else p.stem.lower()
            vals = [v for v in (lmap.get(key) or []) if v.startswith(f"{folder}:::")]
            assert vals, f"Image hors leaf-map.json détectée dans {name}: {row['path']}"


def test_excluded_plantdoc_images_absent_from_all_v2_splits() -> None:
    """tylcv-seminar-1-638.jpg et glyphosate.jpg ne doivent apparaître dans aucun fichier de data/splits/v2/."""
    forbidden_tokens = [
        "tylcv-seminar-1-638",
        "glyphosate",
        "basil%2binfected",
    ]
    for csv_path in sorted(p for p in SPLITS_V2_DIR.glob("*.csv") if not p.name.startswith("._")):
        content_lower = csv_path.read_text(encoding="utf-8").lower()
        for token in forbidden_tokens:
            assert token not in content_lower, f"Image exclue ({token}) trouvée dans {csv_path.name}"


def test_override_pair_87_88_in_same_split_and_group(splits: dict[str, pd.DataFrame]) -> None:
    """La paire surchargée PV-SEPTORIA-87-88 (2619 et 2622) doit être dans le même split et le même group_id."""
    img_a = "17e3282e-f327-4245-95b1-a4fee7b33838___Matt.S_CG 2619.JPG"
    img_b = "a11dad0c-2ed0-4d57-bd0b-0b19a0d7f17c___Matt.S_CG 2622.JPG"

    found = {}
    for split_name in ("train_pool", "val", "test"):
        df = splits[split_name]
        for target in (img_a, img_b):
            matches = df[df["path"].str.endswith(target)]
            if len(matches) == 1:
                row = matches.iloc[0]
                found[target] = (split_name, row["group_id"], row["group_source"])

    assert img_a in found and img_b in found, f"Images de la surcharge introuvables : {found}"
    assert found[img_a][0] == found[img_b][0], f"Splits différents pour 87.0/88.0 : {found}"
    assert found[img_a][1] == found[img_b][1], f"group_id différents pour 87.0/88.0 : {found}"
    assert found[img_a][2] == "surcharge" and found[img_b][2] == "surcharge"


def test_blocking_post_partition_and_cross_dataset_phash(splits: dict[str, pd.DataFrame]) -> None:
    """Reproduit le contrôle bloquant (d<=6 intra-classe et groupes officiels) + PlantDoc vs PV d<=10 sur 5 classes."""
    pv_frames = []
    for split_name in ("train_pool", "val", "test"):
        df = splits[split_name].copy()
        df["split"] = split_name
        pv_frames.append(df)
    pv_all = pd.concat(pv_frames, ignore_index=True)

    sample_path = REPO_ROOT / pv_all.iloc[0]["path"]
    if not sample_path.is_file():
        pytest.skip("Images brutes PlantVillage non présentes sur ce poste")

    with LEAF_MAP_PATH.open("r", encoding="utf-8") as f:
        lmap = json.load(f)

    # 1. Aucun groupe officiel leaf-map.json à cheval
    off_splits: dict[str, set[str]] = defaultdict(set)
    pv_hashes = np.empty(len(pv_all), dtype=np.uint64)
    for idx, row in pv_all.iterrows():
        full_p = REPO_ROOT / row["path"]
        h_u64, _ = image_to_phash_u64(full_p)
        pv_hashes[idx] = h_u64
        folder = FOLDER_OF_CLASS[row["class"]]
        key = full_p.stem.split("___", 1)[1].lower()
        vals = [v for v in lmap[key] if v.startswith(f"{folder}:::")]
        off_splits[vals[0]].add(row["split"])

    straddling_official = {k: v for k, v in off_splits.items() if len(v) > 1}
    assert not straddling_official, f"Groupes officiels à cheval : {straddling_official}"

    # 2. Aucune paire intra-classe PlantVillage à pHash d <= 6 à cheval entre splits
    pv_pairs_le6 = find_hamming_pairs(pv_hashes, max_dist=6)
    straddling_le6 = [
        (pv_all.iloc[i]["path"], pv_all.iloc[j]["path"], d)
        for i, j, d in pv_pairs_le6
        if pv_all.iloc[i]["class"] == pv_all.iloc[j]["class"]
        and pv_all.iloc[i]["split"] != pv_all.iloc[j]["split"]
    ]
    assert not straddling_le6, f"Paires intra-classe d<=6 à cheval : {straddling_le6[:5]}"

    # 3. Aucune image PlantDoc (crop 64x64) à pHash d <= 10 d'une image PlantVillage (P1)
    pd_df = splits["plantdoc_external"]
    sample_pd = REPO_ROOT / pd_df.iloc[0]["path"]
    if not sample_pd.is_file():
        pytest.skip("Recadrages PlantDoc v2 non présents sur ce poste")

    pd_hashes = np.empty(len(pd_df), dtype=np.uint64)
    for idx, row in pd_df.iterrows():
        h_u64, _ = image_to_phash_u64(REPO_ROOT / row["path"])
        pd_hashes[idx] = h_u64

    cross_pv_pd = find_cross_hamming_pairs(pv_hashes, pd_hashes, max_dist=10)
    assert not cross_pv_pd, f"Fuite PlantVillage <-> PlantDoc à d<=10 : {len(cross_pv_pd)} paires"
