"""Préparation complète et reproductible des données Phase 2 v2 (5 classes : PlantVillage P1 + PlantDoc C1).

Respecte strictement D08 et D09 :
- 5 classes tomate : healthy, early_blight, late_blight, septoria_leaf_spot, tylcv.
- Périmètre PlantVillage P1 : uniquement les images couvertes par leaf-map.json (6 656 images sur 5 classes).
- Déduplication pHash d <= 4 intra-classe (un représentant déterministe par groupe).
- Groupes de partition : leaf-map.json + configs/groupings_overrides.yaml + pHash d <= 6 intra-classe.
- Aucune fusion inter-classes ; aucune fusion ni exclusion nominative codée en dur.
- Partition par groupes entiers (cible test = 38 groupes, val = 12 groupes, train_pool = reste).
- Régime réduit : 100 images/classe tirées dans train_pool avec configs/seeds.yaml (500 images au total).
- PlantDoc : exclusions déclaratives de configs/plantdoc_exclusions.yaml, règle H1 (images pures pour
  Tomato leaf), exclusion des doublons d=0 à labels contradictoires (toutes copies), exclusion à d <= 10
  de PlantVillage, group_id par image / quasi-doublon intra-PlantDoc, recadrage C1 (clamping, min(w,h)>=32,
  max/min<=3.0, carré centré/réflexion, Lanczos 64x64).
- Listes figées écrites dans data/splits/v2/ (v1 archivée intacte dans data/splits/v1/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dedup import (
    UnionFind,
    find_cross_hamming_pairs,
    find_hamming_pairs,
    image_to_phash_u64,
)

PV_ROOT = REPO_ROOT / "data" / "raw" / "plantvillage"
PV_COLOR = PV_ROOT / "raw" / "color"
LEAF_MAP_PATH = PV_ROOT / "leaf_grouping" / "leaf-map.json"
PD_ROOT = REPO_ROOT / "data" / "raw" / "plantdoc"
PD_CROP_OUT = REPO_ROOT / "data" / "processed" / "plantdoc_c1_64_v2"
SPLITS_DIR = REPO_ROOT / "data" / "splits" / "v2"
SEEDS_CONFIG = REPO_ROOT / "configs" / "seeds.yaml"
OVERRIDES_CONFIG = REPO_ROOT / "configs" / "groupings_overrides.yaml"
PD_EXCLUSIONS_CONFIG = REPO_ROOT / "configs" / "plantdoc_exclusions.yaml"
AUDIT_GRID_DIR = REPO_ROOT / "reports" / "phash_threshold"

PV_CLASSES = [
    ("Tomato___healthy", "healthy"),
    ("Tomato___Early_blight", "early_blight"),
    ("Tomato___Late_blight", "late_blight"),
    ("Tomato___Septoria_leaf_spot", "septoria_leaf_spot"),
    ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "tylcv"),
]

PD_CLASS_MAP = {
    "Tomato leaf": "healthy",
    "Tomato Early blight leaf": "early_blight",
    "Tomato leaf late blight": "late_blight",
    "Tomato Septoria leaf spot": "septoria_leaf_spot",
    "Tomato leaf yellow virus": "tylcv",
}

TARGET_TEST_GROUPS = 38
TARGET_VAL_GROUPS = 12
REDUCED_TRAIN_PER_CLASS = 100
DEDUP_MAX_DIST = 4
PARTITION_PHASH_DIST = 6
CROSS_DATASET_MAX_DIST = 10
PD_MIN_SIDE = 32
PD_MAX_ASPECT = 3.0
PD_MIN_GROUPS_TYLCV = 20
TARGET_SIZE = 64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def crop_c1_square(img: Image.Image, xmin: float, ymin: float, xmax: float, ymax: float) -> Image.Image:
    """Recadrage C1 : clamping, carré centré étendu dans l'image si possible sinon réflexion, Lanczos 64x64."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    x1 = max(0.0, min(float(w), float(xmin)))
    y1 = max(0.0, min(float(h), float(ymin)))
    x2 = max(0.0, min(float(w), float(xmax)))
    y2 = max(0.0, min(float(h), float(ymax)))

    bw = x2 - x1
    bh = y2 - y1
    side = int(round(max(bw, bh)))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    sx0 = int(round(cx - side / 2.0))
    sy0 = int(round(cy - side / 2.0))
    sx1 = sx0 + side
    sy1 = sy0 + side

    # Extension dans l'image si le côté tient dans la dimension correspondante
    if side <= w:
        if sx0 < 0:
            sx1 -= sx0
            sx0 = 0
        if sx1 > w:
            sx0 -= (sx1 - w)
            sx1 = w
    if side <= h:
        if sy0 < 0:
            sy1 -= sy0
            sy0 = 0
        if sy1 > h:
            sy0 -= (sy1 - h)
            sy1 = h

    pad_left = max(0, -sx0)
    pad_top = max(0, -sy0)
    pad_right = max(0, sx1 - w)
    pad_bottom = max(0, sy1 - h)

    if pad_left == 0 and pad_top == 0 and pad_right == 0 and pad_bottom == 0:
        square = rgb.crop((sx0, sy0, sx1, sy1))
    else:
        arr = np.asarray(rgb)
        # Mode reflect (avec repli edge si l'image est plus petite que le padding)
        if pad_left < w and pad_right < w and pad_top < h and pad_bottom < h:
            padded = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="reflect")
        else:
            padded = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="edge")
        px0 = sx0 + pad_left
        py0 = sy0 + pad_top
        square = Image.fromarray(padded[py0 : py0 + side, px0 : px0 + side])

    return square.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)


def render_cross_split_grids(records: list[dict], pairs: list[tuple[int, int, int, str, str]], prefix: str) -> list[Path]:
    out_paths: list[Path] = []
    if not pairs:
        return out_paths
    per_page = 12
    n_pages = math.ceil(len(pairs) / per_page)
    AUDIT_GRID_DIR.mkdir(parents=True, exist_ok=True)
    for page in range(n_pages):
        chunk = pairs[page * per_page : (page + 1) * per_page]
        pair_cols = 2
        pair_rows = math.ceil(len(chunk) / pair_cols)
        fig, axes = plt.subplots(pair_rows, pair_cols * 2, figsize=(12.8, pair_rows * 3.1 + 0.8), dpi=130)
        if pair_rows == 1:
            axes = np.array([axes])
        for ax in axes.ravel():
            ax.axis("off")

        for idx, (i, j, dist, sp_a, sp_b) in enumerate(chunk):
            r = idx // pair_cols
            c = (idx % pair_cols) * 2
            ra, rb = records[i], records[j]
            global_num = page * per_page + idx + 1
            with Image.open(ra["path"]) as ima:
                img_a = ima.convert("RGB").resize((192, 192), Image.Resampling.LANCZOS)
            with Image.open(rb["path"]) as imb:
                img_b = imb.convert("RGB").resize((192, 192), Image.Resampling.LANCZOS)
            axes[r, c].imshow(img_a)
            axes[r, c + 1].imshow(img_b)
            axes[r, c].set_title(
                f"#{global_num} | d={dist} | {ra['class']} [{sp_a}]\n{ra['official_id'].split(':::')[-1]} | {ra['name'][:22]}",
                fontsize=8,
                pad=3,
            )
            axes[r, c + 1].set_title(
                f"#{global_num} (B) | [{sp_b}]\n{rb['official_id'].split(':::')[-1]} | {rb['name'][:22]}",
                fontsize=8,
                pad=3,
            )

        fig.suptitle(
            f"Partition FINALE P1 v2 (5 classes) — Paires intra-classe d=7..10 à cheval (page {page+1}/{n_pages}, total={len(pairs)})",
            fontsize=11,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        out_png = AUDIT_GRID_DIR / f"{prefix}_page{page+1}.png"
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_png)
    return out_paths


def build_plantvillage_p1(seeds_cfg: dict[str, Any], overrides_cfg: dict[str, Any]) -> dict[str, Any]:
    with LEAF_MAP_PATH.open("r", encoding="utf-8") as f:
        lmap = json.load(f)

    p1_raw: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    all_pv_hashes_u64: list[int] = []

    for folder, cls in PV_CLASSES:
        for p in sorted((PV_COLOR / folder).iterdir()):
            if not p.is_file():
                continue
            h_u64, h_hex = image_to_phash_u64(p)
            all_pv_hashes_u64.append(h_u64)
            key = p.stem.split("___", 1)[1].lower() if "___" in p.stem else p.stem.lower()
            vals = [v for v in (lmap.get(key) or []) if v.startswith(f"{folder}:::")]
            if not vals:
                excluded_rows.append({
                    "path": rel_posix(p),
                    "class": cls,
                    "source": "plantvillage",
                    "reason": "hors_leaf_map_json",
                    "sha256": sha256_file(p),
                })
                continue
            p1_raw.append({
                "path": p,
                "rel_path": rel_posix(p),
                "name": p.name,
                "class": cls,
                "folder": folder,
                "source": "plantvillage",
                "official_id": vals[0],
                "phash_u64": h_u64,
                "phash_hex": h_hex,
                "sha256": sha256_file(p),
            })

    # 1. Déduplication pHash d <= 4 intra-classe (un représentant déterministe par groupe)
    hashes_raw = np.array([r["phash_u64"] for r in p1_raw], dtype=np.uint64)
    pairs_le4 = [
        p for p in find_hamming_pairs(hashes_raw, max_dist=DEDUP_MAX_DIST)
        if p1_raw[p[0]]["class"] == p1_raw[p[1]]["class"]
    ]
    uf_dedup = UnionFind(len(p1_raw))
    for i, j, _ in pairs_le4:
        uf_dedup.union(i, j)
    by_dedup = defaultdict(list)
    for idx, cid in enumerate(uf_dedup.component_ids()):
        by_dedup[cid].append(idx)

    kept_idx: list[int] = []
    for _, idxs in sorted(by_dedup.items()):
        idxs_sorted = sorted(idxs, key=lambda i: (p1_raw[i]["class"], p1_raw[i]["name"]))
        kept_idx.append(idxs_sorted[0])
        for drop_i in idxs_sorted[1:]:
            r = p1_raw[drop_i]
            excluded_rows.append({
                "path": r["rel_path"],
                "class": r["class"],
                "source": "plantvillage",
                "reason": f"dedup_phash_le_{DEDUP_MAX_DIST}",
                "sha256": r["sha256"],
            })

    kept_idx.sort()
    records = [p1_raw[i] for i in kept_idx]

    # 2. Union-Find des groupes de partition : leaf-map.json + surcharges YAML + pHash d <= 6 intra-classe
    uf = UnionFind(len(records))
    by_off: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_off[r["official_id"]].append(idx)

    # 2a. Groupes officiels
    for idxs in by_off.values():
        for other in idxs[1:]:
            uf.union(idxs[0], other)

    # 2b. Surcharges déclarées dans configs/groupings_overrides.yaml
    override_merged_official_ids: set[str] = set()
    applied_overrides: list[dict[str, Any]] = []
    for entry in overrides_cfg.get("merges", []):
        off_ids = list(entry.get("official_group_ids", []))
        target_cls = entry.get("class")
        present_idxs = [i for oid in off_ids for i in by_off.get(oid, [])]
        if not present_idxs:
            raise RuntimeError(f"Surcharge {entry.get('id')} introuvable dans P1 : {off_ids}")
        found_classes = {records[i]["class"] for i in present_idxs}
        if found_classes != {target_cls}:
            raise RuntimeError(f"Surcharge {entry.get('id')} viole l'intra-classe : {found_classes} != {target_cls}")
        for other in present_idxs[1:]:
            uf.union(present_idxs[0], other)
        override_merged_official_ids.update(off_ids)
        applied_overrides.append({
            "id": entry.get("id"),
            "class": target_cls,
            "official_group_ids": off_ids,
            "n_images": len(present_idxs),
        })

    # 2c. Paires intra-classe à pHash d <= 6
    hashes = np.array([r["phash_u64"] for r in records], dtype=np.uint64)
    pairs_le10 = find_hamming_pairs(hashes, max_dist=10)
    intra_le6 = [p for p in pairs_le10 if p[2] <= PARTITION_PHASH_DIST and records[p[0]]["class"] == records[p[1]]["class"]]
    intra_7_10 = [p for p in pairs_le10 if PARTITION_PHASH_DIST < p[2] <= 10 and records[p[0]]["class"] == records[p[1]]["class"]]

    phash_merged_roots_before: set[int] = set()
    phash_merges_count = 0
    for i, j, _ in intra_le6:
        if uf.find(i) != uf.find(j):
            phash_merges_count += 1
            uf.union(i, j)
            phash_merged_roots_before.add(uf.find(i))

    # Assigner group_id stable et group_source (officiel / surcharge / pHash)
    comp_ids = uf.component_ids()
    groups_by_cid: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(comp_ids):
        groups_by_cid[cid].append(idx)

    groups_per_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cid, idxs in sorted(groups_by_cid.items()):
        clss = {records[i]["class"] for i in idxs}
        assert len(clss) == 1, f"Fusion inter-classes interdite : {clss}"
        cls = next(iter(clss))
        off_ids = sorted({records[i]["official_id"] for i in idxs})
        has_override = any(oid in override_merged_official_ids for oid in off_ids)
        if has_override:
            g_source = "surcharge"
        elif len(off_ids) > 1:
            g_source = "pHash"
        else:
            g_source = "officiel"
        # Identifiant déterministe et lisible
        short_ids = "+".join(oid.split(":::")[-1].replace(".0", "") for oid in off_ids)
        group_id = f"pv_{cls}_g{short_ids}"
        for i in idxs:
            records[i]["group_id"] = group_id
            records[i]["group_source"] = g_source
        groups_per_class[cls].append({
            "group_id": group_id,
            "group_source": g_source,
            "indices": idxs,
            "official_ids": off_ids,
        })

    # 3. Partition stratifiée par groupes entiers (seed indépendant par classe pour stabilité)
    split_seed = int(seeds_cfg["data"]["split_seed"])
    subsample_seed = int(seeds_cfg["data"]["subsample_seed"])

    split_of_idx: dict[int, str] = {}
    split_summary: dict[str, dict[str, Any]] = {}

    for cls_idx, (_, cls) in enumerate(PV_CLASSES):
        gs = sorted(groups_per_class[cls], key=lambda g: g["group_id"])
        rng_cls = random.Random(split_seed + cls_idx * 1009)
        rng_cls.shuffle(gs)

        test_gs = gs[:TARGET_TEST_GROUPS]
        val_gs = gs[TARGET_TEST_GROUPS : TARGET_TEST_GROUPS + TARGET_VAL_GROUPS]
        train_gs = gs[TARGET_TEST_GROUPS + TARGET_VAL_GROUPS :]

        for g in test_gs:
            for i in g["indices"]:
                split_of_idx[i] = "test"
        for g in val_gs:
            for i in g["indices"]:
                split_of_idx[i] = "val"
        for g in train_gs:
            for i in g["indices"]:
                split_of_idx[i] = "train_pool"

        n_te = sum(len(g["indices"]) for g in test_gs)
        n_va = sum(len(g["indices"]) for g in val_gs)
        n_tr = sum(len(g["indices"]) for g in train_gs)
        if n_tr < REDUCED_TRAIN_PER_CLASS:
            raise RuntimeError(f"STOP : train_pool insuffisant pour {cls} ({n_tr} < {REDUCED_TRAIN_PER_CLASS})")

        split_summary[cls] = {
            "total_groups": len(gs),
            "group_sizes": dict(sorted(Counter(len(g["indices"]) for g in gs).items())),
            "group_sources": dict(Counter(g["group_source"] for g in gs)),
            "test_images": n_te,
            "test_groups": len(test_gs),
            "val_images": n_va,
            "val_groups": len(val_gs),
            "train_pool_images": n_tr,
            "train_pool_groups": len(train_gs),
        }

    # 4. Contrôles post-partition sur la partition FINALE
    cross_le6 = [(i, j, d) for i, j, d in intra_le6 if split_of_idx[i] != split_of_idx[j]]
    cross_off = [oid for oid, idxs in by_off.items() if len({split_of_idx[i] for i in idxs}) > 1]
    cross_override = []
    for ov in applied_overrides:
        ov_idxs = [i for oid in ov["official_group_ids"] for i in by_off[oid]]
        if len({split_of_idx[i] for i in ov_idxs}) > 1:
            cross_override.append(ov["id"])

    if cross_le6 or cross_off or cross_override:
        raise RuntimeError(
            f"STOP BLOQUANT : cross_le6={len(cross_le6)}, cross_off={len(cross_off)}, cross_override={cross_override}"
        )

    cross_7_10 = [
        (i, j, d, split_of_idx[i], split_of_idx[j])
        for i, j, d in intra_7_10
        if split_of_idx[i] != split_of_idx[j]
    ]
    cross_7_10.sort(key=lambda x: (x[2], records[x[0]]["class"], x[0], x[1]))

    # 5. Régime réduit : 100 images par classe dans train_pool uniquement
    train_reduced_indices: set[int] = set()
    for cls_idx, (_, cls) in enumerate(PV_CLASSES):
        pool_idxs = sorted(
            [i for i, r in enumerate(records) if r["class"] == cls and split_of_idx[i] == "train_pool"],
            key=lambda i: records[i]["rel_path"],
        )
        rng_sub = random.Random(subsample_seed + cls_idx * 1009)
        chosen = rng_sub.sample(pool_idxs, REDUCED_TRAIN_PER_CLASS)
        train_reduced_indices.update(chosen)

    return {
        "records": records,
        "excluded_rows": excluded_rows,
        "split_of_idx": split_of_idx,
        "train_reduced_indices": train_reduced_indices,
        "split_summary": split_summary,
        "applied_overrides": applied_overrides,
        "phash_merges_count": phash_merges_count,
        "cross_le6": cross_le6,
        "cross_off": cross_off,
        "cross_override": cross_override,
        "cross_7_10": cross_7_10,
        "all_pv_hashes_u64": np.array(all_pv_hashes_u64, dtype=np.uint64),
        "p1_hashes_u64": hashes,
    }


def build_plantdoc_external(
    pv_all_hashes_u64: np.ndarray,
    pv_p1_hashes_u64: np.ndarray,
    pd_exclusions_cfg: dict[str, Any],
    *,
    write_crops: bool = True,
) -> dict[str, Any]:
    tr = pd.read_csv(PD_ROOT / "train_labels.csv")
    te = pd.read_csv(PD_ROOT / "test_labels.csv")
    tr["pd_split"] = "TRAIN"
    te["pd_split"] = "TEST"
    df = pd.concat([tr, te], ignore_index=True)

    all_img_classes = df.groupby(["pd_split", "filename"])["class"].apply(set).to_dict()
    fmap = pd.read_csv(PD_ROOT / "tomato_filename_map.csv")
    fmap_idx = {(r["pd_split"], r["original_filename"]): r["extracted_filename"] for _, r in fmap.iterrows()}

    sub = df[df["class"].isin(PD_CLASS_MAP.keys())].copy()
    exclusions_log: list[dict[str, Any]] = []

    # 1. Exclusions déclaratives lues depuis configs/plantdoc_exclusions.yaml (aucune codée en dur)
    for entry in pd_exclusions_cfg.get("exclusions", []):
        fn = entry["filename"]
        splits_target = set(entry.get("splits", ["TRAIN", "TEST"]))
        motif = entry.get("motif", "exclusion_declarative")
        m = (sub["filename"] == fn) & (sub["pd_split"].isin(splits_target))
        if m.any():
            exclusions_log.append({
                "filename": f"{fn} ({'+'.join(sorted(splits_target))})",
                "n_boxes_raw": int(m.sum()),
                "motif": f"exclusion_declarative_yaml: {motif}",
            })
            sub = sub[~m].copy()

    # 2. Règle H1 : Tomato leaf uniquement sur images pures (aucune autre classe sur l'image)
    h1_excluded_imgs = set()

    def keep_h1(row) -> bool:
        if row["class"] == "Tomato leaf":
            is_pure = all_img_classes[(row["pd_split"], row["filename"])] == {"Tomato leaf"}
            if not is_pure:
                h1_excluded_imgs.add((row["pd_split"], row["filename"]))
            return is_pure
        return True

    h1_mask = sub.apply(keep_h1, axis=1)
    h1_dropped_boxes = int((~h1_mask).sum())
    sub = sub[h1_mask].copy()
    exclusions_log.append({
        "filename": f"{len(h1_excluded_imgs)} images mixtes (H1)",
        "n_boxes_raw": h1_dropped_boxes,
        "motif": "H1_tomato_leaf_sur_image_mixte_malade",
    })

    # 3. Déduplication du nom de fichier partagé entre PlantDoc TRAIN et TEST (priorité TEST)
    shared_fns = set(sub[sub["pd_split"] == "TRAIN"]["filename"]) & set(sub[sub["pd_split"] == "TEST"]["filename"])
    if shared_fns:
        drop_shared = (sub["pd_split"] == "TRAIN") & (sub["filename"].isin(shared_fns))
        exclusions_log.append({
            "filename": ", ".join(sorted(shared_fns)),
            "n_boxes_raw": int(drop_shared.sum()),
            "motif": "doublon_train_test_plantdoc_conserve_test",
        })
        sub = sub[~drop_shared].copy()

    # 4. Calcul des pHash sur les images entières PlantDoc retenues
    img_table = (
        sub.groupby(["pd_split", "filename"], as_index=False)
        .agg(
            classes=("class", lambda s: sorted({PD_CLASS_MAP[c] for c in s})),
            n_raw_boxes=("class", "size"),
        )
        .sort_values(["pd_split", "filename"])
        .reset_index(drop=True)
    )

    pd_img_records = []
    for _, r in img_table.iterrows():
        key = (r["pd_split"], r["filename"])
        efn = fmap_idx[key]
        img_path = PD_ROOT / "tomato_images" / r["pd_split"] / efn
        h_u64, h_hex = image_to_phash_u64(img_path)
        pd_img_records.append({
            "pd_split": r["pd_split"],
            "filename": r["filename"],
            "extracted_filename": efn,
            "img_path": img_path,
            "classes": r["classes"],
            "n_raw_boxes": int(r["n_raw_boxes"]),
            "phash_u64": h_u64,
            "phash_hex": h_hex,
        })

    pd_hashes = np.array([r["phash_u64"] for r in pd_img_records], dtype=np.uint64)

    # 4a. Identifier et exclure les doublons exacts (d = 0) à labels contradictoires (TOUTES copies incluses)
    pd_pairs_d0 = find_hamming_pairs(pd_hashes, max_dist=0)
    uf_d0 = UnionFind(len(pd_img_records))
    for i, j, _ in pd_pairs_d0:
        uf_d0.union(i, j)
    comp_d0 = defaultdict(list)
    for idx, cid in enumerate(uf_d0.component_ids()):
        comp_d0[cid].append(idx)

    contradictory_keys: set[tuple[str, str]] = set()
    contradictory_details: list[dict[str, Any]] = []
    for _, idxs in comp_d0.items():
        if len(idxs) > 1:
            union_clss = sorted({c for i in idxs for c in pd_img_records[i]["classes"]})
            if len(union_clss) > 1:
                files_in_grp = []
                for i in idxs:
                    rec = pd_img_records[i]
                    contradictory_keys.add((rec["pd_split"], rec["filename"]))
                    files_in_grp.append(f"{rec['pd_split']}/{rec['filename']} ({rec['classes']})")
                contradictory_details.append({
                    "classes": union_clss,
                    "files": files_in_grp,
                })
                exclusions_log.append({
                    "filename": " | ".join(files_in_grp),
                    "n_boxes_raw": sum(pd_img_records[i]["n_raw_boxes"] for i in idxs),
                    "motif": "doublon_exact_d0_labels_contradictoires_toutes_copies",
                })

    # 4b. Exclure toute image PlantDoc à d <= 10 d'une image PlantVillage (vérifié sur TOUT PV raw et P1)
    cross_pv_pd = find_cross_hamming_pairs(pv_all_hashes_u64, pd_hashes, max_dist=CROSS_DATASET_MAX_DIST)
    pv_leak_min_dist: dict[int, int] = {}
    for _, j_pd, d in cross_pv_pd:
        if j_pd not in pv_leak_min_dist or d < pv_leak_min_dist[j_pd]:
            pv_leak_min_dist[j_pd] = d

    pv_leak_keys: set[tuple[str, str]] = set()
    pv_leak_details: list[dict[str, Any]] = []
    for j_pd, min_d in sorted(pv_leak_min_dist.items()):
        rec = pd_img_records[j_pd]
        key = (rec["pd_split"], rec["filename"])
        if key not in contradictory_keys:
            pv_leak_keys.add(key)
            pv_leak_details.append({
                "pd_split": rec["pd_split"],
                "filename": rec["filename"],
                "classes": rec["classes"],
                "min_d_pv": min_d,
            })
            exclusions_log.append({
                "filename": f"{rec['pd_split']}/{rec['filename']}",
                "n_boxes_raw": rec["n_raw_boxes"],
                "motif": f"proximite_plantvillage_phash_d{min_d}_le_10",
            })

    excluded_img_keys = contradictory_keys | pv_leak_keys
    retained_pd_imgs = [r for r in pd_img_records if (r["pd_split"], r["filename"]) not in excluded_img_keys]

    # 4c. Regroupement intra-PlantDoc (d <= 4, même label) -> group_id commun pour le bootstrap
    ret_hashes = np.array([r["phash_u64"] for r in retained_pd_imgs], dtype=np.uint64)
    pd_pairs_le4 = find_hamming_pairs(ret_hashes, max_dist=DEDUP_MAX_DIST)
    uf_pd = UnionFind(len(retained_pd_imgs))
    for i, j, _ in pd_pairs_le4:
        if retained_pd_imgs[i]["classes"] == retained_pd_imgs[j]["classes"]:
            uf_pd.union(i, j)

    pd_cids = uf_pd.component_ids()
    pd_comp_members = defaultdict(list)
    for idx, cid in enumerate(pd_cids):
        pd_comp_members[cid].append(idx)

    key_to_group: dict[tuple[str, str], tuple[str, str]] = {}
    for cid, idxs in sorted(pd_comp_members.items()):
        g_id = f"pd_g{cid:04d}"
        g_src = "pHash" if len(idxs) > 1 else "officiel"
        for i in idxs:
            rec = retained_pd_imgs[i]
            key_to_group[(rec["pd_split"], rec["filename"])] = (g_id, g_src)

    # 5. Filtrage géométrique + recadrage C1 + contrôle pHash des crops contre PlantVillage
    retained_sub = sub[
        sub.apply(lambda r: (r["pd_split"], r["filename"]) not in excluded_img_keys, axis=1)
    ].copy()

    if write_crops:
        for _, cls in PV_CLASSES:
            (PD_CROP_OUT / cls).mkdir(parents=True, exist_ok=True)

    geom_excluded = Counter()
    crop_rows: list[dict[str, Any]] = []
    crop_hashes_u64: list[int] = []

    # Premier passage : valider les boîtes après clamping pour compter n_boxes retenues par image
    valid_boxes_by_img: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for box_idx, (_, r) in enumerate(retained_sub.iterrows()):
        key = (r["pd_split"], r["filename"])
        efn = fmap_idx[key]
        img_path = PD_ROOT / "tomato_images" / r["pd_split"] / efn
        with Image.open(img_path) as im:
            iw, ih = im.size
        x1 = max(0.0, min(float(iw), float(r["xmin"])))
        y1 = max(0.0, min(float(ih), float(r["ymin"])))
        x2 = max(0.0, min(float(iw), float(r["xmax"])))
        y2 = max(0.0, min(float(ih), float(r["ymax"])))
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            geom_excluded["boite_invalide"] += 1
            continue
        if min(bw, bh) < PD_MIN_SIDE:
            geom_excluded[f"min_side_lt_{PD_MIN_SIDE}"] += 1
            continue
        if max(bw, bh) / min(bw, bh) > PD_MAX_ASPECT:
            geom_excluded[f"aspect_gt_{PD_MAX_ASPECT}"] += 1
            continue
        valid_boxes_by_img[key].append({
            "cls": PD_CLASS_MAP[r["class"]],
            "pd_split": r["pd_split"],
            "filename": r["filename"],
            "extracted_filename": efn,
            "img_path": img_path,
            "xmin": x1,
            "ymin": y1,
            "xmax": x2,
            "ymax": y2,
        })

    # Deuxième passage : produire les recadrages C1 64x64 et vérifier la distance pHash vs PlantVillage
    crop_pv_excluded = 0
    for key in sorted(valid_boxes_by_img.keys()):
        boxes = valid_boxes_by_img[key]
        g_id, g_src = key_to_group[key]
        img_path = boxes[0]["img_path"]
        full_stem = Path(boxes[0]["extracted_filename"]).stem
        if len(full_stem) > 60:
            stem_h = hashlib.sha1(boxes[0]["filename"].encode("utf-8")).hexdigest()[:8]
            stem_safe = f"{full_stem[:51]}_{stem_h}"
        else:
            stem_safe = full_stem

        img_crops_temp = []
        with Image.open(img_path) as im:
            for b_i, b in enumerate(boxes):
                crop_im = crop_c1_square(im, b["xmin"], b["ymin"], b["xmax"], b["ymax"])
                # Calcul pHash du crop pour vérifier qu'aucun crop ne tombe à d <= 10 de PlantVillage
                import imagehash
                ch_hex = str(imagehash.phash(crop_im))
                ch_u64 = int(ch_hex, 16)
                img_crops_temp.append((b_i, b, crop_im, ch_u64, ch_hex))

        # Vérifier cross-distance crop vs PV (tout PV 5 classes, incluant P1)
        c_arr = np.array([x[3] for x in img_crops_temp], dtype=np.uint64)
        cross_crop_pv = find_cross_hamming_pairs(pv_all_hashes_u64, c_arr, max_dist=CROSS_DATASET_MAX_DIST)
        bad_crop_indices = {j_c for _, j_c, _ in cross_crop_pv}
        if bad_crop_indices:
            crop_pv_excluded += len(bad_crop_indices)
            exclusions_log.append({
                "filename": f"{key[0]}/{key[1]} ({len(bad_crop_indices)} crop(s))",
                "n_boxes_raw": len(bad_crop_indices),
                "motif": "crop_plantdoc_proximite_plantvillage_d_le_10",
            })

        kept_crops = [x for idx_c, x in enumerate(img_crops_temp) if idx_c not in bad_crop_indices]
        n_boxes_kept = len(kept_crops)
        if n_boxes_kept == 0:
            continue

        for b_i, b, crop_im, ch_u64, ch_hex in kept_crops:
            crop_name = f"{b['pd_split'].lower()}_{stem_safe}_b{b_i:02d}.png"
            out_path = PD_CROP_OUT / b["cls"] / crop_name
            if write_crops:
                crop_im.save(out_path, format="PNG")
                file_sha = sha256_file(out_path)
            else:
                file_sha = ""
            crop_hashes_u64.append(ch_u64)
            crop_rows.append({
                "path": rel_posix(out_path),
                "class": b["cls"],
                "source": "plantdoc",
                "group_id": g_id,
                "group_source": g_src,
                "sha256": file_sha,
                "pd_split": b["pd_split"],
                "n_boxes": n_boxes_kept,
                "_orig_filename": b["filename"],
            })

    # Statistiques détaillées par classe et contrôle STOP (TYLCV >= 20 groupes)
    per_class_stats: dict[str, dict[str, int]] = {}
    for _, cls in PV_CLASSES:
        rows_c = [r for r in crop_rows if r["class"] == cls]
        imgs_c = {(r["pd_split"], r["_orig_filename"]) for r in rows_c}
        test_rows_c = [r for r in rows_c if r["pd_split"] == "TEST"]
        test_imgs_c = {(r["pd_split"], r["_orig_filename"]) for r in test_rows_c}
        grps_c = {r["group_id"] for r in rows_c}
        per_class_stats[cls] = {
            "n_images": len(imgs_c),
            "n_boxes_c1": len(rows_c),
            "n_groups": len(grps_c),
            "n_test_images": len(test_imgs_c),
            "n_test_boxes": len(test_rows_c),
        }

    if per_class_stats["tylcv"]["n_groups"] < PD_MIN_GROUPS_TYLCV:
        raise RuntimeError(
            f"STOP : PlantDoc TYLCV n'a que {per_class_stats['tylcv']['n_groups']} groupes (< {PD_MIN_GROUPS_TYLCV})"
        )

    # Nettoyer le champ auxiliaire avant export
    for r in crop_rows:
        r.pop("_orig_filename", None)

    return {
        "crop_rows": crop_rows,
        "exclusions_log": exclusions_log,
        "contradictory_details": contradictory_details,
        "pv_leak_details": pv_leak_details,
        "geom_excluded": dict(geom_excluded),
        "crop_pv_excluded": crop_pv_excluded,
        "per_class_stats": per_class_stats,
        "n_retained_images": len({(r["pd_split"], Path(r["path"]).name.rsplit("_b", 1)[0]) for r in crop_rows}),
        "n_groups": len({r["group_id"] for r in crop_rows}),
    }


def write_all_splits(pv_res: dict[str, Any], pd_res: dict[str, Any]) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    pv_cols = ["path", "class", "source", "group_id", "group_source", "sha256"]

    records = pv_res["records"]
    split_of_idx = pv_res["split_of_idx"]
    reduced_set = pv_res["train_reduced_indices"]

    def make_pv_df(idxs: list[int]) -> pd.DataFrame:
        rows = [
            {
                "path": records[i]["rel_path"],
                "class": records[i]["class"],
                "source": records[i]["source"],
                "group_id": records[i]["group_id"],
                "group_source": records[i]["group_source"],
                "sha256": records[i]["sha256"],
            }
            for i in sorted(idxs, key=lambda k: (records[k]["class"], records[k]["rel_path"]))
        ]
        return pd.DataFrame(rows, columns=pv_cols)

    train_pool_idxs = [i for i, sp in split_of_idx.items() if sp == "train_pool"]
    val_idxs = [i for i, sp in split_of_idx.items() if sp == "val"]
    test_idxs = [i for i, sp in split_of_idx.items() if sp == "test"]
    reduced_idxs = sorted(reduced_set)

    make_pv_df(train_pool_idxs).to_csv(SPLITS_DIR / "train_pool.csv", index=False)
    make_pv_df(reduced_idxs).to_csv(SPLITS_DIR / "train_reduced.csv", index=False)
    make_pv_df(val_idxs).to_csv(SPLITS_DIR / "val.csv", index=False)
    make_pv_df(test_idxs).to_csv(SPLITS_DIR / "test.csv", index=False)

    excl_df = pd.DataFrame(
        sorted(pv_res["excluded_rows"], key=lambda r: (r["class"], r["path"])),
        columns=["path", "class", "source", "reason", "sha256"],
    )
    excl_df.to_csv(SPLITS_DIR / "plantvillage_excluded.csv", index=False)

    pd_cols = ["path", "class", "source", "group_id", "group_source", "sha256", "pd_split", "n_boxes"]
    pd_df = pd.DataFrame(
        sorted(pd_res["crop_rows"], key=lambda r: (r["class"], r["path"])),
        columns=pd_cols,
    )
    pd_df.to_csv(SPLITS_DIR / "plantdoc_external.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prépare les partitions figées P1 v2 (5 classes) + PlantDoc C1.")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Exécute la partition finale P1 v2, les grilles d=7..10 et l'audit PlantDoc sans écrire de CSV ni de crops.",
    )
    args = parser.parse_args(argv)

    seeds_cfg = load_yaml(SEEDS_CONFIG)
    overrides_cfg = load_yaml(OVERRIDES_CONFIG)
    pd_exclusions_cfg = load_yaml(PD_EXCLUSIONS_CONFIG)

    print("=== 1. Construction P1 PlantVillage v2 (5 classes : leaf-map + surcharges + pHash d<=6) ===", flush=True)
    pv_res = build_plantvillage_p1(seeds_cfg, overrides_cfg)
    print(f"Images P1 retenues : {len(pv_res['records'])} | exclues : {len(pv_res['excluded_rows'])}", flush=True)
    print(f"Surcharges appliquées : {pv_res['applied_overrides']}", flush=True)
    print(f"Fusions inter-groupes ajoutées par pHash d<=6 : {pv_res['phash_merges_count']}", flush=True)
    for cls, st in pv_res["split_summary"].items():
        print(
            f"  {cls:20s}: groupes={st['total_groups']} (tailles={st['group_sizes']}, src={st['group_sources']}) | "
            f"test={st['test_images']} ({st['test_groups']}g), val={st['val_images']} ({st['val_groups']}g), "
            f"train_pool={st['train_pool_images']} ({st['train_pool_groups']}g)",
            flush=True,
        )
    print(
        f"Contrôle BLOQUANT : cross_le6={len(pv_res['cross_le6'])}, "
        f"cross_off={len(pv_res['cross_off'])}, cross_override={len(pv_res['cross_override'])}",
        flush=True,
    )
    cross_7_10 = pv_res["cross_7_10"]
    by_cls_7_10 = Counter(pv_res["records"][i]["class"] for i, _, _, _, _ in cross_7_10)
    by_dist_7_10 = Counter(d for _, _, d, _, _ in cross_7_10)
    print(
        f"Contrôle INFORMATIF : {len(cross_7_10)} paires intra-classe d=7..10 à cheval "
        f"(par dist={dict(sorted(by_dist_7_10.items()))}, par classe={dict(by_cls_7_10)})",
        flush=True,
    )
    for idx, (i, j, d, sa, sb) in enumerate(cross_7_10, 1):
        ra, rb = pv_res["records"][i], pv_res["records"][j]
        if d <= 8 or ra["class"] == "tylcv":
            print(
                f"  [d={d}] #{idx:3d}: {ra['class']:20s} | {sa}<->{sb} | "
                f"{ra['official_id'].split(':::')[-1]} ({ra['name']}) <-> "
                f"{rb['official_id'].split(':::')[-1]} ({rb['name']})",
                flush=True,
            )

    tylcv_7_10 = [p for p in cross_7_10 if pv_res["records"][p[0]]["class"] == "tylcv"]
    grids_all = render_cross_split_grids(pv_res["records"], cross_7_10, prefix="final_v2_d7_10")
    grids_tylcv = render_cross_split_grids(pv_res["records"], tylcv_7_10, prefix="final_v2_tylcv_d7_10")
    print(
        f"Grilles d=7..10 finales v2 générées : {len(grids_all)} pages globales, "
        f"{len(grids_tylcv)} pages dédiées TYLCV ({len(tylcv_7_10)} paires).",
        flush=True,
    )

    print("\n=== 2. Traitement & recadrage C1 PlantDoc (v2, 5 classes) ===", flush=True)
    pd_res = build_plantdoc_external(
        pv_res["all_pv_hashes_u64"],
        pv_res["p1_hashes_u64"],
        pd_exclusions_cfg,
        write_crops=not args.audit_only,
    )
    print(
        f"PlantDoc crops retenus : {len(pd_res['crop_rows'])} | "
        f"images={pd_res['n_retained_images']} | groupes={pd_res['n_groups']}",
        flush=True,
    )
    for _, cls in PV_CLASSES:
        st = pd_res["per_class_stats"][cls]
        print(
            f"  {cls:20s}: images={st['n_images']:3d} | crops_C1={st['n_boxes_c1']:3d} | "
            f"groupes={st['n_groups']:3d} | TEST_seul={st['n_test_images']:2d} img / {st['n_test_boxes']:2d} crops",
            flush=True,
        )
    print(f"Exclusions géométriques PlantDoc : {pd_res['geom_excluded']}", flush=True)
    print(f"Crops exclus pour d<=10 vs PV : {pd_res['crop_pv_excluded']}", flush=True)
    print("Journal des exclusions PlantDoc :", flush=True)
    for ex in pd_res["exclusions_log"]:
        print(f"  - {ex['motif']}: {ex['filename']} ({ex['n_boxes_raw']} boîtes)", flush=True)

    if args.audit_only:
        print("\nMode --audit-only : aucune liste CSV ni recadrage écrit.", flush=True)
        return 0

    print("\n=== 3. Écriture des listes figées dans data/splits/v2/ ===", flush=True)
    write_all_splits(pv_res, pd_res)
    print("Listes CSV v2 écrites avec succès.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
