"""Téléchargement reproductible des données brutes et reconstruction des recadrages C1 (Phase 2 v2).

Permet à tout membre de l'équipe de reconstruire intégralement en une commande :
  1. data/raw/plantvillage/ (sparse-checkout au commit exact 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a,
     uniquement leaf_grouping/leaf-map.json + les 5 classes tomate retenues) ;
  2. data/raw/plantdoc/ (dépôt au commit exact 4730a23, extraction directe des 746 images tomate
     depuis les blobs Git afin d'éviter les erreurs NTFS liées aux caractères '?' dans les noms) ;
  3. data/processed/plantdoc_c1_64_v2/ (1 861 recadrages C1 64x64 Lanczos) sans modifier les listes
     figées data/splits/v2/*.csv ;
  4. Vérification intégrale des chemins et empreintes SHA-256 contre data/splits/v2/*.csv.

Usage :
  python scripts/download_data.py                 # télécharge, recadre PlantDoc et vérifie tout
  python scripts/download_data.py --verify-only   # vérifie uniquement les fichiers locaux vs splits v2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare_data import (
    PD_EXCLUSIONS_CONFIG,
    build_plantdoc_external,
    build_plantvillage_p1,
    load_yaml,
    OVERRIDES_CONFIG,
    SEEDS_CONFIG,
    sha256_file,
)

PV_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
PV_COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
PV_DIR = REPO_ROOT / "data" / "raw" / "plantvillage"
PV_SPARSE_PATHS = [
    "leaf_grouping/leaf-map.json",
    "raw/color/Tomato___healthy",
    "raw/color/Tomato___Early_blight",
    "raw/color/Tomato___Late_blight",
    "raw/color/Tomato___Septoria_leaf_spot",
    "raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus",
]

PD_URL = "https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git"
PD_COMMIT = "4730a23"
PD_DIR = REPO_ROOT / "data" / "raw" / "plantdoc"

SPLITS_V2_DIR = REPO_ROOT / "data" / "splits" / "v2"
INVALID_FS_CHARS = re.compile(r'[<>:"/\\|?*]')


def run_git(args: list[str], cwd: Path) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Échec git {' '.join(args)} (code {proc.returncode}) : {err}")
    return proc.stdout


def sanitize_plantdoc_filename(orig_name: str) -> tuple[str, bool]:
    """Assainit de manière déterministe les noms contenant des caractères interdits sur NTFS."""
    if not INVALID_FS_CHARS.search(orig_name):
        return orig_name, False
    p = Path(orig_name)
    suffix = p.suffix if p.suffix else ".jpg"
    stem_clean = INVALID_FS_CHARS.sub("_", p.stem)[:80]
    h8 = hashlib.sha1(orig_name.encode("utf-8")).hexdigest()[:8]
    return f"{stem_clean}_{h8}{suffix}", True


def download_plantvillage() -> None:
    """Télécharge PlantVillage (5 classes tomate + leaf-map.json) via sparse-checkout."""
    PV_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not (PV_DIR / ".git").exists():
        print(f"[1/4] Clonage PlantVillage (sparse-checkout) dans {PV_DIR} ...", flush=True)
        run_git(["clone", "--filter=blob:none", "--no-checkout", PV_URL, str(PV_DIR)], cwd=REPO_ROOT)
    else:
        print(f"[1/4] Dépôt PlantVillage déjà présent : mise à jour du sparse-checkout ...", flush=True)

    run_git(["sparse-checkout", "init", "--no-cone"], cwd=PV_DIR)
    run_git(["sparse-checkout", "set", *PV_SPARSE_PATHS], cwd=PV_DIR)
    run_git(["checkout", PV_COMMIT], cwd=PV_DIR)
    print(f"      PlantVillage prêt au commit {PV_COMMIT[:7]}.", flush=True)


def download_and_extract_plantdoc() -> None:
    """Télécharge PlantDoc au commit exact et extrait les images tomate depuis les blobs Git."""
    PD_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not (PD_DIR / ".git").exists():
        print(f"[2/4] Clonage PlantDoc (--no-checkout) dans {PD_DIR} ...", flush=True)
        run_git(["clone", "--no-checkout", PD_URL, str(PD_DIR)], cwd=REPO_ROOT)
    else:
        print(f"[2/4] Dépôt PlantDoc déjà présent : vérification des annotations et blobs ...", flush=True)

    # Extraire les fichiers CSV d'annotations au commit figé
    for csv_name in ("train_labels.csv", "test_labels.csv"):
        blob = run_git(["show", f"{PD_COMMIT}:{csv_name}"], cwd=PD_DIR)
        (PD_DIR / csv_name).write_bytes(blob)

    tr = pd.read_csv(PD_DIR / "train_labels.csv")
    te = pd.read_csv(PD_DIR / "test_labels.csv")
    tr["pd_split"] = "TRAIN"
    te["pd_split"] = "TEST"
    df = pd.concat([tr, te], ignore_index=True)

    # Conserver toutes les images contenant au moins une annotation de classe Tomate
    tomato_df = df[df["class"].str.contains("tomato", case=False, na=False)]
    unique_pairs = (
        tomato_df[["pd_split", "filename"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    out_root = PD_DIR / "tomato_images"
    (out_root / "TRAIN").mkdir(parents=True, exist_ok=True)
    (out_root / "TEST").mkdir(parents=True, exist_ok=True)

    map_rows: list[dict[str, object]] = []
    extracted_count = 0
    for _, row in unique_pairs.iterrows():
        sp = str(row["pd_split"])
        orig_fn = str(row["filename"])
        ext_fn, is_san = sanitize_plantdoc_filename(orig_fn)
        dest = out_root / sp / ext_fn

        if not dest.is_file():
            blob = run_git(["show", f"{PD_COMMIT}:{sp}/{orig_fn}"], cwd=PD_DIR)
            dest.write_bytes(blob)
            extracted_count += 1

        with Image.open(dest) as im:
            w, h = im.size
            mode = im.mode

        map_rows.append({
            "pd_split": sp,
            "original_filename": orig_fn,
            "extracted_filename": ext_fn,
            "sanitized": is_san,
            "width": w,
            "height": h,
            "mode": mode,
        })

    map_path = PD_DIR / "tomato_filename_map.csv"
    with map_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pd_split", "original_filename", "extracted_filename", "sanitized", "width", "height", "mode"],
        )
        writer.writeheader()
        writer.writerows(map_rows)

    print(
        f"      PlantDoc prêt au commit {PD_COMMIT} ({len(map_rows)} images tomate, "
        f"{extracted_count} nouvellement extraites).",
        flush=True,
    )


def regenerate_plantdoc_crops() -> None:
    """Reconstruit data/processed/plantdoc_c1_64_v2/ sans réécrire les listes figées data/splits/v2/."""
    print("[3/4] Génération des recadrages C1 64x64 PlantDoc dans data/processed/plantdoc_c1_64_v2/ ...", flush=True)
    seeds_cfg = load_yaml(SEEDS_CONFIG)
    overrides_cfg = load_yaml(OVERRIDES_CONFIG)
    pd_exclusions_cfg = load_yaml(PD_EXCLUSIONS_CONFIG)

    pv_res = build_plantvillage_p1(seeds_cfg, overrides_cfg)
    pd_res = build_plantdoc_external(
        pv_res["all_pv_hashes_u64"],
        pv_res["p1_hashes_u64"],
        pd_exclusions_cfg,
        write_crops=True,
    )
    print(
        f"      {len(pd_res['crop_rows'])} recadrages C1 générés ({pd_res['n_groups']} groupes).",
        flush=True,
    )


def verify_against_frozen_splits() -> int:
    """Vérifie que chaque fichier référencé dans data/splits/v2/*.csv existe et correspond à son sha256."""
    print("[4/4] Vérification d'intégrité contre les listes figées data/splits/v2/ ...", flush=True)
    checked_files = 0
    missing: list[str] = []
    sha_mismatch: list[str] = []

    for csv_name in ("train_pool.csv", "train_reduced.csv", "val.csv", "test.csv", "plantdoc_external.csv"):
        csv_path = SPLITS_V2_DIR / csv_name
        if not csv_path.is_file():
            raise FileNotFoundError(f"Liste figée introuvable : {csv_path}")
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            rel_p = str(row["path"])
            expected_sha = str(row["sha256"])
            full_p = REPO_ROOT / rel_p
            if not full_p.is_file():
                missing.append(f"{csv_name}: {rel_p}")
                continue
            actual_sha = sha256_file(full_p)
            if actual_sha != expected_sha:
                sha_mismatch.append(f"{csv_name}: {rel_p} (attendu {expected_sha[:12]}, obtenu {actual_sha[:12]})")
            checked_files += 1

    if missing or sha_mismatch:
        print(f"ERREUR : {len(missing)} fichier(s) manquant(s), {len(sha_mismatch)} écart(s) SHA-256.", file=sys.stderr)
        for m in missing[:10]:
            print(f"  MANQUANT : {m}", file=sys.stderr)
        for s in sha_mismatch[:10]:
            print(f"  SHA256   : {s}", file=sys.stderr)
        return 1

    print(
        f"      SUCCÈS : {checked_files} références vérifiées (0 fichier manquant, 0 écart SHA-256).",
        flush=True,
    )
    print("      Lancez maintenant : python -m pytest -v tests/", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Télécharge PlantVillage + PlantDoc aux commits figés et reconstruit les crops C1 v2."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Ne télécharge rien : vérifie uniquement l'existence et le SHA-256 des fichiers vs data/splits/v2/.",
    )
    parser.add_argument(
        "--skip-crops",
        action="store_true",
        help="Télécharge uniquement data/raw/ sans regénérer data/processed/plantdoc_c1_64_v2/.",
    )
    args = parser.parse_args(argv)

    if not args.verify_only:
        download_plantvillage()
        download_and_extract_plantdoc()
        if not args.skip_crops:
            regenerate_plantdoc_crops()

    return verify_against_frozen_splits()


if __name__ == "__main__":
    raise SystemExit(main())
