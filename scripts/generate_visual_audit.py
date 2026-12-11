"""Génère les planches « Généré vs Plus proche voisin réel » et calcule le taux de duplication.

Livrable obligatoire du sujet :
- Distance au plus proche voisin réel (dans train_reduced.csv) ;
- Taux de duplication (quasi-doublons syn->train et intra-synthétiques par pHash et distance cosinus) ;
- Diversité intra-classe ;
- Planche visuelle comparative « Réel vs Généré » et « Généré vs Plus proche voisin réel ».

Usage :
  python scripts/generate_visual_audit.py \
      --syn-dir experiments/modelA_baseline/samples_best760_100perclass \
      --out-dir experiments/modelA_baseline/audit_best760
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.stylegan_dataset import CLASS_NAMES
from src.training.metrics_eval import (
    InceptionFeatureExtractor,
    compute_fid,
    compute_intra_class_diversity,
    compute_kid,
)


def _load_dir_paths_and_labels(dataset_dir: Path) -> tuple[list[Path], np.ndarray]:
    entries = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))["labels"]
    paths = [dataset_dir / rel for rel, _ in entries]
    labels = np.asarray([int(cid) for _, cid in entries], dtype=np.int64)
    return paths, labels


def _compute_phash_u64(paths: list[Path]) -> np.ndarray:
    out = np.empty(len(paths), dtype=np.uint64)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            h = imagehash.phash(im.convert("RGB"), hash_size=8)
        out[i] = np.uint64(int(str(h), 16))
    return out


def _min_hamming_distances(a: np.ndarray, b: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """Distance de Hamming minimale entre chaque hash 64 bits de ``a`` et ``b``."""
    out = np.empty(len(a), dtype=np.int32)
    for i, ha in enumerate(a):
        xor = np.bitwise_xor(ha, b)
        # popcount vectorisé sur uint64 via vue uint8
        bits = np.unpackbits(xor.view(np.uint8)).reshape(len(b), 64).sum(axis=1)
        if exclude_self:
            bits[i] = 65
        out[i] = int(bits.min())
    return out


def _save_nn_comparison_plate(
    syn_paths: list[Path],
    syn_labels: np.ndarray,
    train_paths: list[Path],
    nn_indices: np.ndarray,
    nn_dists: np.ndarray,
    out_path: Path,
    *,
    cols: int = 4,
) -> None:
    """Sauvegarde une planche 5 lignes (classes) × cols paires [Généré | Plus proche voisin réel]."""
    tile = 64
    pair_gap = 2
    col_gap = 10
    row_gap = 16
    left_margin = 148
    top_margin = 28

    pair_w = tile * 2 + pair_gap
    canvas_w = left_margin + cols * pair_w + (cols + 1) * col_gap
    canvas_h = top_margin + len(CLASS_NAMES) * (tile + row_gap) + 8
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 8),
        "Generated (left) vs Nearest Real Neighbor in train_reduced (right) | cos dist shown below",
        fill=(235, 235, 240),
    )

    for row_idx, cls_name in enumerate(CLASS_NAMES):
        y0 = top_margin + row_idx * (tile + row_gap)
        draw.text((8, y0 + tile // 2 - 6), f"{row_idx}: {cls_name}", fill=(230, 230, 235))

        cls_indices = np.where(syn_labels == row_idx)[0]
        # Afficher les cols exemples les PLUS PROCHES du train (contrôle strict anti-mémorisation)
        order = cls_indices[np.argsort(nn_dists[cls_indices])][:cols]
        for c_i, s_idx in enumerate(order):
            x0 = left_margin + col_gap + c_i * (pair_w + col_gap)
            with Image.open(syn_paths[s_idx]) as im_s:
                canvas.paste(im_s.convert("RGB").resize((tile, tile)), (x0, y0))
            with Image.open(train_paths[int(nn_indices[s_idx])]) as im_r:
                canvas.paste(im_r.convert("RGB").resize((tile, tile)), (x0 + tile + pair_gap, y0))
            draw.text((x0 + 2, y0 + tile + 2), f"d_cos={nn_dists[s_idx]:.3f}", fill=(200, 220, 200))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def run_visual_audit(
    syn_dir: Path,
    out_dir: Path,
    *,
    train_dir: Path = REPO_ROOT / "data" / "processed" / "stylegan2ada_train_reduced_64_v2",
    val_dir: Path = REPO_ROOT / "data" / "processed" / "stylegan2ada_val_64_v2",
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = InceptionFeatureExtractor(device=device)

    syn_paths, syn_labels = _load_dir_paths_and_labels(syn_dir)
    train_paths, _ = _load_dir_paths_and_labels(train_dir)

    syn_feats, _ = ext.extract_from_image_dir(syn_dir)
    train_feats, _ = ext.extract_from_image_dir(train_dir)
    val_feats, _ = ext.extract_from_image_dir(val_dir)

    # Distances cosinus dans l'espace Inception
    s_norm = syn_feats / np.maximum(np.linalg.norm(syn_feats, axis=1, keepdims=True), 1e-12)
    t_norm = train_feats / np.maximum(np.linalg.norm(train_feats, axis=1, keepdims=True), 1e-12)

    sim_st = s_norm @ t_norm.T
    nn_idx = np.argmax(sim_st, axis=1)
    nn_cos_dist = np.clip(1.0 - sim_st[np.arange(len(syn_paths)), nn_idx], 0.0, 2.0)

    # Doublons intra-synthétiques (Inception cosinus < 0.03)
    sim_ss = s_norm @ s_norm.T
    np.fill_diagonal(sim_ss, -2.0)
    intra_nn_cos = np.clip(1.0 - np.max(sim_ss, axis=1), 0.0, 2.0)

    # Contrôle pHash (seuil projet d <= 4 quasi-doublon, d <= 6 très proche)
    syn_phash = _compute_phash_u64(syn_paths)
    train_phash = _compute_phash_u64(train_paths)
    phash_st = _min_hamming_distances(syn_phash, train_phash, exclude_self=False)
    phash_ss = _min_hamming_distances(syn_phash, syn_phash, exclude_self=True)

    kid_mean, kid_std = compute_kid(val_feats, syn_feats, seed=42)
    fid = compute_fid(val_feats, syn_feats)
    div = compute_intra_class_diversity(syn_feats, syn_labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_nn_comparison_plate(
        syn_paths,
        syn_labels,
        train_paths,
        nn_idx,
        nn_cos_dist,
        out_dir / "generated_vs_nearest_real.png",
        cols=4,
    )

    report = {
        "syn_dir": str(syn_dir),
        "n_synthetic": len(syn_paths),
        "val_kid_mean": kid_mean,
        "val_kid_std": kid_std,
        "val_fid": fid,
        "nn_train_cos_dist": {
            "mean": float(np.mean(nn_cos_dist)),
            "p05": float(np.percentile(nn_cos_dist, 5)),
            "min": float(np.min(nn_cos_dist)),
        },
        "intra_syn_nn_cos_dist": {
            "mean": float(np.mean(intra_nn_cos)),
            "p05": float(np.percentile(intra_nn_cos, 5)),
            "dup_rate_cos_lt_0_03": float(np.mean(intra_nn_cos < 0.03)),
        },
        "phash_duplication": {
            "syn_to_train_le4_rate": float(np.mean(phash_st <= 4)),
            "syn_to_train_le6_rate": float(np.mean(phash_st <= 6)),
            "syn_to_train_min_hamming": int(phash_st.min()),
            "intra_syn_le4_rate": float(np.mean(phash_ss <= 4)),
            "intra_syn_le6_rate": float(np.mean(phash_ss <= 6)),
            "intra_syn_min_hamming": int(phash_ss.min()),
        },
        "diversity": div,
    }
    (out_dir / "audit_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit anti-mémorisation, doublons et planche NN.")
    parser.add_argument("--syn-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    rep = run_visual_audit(args.syn_dir, args.out_dir)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
