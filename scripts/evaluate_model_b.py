"""Évaluation finale du Modèle B (copie conforme de scripts/evaluate_model_a.py, sorties dans reports/phase4_model_b) : meilleur checkpoint (KID sur val), contrôles et planches.

Usage : python scripts/evaluate_model_b.py --allow-reference-fallback
Ne lit que ``train_reduced.csv`` et ``val.csv`` (jamais ``test.csv`` ni PlantDoc). N'entraîne rien.
Sorties : ``reports/phase4_model_b/`` (JSON, courbes, planches).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.data.gan_dataset import load_split_images
from src.evaluation.gan_metrics import GanEvaluator, lpips_features, mmd2_unbiased, pairwise_lpips
from src.training.stylegan2ada_trainer import Trainer, load_config
from src.utils.native_ops import add_native_ops_cli_args

EXTRA_SEEDS = (123, 456)  # graines jamais utilisées pendant le run ni pour la sélection


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def curves(run: Path, out: Path, ref: dict, best_kimg: float) -> None:
    st, me = read_jsonl(run / "stats.jsonl"), read_jsonl(run / "metrics.jsonl")
    kx, mx = [r["kimg"] for r in st], [r["kimg"] for r in me]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), constrained_layout=True)
    real = ref["real_train_vs_val"]
    for ax, (key, title, level) in zip(axes.flat, [
        ("kid", "KID (val)", real["kid"]), ("fid", "FID (val)", real["fid"]),
        ("probe_accuracy", "Sonde de classe", ref["probe_val_accuracy"]),
        ("diversity_ratio_vs_train", "Diversité intra-classe / train", 1.0),
        ("nn_ratio_vs_val", "LPIPS plus proche voisin / val", 1.0)]):
        ax.plot(mx, [r[key] for r in me], "o-", color="#2a6fbb", ms=4)
        ax.axhline(level, color="#777777", ls="--", lw=1, label="réel")
        ax.legend(frameon=False)
        ax.set_title(title)
    axes[0, 0].set_yscale("log")
    ax = axes.flat[5]
    ax.plot(kx, [r["Loss/G/loss"] for r in st], color="#2a6fbb", lw=1, label="G")
    ax.plot(kx, [r["Loss/D/loss"] for r in st], color="#c8622a", lw=1, label="D")
    ax.legend(frameon=False)
    ax.set_title("Pertes")
    axes.flat[6].plot(kx, [r["augment_p"] for r in st], color="#2a6fbb", lw=1)
    axes.flat[6].set_title("Probabilité ADA p")
    axes.flat[7].plot(kx, [r["sec_per_kimg"] for r in st], color="#2a6fbb", lw=1)
    axes.flat[7].set_title("s / kimg")
    for ax in axes.flat:
        ax.axvline(best_kimg, color="#3a9a5b", lw=1, ls=":")
        ax.set_xlabel("kimg")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Modèle B — pointillé vert : checkpoint retenu")
    fig.savefig(out, dpi=110)
    plt.close(fig)


def nn_plate(gen, real, dist, labels, classes, out: Path, scale: int = 2) -> None:
    """Par classe : 5 générées les plus proches du train, puis 5 au hasard, au-dessus de leur plus proche voisin."""
    s = 64 * scale
    rng = np.random.RandomState(42)
    canvas = Image.new("RGB", (10 * (s + 2), len(classes) * (2 * s + 34)), "white")
    draw = ImageDraw.Draw(canvas)
    for c, name in enumerate(classes):
        idx = np.where(labels == c)[0]
        order = idx[np.argsort(dist[idx].min(1))]
        pick = list(order[:5]) + list(rng.choice(order[5:], 5, replace=False))
        y = c * (2 * s + 34)
        draw.text((4, y), f"{name} : haut = genere, bas = plus proche reel (train_reduced ou miroir) ; "
                          "5 plus proches puis 5 au hasard", fill="black")
        for k, i in enumerate(pick):
            j = int(dist[i].argmin())
            x = k * (s + 2)
            for row, im in enumerate((gen[i], real[j])):
                canvas.paste(Image.fromarray(im).resize((s, s), Image.Resampling.NEAREST), (x, y + 14 + row * s))
            draw.text((x + 2, y + 14 + 2 * s), f"{dist[i, j]:.3f}", fill="black")
    canvas.save(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/model_b.yaml")
    add_native_ops_cli_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    classes = cfg["data"]["classes"]
    run = REPO_ROOT / "experiments" / cfg["run_name"]
    out = REPO_ROOT / "reports/phase4_model_b"
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tr = Trainer(cfg, Path(tmp), allow_reference_fallback=args.allow_reference_fallback)
    tr_ck = sorted((run / "checkpoints").glob("ckpt-*.pt"))[-1]
    last = torch.load(tr_ck, map_location="cpu", weights_only=False)
    state = last["state"]
    if not state.get("finished"):
        raise SystemExit("Le run n'est pas terminé : évaluation finale refusée.")
    best_ck = run / "checkpoints" / f"ckpt-{state['best']['nimg'] // 1000:06d}.pt"
    val, val_l, _ = load_split_images(REPO_ROOT / cfg["data"]["val_split"])
    ev = GanEvaluator(train_imgs=tr.train_imgs_np, train_labels=tr.train_labels_np, val_imgs=val, val_labels=val_l,
                      nets_dir=REPO_ROOT / "experiments/metric_nets", nets_sha256=cfg["metric_nets"],
                      cfg=cfg["evaluation"], n_classes=len(classes), device=tr.device)
    n_cls = len(classes)
    result: dict = {"reference": ev.reference, "run": {k: v for k, v in state.items() if k != "history"},
                    "history": state["history"], "checkpoints": {}}
    result["reference"]["kid_per_class_train_vs_val"] = [
        mmd2_unbiased(ev.inc_val[ev.val_labels == c], ev.inc_train[ev.train_labels == c]) for c in range(n_cls)]
    for tag, ck in (("best", best_ck), ("last", tr_ck)):
        tr.G_ema.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["G_ema"])
        result["checkpoints"][tag] = {
            "file": ck.name, "sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
            "evals": {str(s): ev.evaluate(tr.G_ema, s) for s in (cfg["sampling"]["seed"], *EXTRA_SEEDS)}}
    tr.G_ema.load_state_dict(torch.load(best_ck, map_location="cpu", weights_only=False)["G_ema"])

    # Mémorisation : 2400 images (graine 123) contre train_reduced + ses miroirs, et référence val.
    imgs, labels = ev.generate(tr.G_ema, cfg["evaluation"]["gen_per_class"], EXTRA_SEEDS[0])
    _, vgg = ev._nets()
    real = np.concatenate([ev.train_imgs, ev.train_imgs[:, :, ::-1]])
    real_l = np.concatenate([ev.train_labels, ev.train_labels])
    lp_real = lpips_features(vgg, ev._to_tensor(real))
    lp_gen, lp_val = lpips_features(vgg, imgs), lpips_features(vgg, ev._to_tensor(val))
    d_gen = pairwise_lpips(lp_gen, lp_real, tr.device)
    d_val = pairwise_lpips(lp_val, lp_real, tr.device)
    g_tr = d_gen.min(1)
    nn_val_tr = d_val.min(1)
    # gén→val et train→val : proximité de référence vers des images jamais vues.
    g_val = pairwise_lpips(lp_gen, lp_val, tr.device).min(1)
    tr_val = pairwise_lpips(lp_real[:500], lp_val, tr.device).min(1)
    # À effectif réel égal (val = 240 images) : sous-échantillon de 48 images train par classe, sans miroir.
    rng = np.random.RandomState(42)
    sub = np.concatenate([rng.choice(np.where(ev.train_labels == c)[0], 48, replace=False) for c in range(n_cls)])
    g_sub = d_gen[:, sub].min(1)
    thr = float(np.percentile(nn_val_tr, 1))
    near = d_gen.argmin(1)
    result["memorization"] = {
        "n_generated": len(labels), "seed": EXTRA_SEEDS[0], "reference": "train_reduced (500) + miroirs (500)",
        "gen_to_train": {p: float(np.percentile(g_tr, q)) for p, q in (("min", 0), ("p01", 1), ("p05", 5), ("median", 50))},
        "val_to_train": {p: float(np.percentile(nn_val_tr, q)) for p, q in (("min", 0), ("p01", 1), ("p05", 5), ("median", 50))},
        "fraction_gen_below_val_p01": float((g_tr < thr).mean()), "val_p01": thr,
        "fraction_gen_below_val_min": float((g_tr < nn_val_tr.min()).mean()),
        "gen_to_val_median": float(np.median(g_val)), "train_to_val_median": float(np.median(tr_val)),
        "gen_to_train_subset240_median": float(np.median(g_sub)),
        "per_class_gen_to_train_median": [float(np.median(g_tr[labels == c])) for c in range(n_cls)],
        "per_class_val_to_train_median": [float(np.median(nn_val_tr[val_l == c])) for c in range(n_cls)],
        "nn_same_class_fraction": [float((real_l[near[labels == c]] == c).mean()) for c in range(n_cls)],
        "distinct_train_nn_per_class": [int(len(set((near[labels == c] % 500).tolist()))) for c in range(n_cls)],
    }
    del vgg
    g_np = imgs.permute(0, 2, 3, 1).cpu().numpy()
    nn_plate(g_np, real, d_gen, labels, classes, out / "nearest_neighbours.png")

    # Planche aléatoire non triée (16 par classe, graine 123) à côté du réel (16 par classe).
    def tile(a, l):
        rows = [np.concatenate(list(a[np.where(l == c)[0][:16]]), axis=1) for c in range(n_cls)]
        return np.concatenate(rows, axis=0)
    Image.fromarray(tile(g_np, labels)).resize((2048, 640), Image.Resampling.NEAREST).save(out / "samples_best_random.png")
    Image.fromarray(tile(ev.train_imgs, ev.train_labels)).resize((2048, 640), Image.Resampling.NEAREST).save(out / "samples_real_train.png")
    curves(run, out / "curves.png", ev.reference, state["best"]["kimg"])
    st = read_jsonl(run / "stats.jsonl")
    result["gpu"] = {
        "train_hours": state["train_seconds"] / 3600, "eval_minutes": state["eval_seconds"] / 60,
        "ckpt_seconds": state["ckpt_seconds"], "lost_seconds": state["lost_seconds"],
        "kimg_per_hour": state["cur_nimg"] / 1e3 / (state["train_seconds"] / 3600),
        "peak_vram_gb": max(r["peak_vram_gb"] for r in st), "peak_vram_reserved_gb": max(r["peak_vram_reserved_gb"] for r in st),
        "mean_power_w": float(np.mean([r["gpu_power_w"] for r in st])), "max_temp_c": max(r["gpu_temp_c"] for r in st)}
    (out / "final_evaluation.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("run", "gpu", "memorization")}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
