"""Boucle d'entraînement Phase 3 pour StyleGAN2-ADA conditionnel (Modèle A et Modèle B).

Respecte strictement les règles du projet :
- Aucun poids génératif préentraîné (initialisation aléatoire depuis zéro uniquement ;
  reprise autorisée exclusivement depuis un état ``training-state-*.pt`` local).
- Appel obligatoire à :func:`src.utils.native_ops.ensure_native_ops` avant toute
  construction de réseau (garde-fou D07, aucun repli silencieux).
- Sous-module amont ``src/models/stylegan2ada/`` strictement intact.
- Sauvegarde complète (``G``, ``D``, ``G_ema``, optimiseurs, état ADA, ``pl_mean``,
  ``cur_nimg``, grilles 5 classes × 8 colonnes) tous les ``snapshot_kimg`` (40 kimg par défaut).
- Évaluation KID/FID + anti-mémorisation strictement sur ``val.csv`` (et distances
  au plus proche voisin dans ``train_reduced.csv``), jamais sur ``test.csv`` ni ``PlantDoc``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from src.data.stylegan_dataset import CLASS_NAMES, DEFAULT_RESOLUTION
from src.training.metrics_eval import ValidationEvaluator
from src.utils.native_ops import ensure_native_ops

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("agrosynth.stylegan_trainer")

AUGPIPE_SPECS: dict[str, dict[str, int]] = {
    "blit": dict(xflip=1, rotate90=1, xint=1),
    "geom": dict(scale=1, rotate=1, aniso=1, xfrac=1),
    "color": dict(brightness=1, contrast=1, lumaflip=1, hue=1, saturation=1),
    "bg": dict(xflip=1, rotate90=1, xint=1, scale=1, rotate=1, aniso=1, xfrac=1),
    "bgc": dict(
        xflip=1,
        rotate90=1,
        xint=1,
        scale=1,
        rotate=1,
        aniso=1,
        xfrac=1,
        brightness=1,
        contrast=1,
        lumaflip=1,
        hue=1,
        saturation=1,
    ),
}


@dataclass
class StyleGANTrainConfig:
    run_dir: str
    train_data_dir: str
    val_data_dir: str | None = None
    total_kimg: int = 1000
    snapshot_kimg: int = 40
    kimg_per_tick: int = 4
    batch_size: int = 32
    seed: int = 42
    sample_seed: int = 42
    mirror: bool = True
    aug_mode: str = "ada"  # "ada" | "fixed" | "noaug"
    augpipe: str = "bgc"
    ada_target: float = 0.6
    ada_kimg: int = 100
    ada_interval: int = 4
    augment_p: float = 0.0
    lr: float = 0.0025
    r1_gamma: float | None = None  # None -> auto heuristic: 0.0002 * res^2 / batch_size
    pl_weight: float = 2.0
    ema_kimg: float = 10.0
    ema_rampup: float = 0.05
    fmaps: float = 0.5
    mapping_layers: int = 2
    fp32: bool = False
    allow_tf32: bool = False
    cudnn_benchmark: bool = True
    num_workers: int = 0
    grid_cols: int = 8
    eval_val_metrics: bool = True
    eval_gen_per_class: int = 100
    keep_last_states: int = 3
    auto_early_stop: bool = False
    early_stop_patience: int = 3
    ada_saturation_threshold: float = 0.85
    # Options Modèle B (inactives par défaut pour Modèle A)
    aux_classifier_ckpt: str | None = None
    aux_cls_weight: float = 0.0
    aux_warmup_kimg: float = 0.0
    # Garde-fou CUDA (D07)
    native_ops_config: str | None = None
    allow_reference_fallback: bool = False
    # Reprise locale uniquement (jamais de poids préentraînés externes)
    resume_state: str | None = None


def validate_no_external_pretrained(resume_state: str | None) -> Path | None:
    """Interdit tout chargement de poids préentraînés externes (URL ou preset NVIDIA)."""
    if resume_state is None:
        return None
    lower = resume_state.strip().lower()
    if lower.startswith(("http://", "https://")) or lower in {
        "ffhq256",
        "ffhq512",
        "ffhq1024",
        "celebahq256",
        "lsundog256",
    }:
        raise ValueError(
            f"Interdiction stricte (règle from-scratch) : reprise externe refusée ({resume_state!r})."
        )
    p = Path(resume_state)
    if p.suffix.lower() != ".pt":
        raise ValueError(
            "La reprise n'est autorisée que depuis un fichier local training-state-*.pt "
            f"généré par ce projet (reçu : {resume_state!r})."
        )
    if not p.is_file():
        raise FileNotFoundError(f"Fichier d'état de reprise introuvable : {p}")
    return p


def save_labeled_class_grid(
    images_nchw: np.ndarray,
    out_path: Path,
    *,
    num_classes: int,
    cols: int,
    drange: tuple[float, float] = (-1.0, 1.0),
    header_text: str | None = None,
) -> None:
    """Sauvegarde une grille conditionnelle (5 lignes = 5 classes × cols colonnes) avec légendes."""
    lo, hi = drange
    arr = np.asarray(images_nchw, dtype=np.float32)
    arr = (arr - lo) * (255.0 / (hi - lo))
    arr = np.rint(arr).clip(0, 255).astype(np.uint8)

    n, c, h, w = arr.shape
    assert n == num_classes * cols, f"Attendu {num_classes * cols} images, reçu {n}"
    assert c == 3

    pad = 2
    left_margin = 148
    top_margin = 24 if header_text else 4

    canvas_w = left_margin + cols * (w + pad) + pad
    canvas_h = top_margin + num_classes * (h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    if header_text:
        draw.text((8, 6), header_text, fill=(235, 235, 240))

    for row_idx in range(num_classes):
        y0 = top_margin + pad + row_idx * (h + pad)
        cls_label = f"{row_idx}: {CLASS_NAMES[row_idx]}" if row_idx < len(CLASS_NAMES) else f"class_{row_idx}"
        draw.text((8, y0 + h // 2 - 6), cls_label, fill=(230, 230, 235))
        for col_idx in range(cols):
            img_idx = row_idx * cols + col_idx
            tile = arr[img_idx].transpose(1, 2, 0)
            x0 = left_margin + pad + col_idx * (w + pad)
            canvas.paste(Image.fromarray(tile, mode="RGB"), (x0, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _make_loss_instance(
    *,
    stylegan_loss_cls: type,
    device: torch.device,
    G_mapping: torch.nn.Module,
    G_synthesis: torch.nn.Module,
    D: torch.nn.Module,
    augment_pipe: torch.nn.Module | None,
    r1_gamma: float,
    pl_weight: float,
    aux_classifier: torch.nn.Module | None = None,
    aux_cls_weight: float = 0.0,
    aux_norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    aux_norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
):
    """Instancie StyleGAN2Loss (Modèle A) ou une sous-classe avec cohérence auxiliaire (Modèle B)."""
    if aux_classifier is None or aux_cls_weight <= 0.0:
        return stylegan_loss_cls(
            device=device,
            G_mapping=G_mapping,
            G_synthesis=G_synthesis,
            D=D,
            augment_pipe=augment_pipe,
            r1_gamma=r1_gamma,
            pl_weight=pl_weight,
        )

    from torch_utils import training_stats  # type: ignore[import-not-found]

    class AuxiliaryStyleGAN2Loss(stylegan_loss_cls):
        def __init__(self) -> None:
            super().__init__(
                device=device,
                G_mapping=G_mapping,
                G_synthesis=G_synthesis,
                D=D,
                augment_pipe=augment_pipe,
                r1_gamma=r1_gamma,
                pl_weight=pl_weight,
            )
            self.aux_classifier = aux_classifier.eval().requires_grad_(False).to(device)
            self.aux_cls_weight = float(aux_cls_weight)
            self.aux_scale = 1.0
            self.aux_mean = torch.tensor(aux_norm_mean, device=device).view(1, 3, 1, 1)
            self.aux_std = torch.tensor(aux_norm_std, device=device).view(1, 3, 1, 1)

        def accumulate_gradients(self, phase, real_img, real_c, gen_z, gen_c, sync, gain):
            if phase not in ("Gmain", "Gboth"):
                return super().accumulate_gradients(phase, real_img, real_c, gen_z, gen_c, sync, gain)

            do_Gpl = (phase == "Gboth") and (self.pl_weight != 0)
            with torch.autograd.profiler.record_function("Gmain_forward"):
                gen_img, _gen_ws = self.run_G(gen_z, gen_c, sync=(sync and not do_Gpl))
                gen_logits = self.run_D(gen_img, gen_c, sync=False)
                training_stats.report("Loss/scores/fake", gen_logits)
                training_stats.report("Loss/signs/fake", gen_logits.sign())
                loss_Gmain = F.softplus(-gen_logits)
                training_stats.report("Loss/G/loss", loss_Gmain)

                # Perte légère de cohérence de classe (Modèle B) via classifieur auxiliaire gelé
                imgs_01 = ((gen_img.to(torch.float32) + 1.0) * 0.5).clamp(0.0, 1.0)
                imgs_norm = (imgs_01 - self.aux_mean) / self.aux_std
                aux_logits = self.aux_classifier(imgs_norm)
                targets = gen_c.argmax(dim=1)
                loss_aux = F.cross_entropy(aux_logits, targets, reduction="none")
                aux_acc = (aux_logits.argmax(dim=1) == targets).to(torch.float32)
                training_stats.report("Loss/G/aux_cls", loss_aux)
                training_stats.report("Loss/G/aux_acc", aux_acc)

                eff_weight = self.aux_cls_weight * self.aux_scale
                total_loss = loss_Gmain + eff_weight * loss_aux

            with torch.autograd.profiler.record_function("Gmain_backward"):
                total_loss.mean().mul(gain).backward()

            if do_Gpl:
                return super().accumulate_gradients("Greg", real_img, real_c, gen_z, gen_c, sync, gain)

    return AuxiliaryStyleGAN2Loss()


def _save_official_snapshot_pkl(
    pkl_path: Path,
    *,
    G: torch.nn.Module,
    D: torch.nn.Module,
    G_ema: torch.nn.Module,
    augment_pipe: torch.nn.Module | None,
    training_set_kwargs: dict[str, Any],
) -> None:
    snapshot_data: dict[str, Any] = {"training_set_kwargs": dict(training_set_kwargs)}
    for name, module in [("G", G), ("D", D), ("G_ema", G_ema), ("augment_pipe", augment_pipe)]:
        if module is not None:
            snapshot_data[name] = copy.deepcopy(module).eval().requires_grad_(False).cpu()
        else:
            snapshot_data[name] = None
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pkl_path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(snapshot_data, f)
    tmp_path.replace(pkl_path)


def _save_training_state_pt(
    state_path: Path,
    *,
    G: torch.nn.Module,
    D: torch.nn.Module,
    G_ema: torch.nn.Module,
    G_opt: torch.optim.Optimizer,
    D_opt: torch.optim.Optimizer,
    augment_pipe: torch.nn.Module | None,
    loss_obj: Any,
    cur_nimg: int,
    cur_tick: int,
    batch_idx: int,
    grid_z: torch.Tensor,
    best_val_kid: float | None,
    best_kimg: int | None,
    val_kid_history: list[dict[str, Any]],
    stagnation_count: int,
    cfg: StyleGANTrainConfig,
) -> None:
    payload = {
        "G_state_dict": G.state_dict(),
        "D_state_dict": D.state_dict(),
        "G_ema_state_dict": G_ema.state_dict(),
        "G_opt_state_dict": G_opt.state_dict(),
        "D_opt_state_dict": D_opt.state_dict(),
        "augment_p": float(augment_pipe.p.item()) if augment_pipe is not None else 0.0,
        "pl_mean": float(loss_obj.pl_mean.item()) if hasattr(loss_obj, "pl_mean") else 0.0,
        "cur_nimg": int(cur_nimg),
        "cur_tick": int(cur_tick),
        "batch_idx": int(batch_idx),
        "grid_z": grid_z.detach().cpu(),
        "best_val_kid": best_val_kid,
        "best_kimg": best_kimg,
        "val_kid_history": val_kid_history,
        "stagnation_count": int(stagnation_count),
        "config": asdict(cfg),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(state_path)


def _prune_old_states(ckpt_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    states = sorted(ckpt_dir.glob("training-state-*.pt"))
    if len(states) > keep_last:
        for old_p in states[:-keep_last]:
            try:
                old_p.unlink()
            except OSError:
                pass


class _InfiniteSampler(torch.utils.data.Sampler[int]):
    """Échantillonneur infini compatible PyTorch 2.14+ (évite Sampler.__init__(dataset) amont)."""

    def __init__(self, dataset_len: int, seed: int = 0) -> None:
        super().__init__()
        self.dataset_len = int(dataset_len)
        self.seed = int(seed)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        while True:
            order = rng.permutation(self.dataset_len)
            for idx in order:
                yield int(idx)


def run_stylegan2ada_training(
    cfg: StyleGANTrainConfig,
    *,
    aux_classifier: torch.nn.Module | None = None,
    aux_norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    aux_norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> dict[str, Any]:
    """Exécute la boucle complète d'entraînement StyleGAN2-ADA (Modèle A ou Modèle B)."""
    # 1. Validation stricte no-pretrained avant tout chargement
    resume_path = validate_no_external_pretrained(cfg.resume_state)

    if not torch.cuda.is_available():
        raise RuntimeError("Aucun GPU CUDA détecté : l'entraînement StyleGAN2-ADA requiert un GPU.")

    # 2. Garde-fou CUDA obligatoire (D07)
    ops_report = ensure_native_ops(
        config_path=cfg.native_ops_config,
        allow_reference_fallback=cfg.allow_reference_fallback,
        logger=LOGGER,
    )
    LOGGER.info(
        "Ops StyleGAN2-ADA actives : mode=%s (fallback=%s)",
        ops_report["mode"],
        ops_report["fallback"],
    )

    # Import depuis le sous-module officiel (ajouté au sys.path par ensure_native_ops)
    import dnnlib  # type: ignore[import-not-found]
    from torch_utils import misc, training_stats  # type: ignore[import-not-found]
    from torch_utils.ops import conv2d_gradfix, grid_sample_gradfix  # type: ignore[import-not-found]
    from training.augment import AugmentPipe  # type: ignore[import-not-found]
    from training.dataset import ImageFolderDataset  # type: ignore[import-not-found]
    from training.loss import StyleGAN2Loss  # type: ignore[import-not-found]
    from training.networks import Discriminator, Generator  # type: ignore[import-not-found]

    run_dir = Path(cfg.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    grids_dir = run_dir / "grids"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)

    # Configuration déterministe GPU
    device = torch.device("cuda", 0)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    # gradfix n'est supporté que sur PyTorch 1.7-1.9 ; sur PyTorch 2.x, les ops natives
    # gèrent déjà les gradients d'ordre 2 sans émettre de UserWarning à chaque conv2d.
    use_legacy_gradfix = any(torch.__version__.startswith(v) for v in ("1.7.", "1.8.", "1.9."))
    conv2d_gradfix.enabled = use_legacy_gradfix
    grid_sample_gradfix.enabled = use_legacy_gradfix
    training_stats.init_multiprocessing(rank=0, sync_device=None)

    # 3. Chargement du dataset train_reduced (strictement)
    train_data_dir = Path(cfg.train_data_dir)
    training_set_kwargs = dict(
        class_name="training.dataset.ImageFolderDataset",
        path=str(train_data_dir),
        use_labels=True,
        max_size=None,
        xflip=cfg.mirror,
    )
    training_set = ImageFolderDataset(
        path=str(train_data_dir),
        use_labels=True,
        max_size=None,
        xflip=cfg.mirror,
    )
    if training_set.resolution != DEFAULT_RESOLUTION:
        raise ValueError(
            f"Résolution inattendue : {training_set.resolution} (attendu {DEFAULT_RESOLUTION})"
        )
    if not training_set.has_labels or training_set.label_dim != len(CLASS_NAMES):
        raise ValueError(
            f"Conditionnement invalide : has_labels={training_set.has_labels}, "
            f"label_dim={training_set.label_dim} (attendu c_dim={len(CLASS_NAMES)})"
        )
    training_set_kwargs["resolution"] = training_set.resolution
    training_set_kwargs["max_size"] = len(training_set) // (2 if cfg.mirror else 1)

    sampler = _InfiniteSampler(dataset_len=len(training_set), seed=cfg.seed)
    data_loader = torch.utils.data.DataLoader(
        dataset=training_set,
        sampler=sampler,
        batch_size=cfg.batch_size,
        pin_memory=True,
        num_workers=cfg.num_workers,
    )
    data_iter = iter(data_loader)

    # 4. Construction des réseaux depuis zéro (cfg='auto' pour 64x64, 1 GPU)
    res = training_set.resolution
    c_dim = training_set.label_dim
    channel_base = int(cfg.fmaps * 32768)
    r1_gamma = (
        float(cfg.r1_gamma)
        if cfg.r1_gamma is not None
        else float(0.0002 * (res**2) / cfg.batch_size)
    )
    num_fp16_res = 0 if cfg.fp32 else 4
    conv_clamp = None if cfg.fp32 else 256

    G = Generator(
        z_dim=512,
        c_dim=c_dim,
        w_dim=512,
        img_resolution=res,
        img_channels=training_set.num_channels,
        mapping_kwargs=dnnlib.EasyDict(num_layers=cfg.mapping_layers),
        synthesis_kwargs=dnnlib.EasyDict(
            channel_base=channel_base,
            channel_max=512,
            num_fp16_res=num_fp16_res,
            conv_clamp=conv_clamp,
        ),
    ).train().requires_grad_(False).to(device)

    D = Discriminator(
        c_dim=c_dim,
        img_resolution=res,
        img_channels=training_set.num_channels,
        channel_base=channel_base,
        channel_max=512,
        num_fp16_res=num_fp16_res,
        conv_clamp=conv_clamp,
        epilogue_kwargs=dnnlib.EasyDict(mbstd_group_size=min(cfg.batch_size, 4)),
    ).train().requires_grad_(False).to(device)

    G_ema = copy.deepcopy(G).eval()

    # 5. Augmentation ADA
    augment_pipe = None
    ada_stats = None
    if cfg.aug_mode != "noaug":
        if cfg.augpipe not in AUGPIPE_SPECS:
            raise ValueError(f"augpipe inconnu : {cfg.augpipe!r}")
        augment_pipe = AugmentPipe(**AUGPIPE_SPECS[cfg.augpipe]).train().requires_grad_(False).to(device)
        augment_pipe.p.copy_(torch.as_tensor(cfg.augment_p, dtype=torch.float32, device=device))
        if cfg.aug_mode == "ada":
            ada_stats = training_stats.Collector(regex="Loss/signs/real")

    # 6. Perte & optimiseurs (régularisation paresseuse G/4, D/16)
    loss_obj = _make_loss_instance(
        stylegan_loss_cls=StyleGAN2Loss,
        device=device,
        G_mapping=G.mapping,
        G_synthesis=G.synthesis,
        D=D,
        augment_pipe=augment_pipe,
        r1_gamma=r1_gamma,
        pl_weight=cfg.pl_weight,
        aux_classifier=aux_classifier,
        aux_cls_weight=cfg.aux_cls_weight,
        aux_norm_mean=aux_norm_mean,
        aux_norm_std=aux_norm_std,
    )

    G_reg_interval = 4
    D_reg_interval = 16

    def _build_lazy_adam(params, lr: float, reg_interval: int) -> torch.optim.Adam:
        mb_ratio = reg_interval / (reg_interval + 1)
        return torch.optim.Adam(
            params,
            lr=lr * mb_ratio,
            betas=(0.0**mb_ratio, 0.99**mb_ratio),
            eps=1e-8,
        )

    G_opt = _build_lazy_adam(G.parameters(), cfg.lr, G_reg_interval)
    D_opt = _build_lazy_adam(D.parameters(), cfg.lr, D_reg_interval)

    phases = [
        dnnlib.EasyDict(name="Gmain", module=G, opt=G_opt, interval=1),
        dnnlib.EasyDict(name="Greg", module=G, opt=G_opt, interval=G_reg_interval),
        dnnlib.EasyDict(name="Dmain", module=D, opt=D_opt, interval=1),
        dnnlib.EasyDict(name="Dreg", module=D, opt=D_opt, interval=D_reg_interval),
    ]

    # 7. Grille conditionnelle fixe (5 classes × grid_cols)
    rng_grid = np.random.default_rng(cfg.sample_seed)
    grid_z_cpu = torch.from_numpy(
        rng_grid.standard_normal((c_dim * cfg.grid_cols, G.z_dim)).astype(np.float32)
    )
    grid_labels_np = np.repeat(np.arange(c_dim, dtype=np.int64), cfg.grid_cols)
    grid_c_onehot = np.zeros((c_dim * cfg.grid_cols, c_dim), dtype=np.float32)
    grid_c_onehot[np.arange(c_dim * cfg.grid_cols), grid_labels_np] = 1.0
    grid_c_dev = torch.from_numpy(grid_c_onehot).to(device)

    # Planche d'exemples réels de référence (8 par classe)
    if not (grids_dir / "reals.png").is_file():
        real_by_cls: dict[int, list[np.ndarray]] = {i: [] for i in range(c_dim)}
        base_n = len(training_set) // (2 if cfg.mirror else 1)
        for idx in range(base_n):
            img_chw, lbl_oh = training_set[idx]
            cls_i = int(np.argmax(lbl_oh))
            if len(real_by_cls[cls_i]) < cfg.grid_cols:
                real_by_cls[cls_i].append(img_chw)
            if all(len(v) >= cfg.grid_cols for v in real_by_cls.values()):
                break
        real_grid = np.stack([im for i in range(c_dim) for im in real_by_cls[i]], axis=0)
        save_labeled_class_grid(
            real_grid,
            grids_dir / "reals.png",
            num_classes=c_dim,
            cols=cfg.grid_cols,
            drange=(0.0, 255.0),
            header_text="Real training samples (train_reduced.csv - 5 classes x 8)",
        )

    # 8. Reprise éventuelle depuis un checkpoint local training-state-*.pt
    cur_nimg = 0
    cur_tick = 0
    batch_idx = 0
    best_val_kid: float | None = None
    best_kimg: int | None = None
    val_kid_history: list[dict[str, Any]] = []
    stagnation_count = 0

    if resume_path is not None:
        LOGGER.info("Reprise depuis l'état local : %s", resume_path)
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        G.load_state_dict(state["G_state_dict"])
        D.load_state_dict(state["D_state_dict"])
        G_ema.load_state_dict(state["G_ema_state_dict"])
        G_opt.load_state_dict(state["G_opt_state_dict"])
        D_opt.load_state_dict(state["D_opt_state_dict"])
        if augment_pipe is not None and "augment_p" in state:
            augment_pipe.p.copy_(torch.as_tensor(float(state["augment_p"]), device=device))
        if hasattr(loss_obj, "pl_mean") and "pl_mean" in state:
            loss_obj.pl_mean.copy_(torch.as_tensor(float(state["pl_mean"]), device=device))
        cur_nimg = int(state["cur_nimg"])
        cur_tick = int(state["cur_tick"])
        batch_idx = int(state["batch_idx"])
        if "grid_z" in state:
            grid_z_cpu = state["grid_z"].cpu()
        best_val_kid = state.get("best_val_kid")
        best_kimg = state.get("best_kimg")
        val_kid_history = list(state.get("val_kid_history") or [])
        stagnation_count = int(state.get("stagnation_count", 0))
        if state.get("rng_torch") is not None:
            torch.set_rng_state(state["rng_torch"])
        if state.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["rng_cuda"])
        if state.get("rng_numpy") is not None:
            np.random.set_state(state["rng_numpy"])
        LOGGER.info(
            "État restauré : cur_nimg=%d (%.1f kimg), cur_tick=%d, augment_p=%.3f, best_val_kid=%s",
            cur_nimg,
            cur_nimg / 1000.0,
            cur_tick,
            float(augment_pipe.p.item()) if augment_pipe is not None else 0.0,
            f"{best_val_kid:.5f}" if best_val_kid is not None else "None",
        )

    grid_z_dev = grid_z_cpu.to(device)

    # 9. Évaluateur de validation sur val.csv uniquement
    val_evaluator: ValidationEvaluator | None = None
    if cfg.eval_val_metrics and cfg.val_data_dir is not None:
        val_dir = Path(cfg.val_data_dir)
        if val_dir.is_dir():
            LOGGER.info("Initialisation de l'évaluateur KID/FID sur val (%s)...", val_dir)
            val_evaluator = ValidationEvaluator(
                val_dataset_dir=val_dir,
                train_dataset_dir=train_data_dir,
                device=device,
                num_gen_per_class=cfg.eval_gen_per_class,
                seed=cfg.sample_seed,
            )

    # Sauvegarde de la configuration effective du run
    run_meta = {
        "config": asdict(cfg),
        "resolved": {
            "r1_gamma": r1_gamma,
            "channel_base": channel_base,
            "c_dim": c_dim,
            "resolution": res,
            "train_images_base": training_set_kwargs["max_size"],
            "ops_mode": ops_report["mode"],
            "ops_fallback": ops_report["fallback"],
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "model_variant": "B_aux_cls" if (aux_classifier is not None and cfg.aux_cls_weight > 0) else "A_baseline",
        },
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Journaux JSONL + TensorBoard
    stats_collector = training_stats.Collector(regex=".*")
    stats_jsonl = (run_dir / "stats.jsonl").open("a", encoding="utf-8")
    val_jsonl = (run_dir / "val_metrics.jsonl").open("a", encoding="utf-8")
    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    except Exception as exc:
        LOGGER.warning("TensorBoard indisponible (%s), poursuite avec JSONL uniquement.", exc)

    def _export_grid(kimg_int: int, ada_p_val: float) -> None:
        G_ema.eval()
        with torch.no_grad():
            imgs = G_ema(z=grid_z_dev, c=grid_c_dev, truncation_psi=1.0, noise_mode="const").cpu().numpy()
        save_labeled_class_grid(
            imgs,
            grids_dir / f"fakes_{kimg_int:06d}.png",
            num_classes=c_dim,
            cols=cfg.grid_cols,
            drange=(-1.0, 1.0),
            header_text=f"kimg={kimg_int} | ADA p={ada_p_val:.3f} | mode={ops_report['mode']}",
        )

    if cur_nimg == 0 and not (grids_dir / "fakes_000000.png").is_file():
        _export_grid(0, float(augment_pipe.p.item()) if augment_pipe is not None else 0.0)

    # Préparation de la boucle
    start_time = time.time()
    tick_start_nimg = cur_nimg
    tick_start_time = start_time
    next_snapshot_nimg = ((cur_nimg // (cfg.snapshot_kimg * 1000)) + 1) * (cfg.snapshot_kimg * 1000)
    total_nimg = cfg.total_kimg * 1000

    LOGGER.info(
        "Démarrage entraînement : %d -> %d kimg | batch=%d | snapshot=%d kimg | ADA=%s (kimg=%d, target=%.2f) | r1_gamma=%.4f",
        cur_nimg // 1000,
        cfg.total_kimg,
        cfg.batch_size,
        cfg.snapshot_kimg,
        cfg.aug_mode,
        cfg.ada_kimg,
        cfg.ada_target,
        r1_gamma,
    )

    stop_reason = "completed"
    torch.cuda.reset_peak_memory_stats(device)
    try:
        while cur_nimg < total_nimg:
            # Mise à jour éventuelle du warmup de la perte auxiliaire (Modèle B)
            if hasattr(loss_obj, "aux_scale"):
                if cfg.aux_warmup_kimg > 0:
                    loss_obj.aux_scale = min(1.0, (cur_nimg / 1000.0) / cfg.aux_warmup_kimg)
                else:
                    loss_obj.aux_scale = 1.0

            # Chargement du batch réel + latents/labels conditionnels
            phase_real_img, phase_real_c = next(data_iter)
            real_img = phase_real_img.to(device, non_blocking=True).to(torch.float32) / 127.5 - 1.0
            real_c = phase_real_c.to(device, non_blocking=True)

            all_gen_z = torch.randn([len(phases), cfg.batch_size, G.z_dim], device=device)
            # Échantillonnage équilibré uniforme des 5 classes pour G
            gen_lbl_idx = np.random.randint(0, c_dim, size=(len(phases), cfg.batch_size))
            all_gen_c_np = np.zeros((len(phases), cfg.batch_size, c_dim), dtype=np.float32)
            for p_i in range(len(phases)):
                all_gen_c_np[p_i, np.arange(cfg.batch_size), gen_lbl_idx[p_i]] = 1.0
            all_gen_c = torch.from_numpy(all_gen_c_np).to(device, non_blocking=True)

            # Exécution des phases Gmain, Greg, Dmain, Dreg
            for p_i, phase in enumerate(phases):
                if batch_idx % phase.interval != 0:
                    continue
                phase.opt.zero_grad(set_to_none=True)
                phase.module.requires_grad_(True)
                loss_obj.accumulate_gradients(
                    phase=phase.name,
                    real_img=real_img,
                    real_c=real_c,
                    gen_z=all_gen_z[p_i],
                    gen_c=all_gen_c[p_i],
                    sync=True,
                    gain=phase.interval,
                )
                phase.module.requires_grad_(False)
                for param in phase.module.parameters():
                    if param.grad is not None:
                        misc.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
                phase.opt.step()

            # Mise à jour EMA de G
            cur_nimg += cfg.batch_size
            batch_idx += 1

            ema_nimg = cfg.ema_kimg * 1000.0
            if cfg.ema_rampup is not None:
                ema_nimg = min(ema_nimg, cur_nimg * cfg.ema_rampup)
            ema_beta = 0.5 ** (cfg.batch_size / max(ema_nimg, 1e-8))
            with torch.no_grad():
                for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                    p_ema.copy_(p.lerp(p_ema, ema_beta))
                for b_ema, b in zip(G_ema.buffers(), G.buffers()):
                    b_ema.copy_(b)

            # Heuristique ADA
            if ada_stats is not None and (batch_idx % cfg.ada_interval == 0):
                ada_stats.update()
                rt = float(ada_stats["Loss/signs/real"])
                adjust = np.sign(rt - cfg.ada_target) * (cfg.batch_size * cfg.ada_interval) / (cfg.ada_kimg * 1000.0)
                new_p = max(0.0, min(0.95, float(augment_pipe.p.item()) + float(adjust)))
                augment_pipe.p.copy_(torch.as_tensor(new_p, dtype=torch.float32, device=device))

            done = cur_nimg >= total_nimg
            need_tick = done or (cur_nimg >= tick_start_nimg + cfg.kimg_per_tick * 1000)
            if not need_tick:
                continue

            # Maintenance de tick
            cur_tick += 1
            tick_end_time = time.time()
            tick_sec = max(tick_end_time - tick_start_time, 1e-6)
            tick_nimg = max(cur_nimg - tick_start_nimg, 1)
            sec_per_kimg = tick_sec / tick_nimg * 1000.0
            kimg_per_hour = 3600.0 / sec_per_kimg
            peak_gpu_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            torch.cuda.reset_peak_memory_stats(device)
            cpu_mem_gb = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
            ada_p = float(augment_pipe.p.item()) if augment_pipe is not None else 0.0

            stats_collector.update()
            stats_dict = stats_collector.as_dict()
            loss_g = float(stats_dict.get("Loss/G/loss", {}).get("mean", float("nan")))
            loss_d = float(stats_dict.get("Loss/D/loss", {}).get("mean", float("nan")))
            signs_real = float(stats_dict.get("Loss/signs/real", {}).get("mean", float("nan")))

            tick_record = {
                "timestamp": tick_end_time,
                "tick": cur_tick,
                "kimg": round(cur_nimg / 1000.0, 3),
                "total_sec": round(tick_end_time - start_time, 2),
                "sec_per_kimg": round(sec_per_kimg, 2),
                "kimg_per_hour": round(kimg_per_hour, 2),
                "peak_gpu_gb": round(peak_gpu_gb, 3),
                "cpu_mem_gb": round(cpu_mem_gb, 3),
                "ada_p": round(ada_p, 4),
                "loss_g": loss_g,
                "loss_d": loss_d,
                "signs_real": signs_real,
            }
            if "Loss/G/aux_cls" in stats_dict:
                tick_record["loss_aux_cls"] = float(stats_dict["Loss/G/aux_cls"]["mean"])
                tick_record["aux_acc"] = float(stats_dict["Loss/G/aux_acc"]["mean"])

            stats_jsonl.write(json.dumps(tick_record) + "\n")
            stats_jsonl.flush()

            if tb_writer is not None:
                step = cur_nimg
                tb_writer.add_scalar("Train/loss_G", loss_g, step)
                tb_writer.add_scalar("Train/loss_D", loss_d, step)
                tb_writer.add_scalar("Train/signs_real", signs_real, step)
                tb_writer.add_scalar("Train/ada_p", ada_p, step)
                tb_writer.add_scalar("Perf/kimg_per_hour", kimg_per_hour, step)
                tb_writer.add_scalar("Perf/peak_gpu_gb", peak_gpu_gb, step)
                if "loss_aux_cls" in tick_record:
                    tb_writer.add_scalar("Train/loss_aux_cls", tick_record["loss_aux_cls"], step)
                    tb_writer.add_scalar("Train/aux_acc", tick_record["aux_acc"], step)

            aux_msg = (
                f" | aux_cls={tick_record['loss_aux_cls']:.3f} aux_acc={tick_record['aux_acc']:.2f}"
                if "loss_aux_cls" in tick_record
                else ""
            )
            print(
                f"tick {cur_tick:4d} | kimg {cur_nimg/1000.0:7.1f}/{cfg.total_kimg} | "
                f"{kimg_per_hour:5.1f} kimg/h | gpu {peak_gpu_gb:4.2f} GB | "
                f"p={ada_p:.3f} | r_t={signs_real:+.3f} | G={loss_g:.3f} D={loss_d:.3f}{aux_msg}",
                flush=True,
            )

            # Vérification divergence numérique
            if not (np.isfinite(loss_g) and np.isfinite(loss_d)):
                stop_reason = "nan_divergence"
                LOGGER.error("Divergence numérique détectée (G=%s, D=%s) à %.1f kimg.", loss_g, loss_d, cur_nimg / 1000.0)
                _save_training_state_pt(
                    ckpt_dir / "emergency-state.pt",
                    G=G, D=D, G_ema=G_ema, G_opt=G_opt, D_opt=D_opt,
                    augment_pipe=augment_pipe, loss_obj=loss_obj,
                    cur_nimg=cur_nimg, cur_tick=cur_tick, batch_idx=batch_idx,
                    grid_z=grid_z_cpu, best_val_kid=best_val_kid, best_kimg=best_kimg,
                    val_kid_history=val_kid_history, stagnation_count=stagnation_count, cfg=cfg,
                )
                break

            # Snapshot complet & évaluation validation tous les snapshot_kimg (ou fin)
            need_snapshot = done or (cur_nimg >= next_snapshot_nimg)
            if need_snapshot:
                kimg_int = cur_nimg // 1000
                _export_grid(kimg_int, ada_p)

                snap_pkl = ckpt_dir / f"network-snapshot-{kimg_int:06d}.pkl"
                _save_official_snapshot_pkl(
                    snap_pkl,
                    G=G,
                    D=D,
                    G_ema=G_ema,
                    augment_pipe=augment_pipe,
                    training_set_kwargs=training_set_kwargs,
                )

                val_res: dict[str, Any] | None = None
                if val_evaluator is not None:
                    val_res = val_evaluator.evaluate_generator(G_ema)
                    val_res["kimg"] = kimg_int
                    val_res["ada_p"] = round(ada_p, 4)
                    val_res["snapshot_pkl"] = snap_pkl.name
                    val_res["timestamp"] = time.time()

                    kid_val = float(val_res["val_kid_mean"])
                    val_kid_history.append(
                        {
                            "kimg": kimg_int,
                            "val_kid_mean": kid_val,
                            "val_fid": float(val_res["val_fid"]),
                            "nn_train_cos_dist_p05": float(val_res["nn_train_cos_dist_p05"]),
                            "intra_class_cos_dist_mean": float(val_res["intra_class_cos_dist_mean"]),
                            "ada_p": round(ada_p, 4),
                        }
                    )

                    is_best = best_val_kid is None or kid_val < best_val_kid
                    if is_best:
                        best_val_kid = kid_val
                        best_kimg = kimg_int
                        stagnation_count = 0
                        _save_official_snapshot_pkl(
                            ckpt_dir / "best-snapshot.pkl",
                            G=G,
                            D=D,
                            G_ema=G_ema,
                            augment_pipe=augment_pipe,
                            training_set_kwargs=training_set_kwargs,
                        )
                    else:
                        stagnation_count += 1

                    val_res["is_best"] = is_best
                    val_res["stagnation_count"] = stagnation_count
                    val_jsonl.write(json.dumps(val_res) + "\n")
                    val_jsonl.flush()

                    if tb_writer is not None:
                        tb_writer.add_scalar("Val/KID_mean", kid_val, cur_nimg)
                        tb_writer.add_scalar("Val/FID", float(val_res["val_fid"]), cur_nimg)
                        tb_writer.add_scalar("AntiMem/nn_train_cos_dist_mean", float(val_res["nn_train_cos_dist_mean"]), cur_nimg)
                        tb_writer.add_scalar("AntiMem/nn_train_cos_dist_p05", float(val_res["nn_train_cos_dist_p05"]), cur_nimg)
                        tb_writer.add_scalar("Diversity/intra_class_cos_dist_mean", float(val_res["intra_class_cos_dist_mean"]), cur_nimg)

                    best_tag = " *BEST*" if is_best else ""
                    print(
                        f"  [VAL @ {kimg_int} kimg] KID={kid_val:.5f}±{val_res['val_kid_std']:.5f} | "
                        f"FID={val_res['val_fid']:.2f} | NN_cos_p05={val_res['nn_train_cos_dist_p05']:.4f} | "
                        f"Div={val_res['intra_class_cos_dist_mean']:.4f} | stag={stagnation_count}{best_tag}",
                        flush=True,
                    )

                    if ada_p >= cfg.ada_saturation_threshold:
                        LOGGER.warning(
                            "ALERTE ADA : p=%.3f >= %.2f à %d kimg (surveiller la diversité).",
                            ada_p,
                            cfg.ada_saturation_threshold,
                            kimg_int,
                        )
                    if stagnation_count >= cfg.early_stop_patience:
                        LOGGER.warning(
                            "ALERTE STAGNATION : val_KID n'a pas progressé sur %d évaluations consécutives.",
                            stagnation_count,
                        )
                        if cfg.auto_early_stop:
                            stop_reason = "early_stop_val_kid"

                state_file = ckpt_dir / f"training-state-{kimg_int:06d}.pt"
                _save_training_state_pt(
                    state_file,
                    G=G, D=D, G_ema=G_ema, G_opt=G_opt, D_opt=D_opt,
                    augment_pipe=augment_pipe, loss_obj=loss_obj,
                    cur_nimg=cur_nimg, cur_tick=cur_tick, batch_idx=batch_idx,
                    grid_z=grid_z_cpu, best_val_kid=best_val_kid, best_kimg=best_kimg,
                    val_kid_history=val_kid_history, stagnation_count=stagnation_count, cfg=cfg,
                )
                _save_training_state_pt(
                    ckpt_dir / "latest-state.pt",
                    G=G, D=D, G_ema=G_ema, G_opt=G_opt, D_opt=D_opt,
                    augment_pipe=augment_pipe, loss_obj=loss_obj,
                    cur_nimg=cur_nimg, cur_tick=cur_tick, batch_idx=batch_idx,
                    grid_z=grid_z_cpu, best_val_kid=best_val_kid, best_kimg=best_kimg,
                    val_kid_history=val_kid_history, stagnation_count=stagnation_count, cfg=cfg,
                )
                _prune_old_states(ckpt_dir, cfg.keep_last_states)

                while next_snapshot_nimg <= cur_nimg:
                    next_snapshot_nimg += cfg.snapshot_kimg * 1000

                if stop_reason == "early_stop_val_kid":
                    break

            tick_start_nimg = cur_nimg
            tick_start_time = time.time()

    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        LOGGER.warning("Interruption manuelle : sauvegarde de checkpoints/interrupt-state.pt...")
        _save_training_state_pt(
            ckpt_dir / "interrupt-state.pt",
            G=G, D=D, G_ema=G_ema, G_opt=G_opt, D_opt=D_opt,
            augment_pipe=augment_pipe, loss_obj=loss_obj,
            cur_nimg=cur_nimg, cur_tick=cur_tick, batch_idx=batch_idx,
            grid_z=grid_z_cpu, best_val_kid=best_val_kid, best_kimg=best_kimg,
            val_kid_history=val_kid_history, stagnation_count=stagnation_count, cfg=cfg,
        )
    finally:
        stats_jsonl.close()
        val_jsonl.close()
        if tb_writer is not None:
            tb_writer.close()

    summary = {
        "run_dir": str(run_dir),
        "stop_reason": stop_reason,
        "final_kimg": round(cur_nimg / 1000.0, 3),
        "best_kimg": best_kimg,
        "best_val_kid": best_val_kid,
        "elapsed_sec": round(time.time() - start_time, 2),
        "ops_mode": ops_report["mode"],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    LOGGER.info("Fin d'entraînement : %s", summary)
    return summary
