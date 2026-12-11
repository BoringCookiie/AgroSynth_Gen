"""Évaluation de validation (KID, FID, diversité intra-classe, plus proche voisin) pour StyleGAN2-ADA.

Strictement réservé à l'évaluation sur ``val.csv`` (et contrôle anti-mémorisation sur
``train_reduced.csv``) pendant l'entraînement et la sélection de checkpoints.
Ne touche jamais à ``test.csv`` ni à ``plantdoc_external.csv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torchvision.models import Inception_V3_Weights, inception_v3

from src.data.stylegan_dataset import CLASS_NAMES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InceptionFeatureExtractor:
    """Extracteur Inception-v3 (pool3, 2048-d) pour KID, FID et distances perceptuelles.

    Reste sur CPU entre les évaluations afin de libérer toute la VRAM GPU pendant
    l'entraînement StyleGAN2-ADA.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
        model.fc = torch.nn.Identity()
        model.aux_logits = False
        model.AuxLogits = None
        model.eval().requires_grad_(False)
        self.model = model
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_from_tensor_01(self, imgs: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Extrait les features 2048-d depuis un tenseur float32 [N, 3, H, W] dans [0, 1]."""
        self.model.to(self.device)
        mean = self.mean.to(self.device)
        std = self.std.to(self.device)
        feats: list[np.ndarray] = []
        try:
            for start in range(0, imgs.shape[0], batch_size):
                batch = imgs[start : start + batch_size].to(self.device, dtype=torch.float32)
                batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
                batch = (batch - mean) / std
                out = self.model(batch)
                if isinstance(out, tuple):
                    out = out[0]
                feats.append(out.detach().cpu().numpy().astype(np.float64))
        finally:
            self.model.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return np.concatenate(feats, axis=0)

    def extract_from_image_dir(self, dataset_dir: Path, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """Charge toutes les PNG d'un dossier StyleGAN2-ADA + dataset.json et retourne (features, labels)."""
        import json

        ds_json = dataset_dir / "dataset.json"
        if not ds_json.is_file():
            raise FileNotFoundError(f"dataset.json introuvable dans {dataset_dir}")
        entries = json.loads(ds_json.read_text(encoding="utf-8"))["labels"]

        tensors: list[torch.Tensor] = []
        labels: list[int] = []
        for rel_path, cls_id in entries:
            img_path = dataset_dir / rel_path
            with Image.open(img_path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr.transpose(2, 0, 1)))
            labels.append(int(cls_id))

        all_imgs = torch.stack(tensors, dim=0)
        feats = self.extract_from_tensor_01(all_imgs, batch_size=batch_size)
        return feats, np.asarray(labels, dtype=np.int64)


def compute_fid(real_feats: np.ndarray, fake_feats: np.ndarray, eps: float = 1e-6) -> float:
    """Calcule le Fréchet Inception Distance entre deux matrices de features [N, D]."""
    mu1 = np.mean(real_feats, axis=0)
    mu2 = np.mean(fake_feats, axis=0)
    sigma1 = np.cov(real_feats, rowvar=False)
    sigma2 = np.cov(fake_feats, rowvar=False)

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))
    return max(fid, 0.0)


def compute_kid(
    real_feats: np.ndarray,
    fake_feats: np.ndarray,
    *,
    num_subsets: int = 50,
    max_subset_size: int = 100,
    seed: int = 42,
) -> tuple[float, float]:
    """Calcule le Kernel Inception Distance (MMD polynomial degré 3 non biaisé)."""
    n_real, dim = real_feats.shape
    n_fake = fake_feats.shape[0]
    m = min(max_subset_size, n_real, n_fake)
    if m < 2:
        raise ValueError(f"Trop peu d'échantillons pour KID : m={m}")

    rng = np.random.default_rng(seed)
    scores = np.empty(num_subsets, dtype=np.float64)
    for i in range(num_subsets):
        r = real_feats[rng.choice(n_real, m, replace=False)]
        f = fake_feats[rng.choice(n_fake, m, replace=False)]
        k_rr = (r @ r.T / dim + 1.0) ** 3
        k_ff = (f @ f.T / dim + 1.0) ** 3
        k_rf = (r @ f.T / dim + 1.0) ** 3
        t_rr = (np.sum(k_rr) - np.trace(k_rr)) / (m * (m - 1))
        t_ff = (np.sum(k_ff) - np.trace(k_ff)) / (m * (m - 1))
        t_rf = np.mean(k_rf)
        scores[i] = t_rr + t_ff - 2.0 * t_rf
    return float(np.mean(scores)), float(np.std(scores))


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def compute_nn_train_distances(
    fake_feats: np.ndarray,
    train_feats: np.ndarray,
) -> dict[str, float]:
    """Mesure la distance cosinus au plus proche voisin dans train_reduced (contrôle anti-mémorisation)."""
    f_norm = _l2_normalize(fake_feats)
    t_norm = _l2_normalize(train_feats)
    sim = f_norm @ t_norm.T  # [N_fake, N_train]
    max_sim = np.max(sim, axis=1)
    nn_dist = np.clip(1.0 - max_sim, 0.0, 2.0)
    return {
        "nn_train_cos_dist_mean": float(np.mean(nn_dist)),
        "nn_train_cos_dist_p05": float(np.percentile(nn_dist, 5)),
        "nn_train_cos_dist_min": float(np.min(nn_dist)),
    }


def compute_intra_class_diversity(
    fake_feats: np.ndarray,
    fake_labels: np.ndarray,
) -> dict[str, float]:
    """Mesure la distance cosinus moyenne intra-classe des images générées (contrôle mode collapse)."""
    f_norm = _l2_normalize(fake_feats)
    per_class: dict[str, float] = {}
    all_vals: list[float] = []
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        sub = f_norm[fake_labels == cls_id]
        if sub.shape[0] < 2:
            continue
        sim = sub @ sub.T
        n = sub.shape[0]
        mean_sim = (float(np.sum(sim)) - n) / (n * (n - 1))
        div = float(np.clip(1.0 - mean_sim, 0.0, 2.0))
        per_class[f"diversity_{cls_name}"] = div
        all_vals.append(div)

    result = {"intra_class_cos_dist_mean": float(np.mean(all_vals)) if all_vals else 0.0}
    result.update(per_class)
    return result


class ValidationEvaluator:
    """Évaluateur mis en cache pour suivre KID/FID (val.csv) et anti-mémorisation (train_reduced)."""

    def __init__(
        self,
        val_dataset_dir: Path,
        train_dataset_dir: Path,
        device: torch.device,
        *,
        num_gen_per_class: int = 100,
        truncation_psi: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.device = device
        self.num_gen_per_class = num_gen_per_class
        self.truncation_psi = truncation_psi
        self.seed = seed

        self.extractor = InceptionFeatureExtractor(device=device)
        self.val_feats, self.val_labels = self.extractor.extract_from_image_dir(val_dataset_dir)
        self.train_feats, self.train_labels = self.extractor.extract_from_image_dir(train_dataset_dir)

    @torch.no_grad()
    def evaluate_generator(self, G_ema: torch.nn.Module, batch_size: int = 64) -> dict[str, Any]:
        """Échantillonne ``num_gen_per_class`` images équilibrées par classe et calcule les métriques."""
        was_training = G_ema.training
        G_ema.eval()

        c_dim = int(G_ema.c_dim)
        z_dim = int(G_ema.z_dim)
        rng = np.random.default_rng(self.seed)

        total = self.num_gen_per_class * c_dim
        z_np = rng.standard_normal((total, z_dim)).astype(np.float32)
        labels_np = np.repeat(np.arange(c_dim, dtype=np.int64), self.num_gen_per_class)
        c_onehot = np.zeros((total, c_dim), dtype=np.float32)
        c_onehot[np.arange(total), labels_np] = 1.0

        fake_feats_list: list[np.ndarray] = []
        for start in range(0, total, batch_size):
            z_b = torch.from_numpy(z_np[start : start + batch_size]).to(self.device)
            c_b = torch.from_numpy(c_onehot[start : start + batch_size]).to(self.device)
            imgs = G_ema(z=z_b, c=c_b, truncation_psi=self.truncation_psi, noise_mode="const")
            imgs_01 = ((imgs.to(torch.float32) + 1.0) * 0.5).clamp(0.0, 1.0)
            feats_b = self.extractor.extract_from_tensor_01(imgs_01, batch_size=batch_size)
            fake_feats_list.append(feats_b)

        fake_feats = np.concatenate(fake_feats_list, axis=0)
        if was_training:
            G_ema.train()

        kid_mean, kid_std = compute_kid(self.val_feats, fake_feats, seed=self.seed)
        fid = compute_fid(self.val_feats, fake_feats)
        nn_stats = compute_nn_train_distances(fake_feats, self.train_feats)
        div_stats = compute_intra_class_diversity(fake_feats, labels_np)

        return {
            "num_val_real": int(self.val_feats.shape[0]),
            "num_gen": int(total),
            "val_kid_mean": kid_mean,
            "val_kid_std": kid_std,
            "val_fid": fid,
            **nn_stats,
            **div_stats,
        }
