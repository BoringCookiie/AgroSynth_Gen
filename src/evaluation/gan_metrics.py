"""Métriques du générateur : KID, FID, plus proche voisin (LPIPS), diversité, sonde de classe.

Les réseaux Inception-v3 et VGG16-LPIPS préentraînés servent UNIQUEMENT à mesurer (jamais à une
perte, ni à initialiser G ou D). Références réelles : ``val.csv`` (KID/FID) et ``train_reduced.csv``
(plus proche voisin, sonde). ``test.csv`` et PlantDoc ne sont jamais lus ici.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import scipy.linalg
import torch


def load_metric_net(path: Path, expected_sha256: str, device: torch.device) -> torch.nn.Module:
    """Charge un réseau de mesure TorchScript après contrôle de son empreinte."""
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Empreinte inattendue pour {path} : {actual}")
    return torch.jit.load(str(path), map_location=device).eval()


@torch.no_grad()
def inception_features(net, images_nchw_u8: torch.Tensor, batch: int = 25) -> np.ndarray:
    out = [net(b, return_features=True).float().cpu().numpy() for b in images_nchw_u8.split(batch)]
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def lpips_features(net, images_nchw_u8: torch.Tensor, batch: int = 25) -> torch.Tensor:
    """Vecteurs LPIPS (distance = somme des carrés des écarts), float16 sur CPU."""
    out = [
        net(b.float(), resize_images=False, return_lpips=True).half().cpu()
        for b in images_nchw_u8.split(batch)
    ]
    return torch.cat(out)


@torch.no_grad()
def pairwise_lpips(a: torch.Tensor, b: torch.Tensor, device: torch.device, chunk: int = 50) -> np.ndarray:
    """Matrice des distances LPIPS entre deux jeux de vecteurs."""
    out = np.empty((len(a), len(b)), dtype=np.float32)
    for j in range(0, len(b), chunk):
        bj = b[j:j + chunk].to(device).float()
        for i in range(0, len(a), chunk):
            ai = a[i:i + chunk].to(device).float()
            dist = torch.cdist(ai, bj, compute_mode="donot_use_mm_for_euclid_dist")
            out[i:i + chunk, j:j + chunk] = dist.square().cpu().numpy()
    return out


def fid(feat_real: np.ndarray, feat_gen: np.ndarray) -> float:
    mu_r, mu_g = feat_real.mean(0), feat_gen.mean(0)
    s_r, s_g = np.cov(feat_real, rowvar=False), np.cov(feat_gen, rowvar=False)
    # trace(sqrtm(Sr Sg)) via les valeurs propres du produit (réelles positives en théorie).
    ev = scipy.linalg.eigvals(s_r @ s_g)
    tr_sqrt = np.sqrt(np.maximum(ev.real, 0)).sum()
    return float(((mu_r - mu_g) ** 2).sum() + np.trace(s_r) + np.trace(s_g) - 2 * tr_sqrt)


def mmd2_unbiased(x: np.ndarray, y: np.ndarray) -> float:
    d = x.shape[1]
    kxx = (x @ x.T / d + 1) ** 3
    kyy = (y @ y.T / d + 1) ** 3
    kxy = (x @ y.T / d + 1) ** 3
    m, n = len(x), len(y)
    return float(
        (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
        + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
        - 2 * kxy.mean()
    )


def kid(
    feat_real: np.ndarray, feat_gen: np.ndarray, subsets: int = 100, subset_size: int = 200, seed: int = 42
) -> dict[str, float]:
    """KID sans biais sur l'ensemble complet, plus écart-type sur sous-échantillons."""
    full = mmd2_unbiased(feat_real, feat_gen)
    rng = np.random.RandomState(seed)
    m = min(subset_size, len(feat_real), len(feat_gen))
    vals = [
        mmd2_unbiased(
            feat_real[rng.choice(len(feat_real), m, replace=False)],
            feat_gen[rng.choice(len(feat_gen), m, replace=False)],
        )
        for _ in range(subsets)
    ]
    return {"kid": full, "kid_subset_std": float(np.std(vals))}


def mean_offdiag(dist: np.ndarray) -> float:
    n = len(dist)
    return float((dist.sum() - np.trace(dist)) / (n * (n - 1)))


def intra_class_diversity(feats: torch.Tensor, labels: np.ndarray, device: torch.device) -> list[float]:
    """Distance LPIPS moyenne intra-classe, pour chaque étiquette présente."""
    res = []
    for c in sorted(set(labels.tolist())):
        sub = feats[torch.from_numpy(np.where(labels == c)[0])]
        res.append(mean_offdiag(pairwise_lpips(sub, sub, device)))
    return res


class ClassProbe:
    """Sonde linéaire sur Inception, apprise sur train_reduced seul (diagnostic uniquement).

    Ce n'est PAS le classifieur d'évaluation applicative et elle n'intervient dans aucune perte."""

    def __init__(self, feats: np.ndarray, labels: np.ndarray) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=2000, random_state=42)
        )
        self.model.fit(feats, labels)

    def confusion(self, feats: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
        pred = self.model.predict(feats)
        cm = np.zeros((n, n), dtype=int)
        np.add.at(cm, (labels, pred), 1)
        return cm


class GanEvaluator:
    """Prépare les références réelles une fois, puis évalue G_ema à chaque jalon."""

    def __init__(
        self,
        *,
        train_imgs: np.ndarray,
        train_labels: np.ndarray,
        val_imgs: np.ndarray,
        val_labels: np.ndarray,
        nets_dir: Path,
        nets_sha256: dict[str, str],
        cfg: dict,
        n_classes: int,
        device: torch.device,
    ) -> None:
        self.cfg, self.device, self.n_classes = cfg, device, n_classes
        self.nets_dir, self.nets_sha256 = nets_dir, nets_sha256
        self.train_imgs, self.train_labels, self.val_labels = train_imgs, train_labels, val_labels
        inc, vgg = self._nets()
        tr, va = self._to_tensor(train_imgs), self._to_tensor(val_imgs)
        self.inc_train = inception_features(inc, tr)
        self.inc_val = inception_features(inc, va)
        self.lp_train = lpips_features(vgg, tr)
        lp_val = lpips_features(vgg, va)
        self.probe = ClassProbe(self.inc_train, train_labels)

        self.nn_val = pairwise_lpips(lp_val, self.lp_train, device).min(1)
        d_tr = pairwise_lpips(self.lp_train, self.lp_train, device)
        np.fill_diagonal(d_tr, np.inf)
        self.nn_train = d_tr.min(1)
        self.div_train = intra_class_diversity(self.lp_train, train_labels, device)
        cm = self.probe.confusion(self.inc_val, val_labels, n_classes)
        self.reference = {
            "real_train_vs_val": {
                **kid(self.inc_val, self.inc_train, cfg["kid_subsets"], cfg["kid_subset_size"]),
                "fid": fid(self.inc_val, self.inc_train),
            },
            "probe_val_accuracy": float(np.trace(cm) / cm.sum()),
            "probe_val_confusion": cm.tolist(),
            "nn_lpips_val_to_train_median": float(np.median(self.nn_val)),
            "nn_lpips_train_to_train_median": float(np.median(self.nn_train)),
            "nn_lpips_train_to_train_p01": float(np.percentile(self.nn_train, 1)),
            "diversity_train_per_class": self.div_train,
        }
        del inc, vgg
        torch.cuda.empty_cache()

    def _nets(self):
        return tuple(
            load_metric_net(self.nets_dir / name, self.nets_sha256[name], self.device)
            for name in ("inception-2015-12-05.pt", "vgg16.pt")
        )

    def _to_tensor(self, imgs_nhwc: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(imgs_nhwc.transpose(0, 3, 1, 2))).to(self.device)

    @torch.no_grad()
    def generate(self, G, per_class: int, seed: int) -> tuple[torch.Tensor, np.ndarray]:
        """Images uint8 NCHW équilibrées par classe, z indépendants et fixes pour une graine."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        labels = np.repeat(np.arange(self.n_classes), per_class)
        z = torch.randn([len(labels), G.z_dim], generator=gen)
        c = torch.eye(self.n_classes)[torch.from_numpy(labels)]
        out = []
        for zb, cb in zip(z.split(32), c.split(32)):
            img = G(zb.to(self.device), cb.to(self.device), noise_mode="const")
            out.append((img * 127.5 + 128).clamp(0, 255).to(torch.uint8))
        return torch.cat(out), labels

    def evaluate(self, G, seed: int = 42) -> dict:
        torch.cuda.empty_cache()
        imgs, labels = self.generate(G, self.cfg["gen_per_class"], seed)
        inc, vgg = self._nets()
        feats = inception_features(inc, imgs)
        res: dict = {
            **kid(self.inc_val, feats, self.cfg["kid_subsets"], self.cfg["kid_subset_size"]),
            "fid": fid(self.inc_val, feats),
        }
        res["kid_per_class"] = [
            mmd2_unbiased(self.inc_val[self.val_labels == c], feats[labels == c]) for c in range(self.n_classes)
        ]
        cm = self.probe.confusion(feats, labels, self.n_classes)
        res["probe_confusion"] = cm.tolist()
        res["probe_accuracy"] = float(np.trace(cm) / cm.sum())
        n = self.cfg["lpips_per_class"]
        idx = np.concatenate([np.where(labels == c)[0][:n] for c in range(self.n_classes)])
        lp = lpips_features(vgg, imgs[torch.from_numpy(idx).to(self.device)])
        nn_min = pairwise_lpips(lp, self.lp_train, self.device).min(1)
        res["nn_lpips_median"] = float(np.median(nn_min))
        res["nn_lpips_p05"] = float(np.percentile(nn_min, 5))
        res["nn_lpips_min"] = float(nn_min.min())
        res["nn_ratio_vs_val"] = res["nn_lpips_median"] / float(np.median(self.nn_val))
        res["diversity_per_class"] = intra_class_diversity(lp, labels[idx], self.device)
        res["diversity_ratio_vs_train"] = float(np.mean(res["diversity_per_class"]) / np.mean(self.div_train))
        del inc, vgg, imgs
        torch.cuda.empty_cache()
        return res
