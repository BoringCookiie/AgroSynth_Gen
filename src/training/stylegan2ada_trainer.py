"""Boucle d'entraînement StyleGAN2-ADA conditionnelle avec reprise complète (Modèle A, D10).

Réseaux, perte, ADA et échantillonneur proviennent du sous-module amont (jamais modifié). La boucle
reproduit ``training_loop.py`` et y ajoute : checkpoints complets et atomiques (G, D, G_ema, optimiseurs,
ADA, pl_mean, RNG), reprise exacte de la position dans les données, garde-fou ``ensure_native_ops``,
comptabilité du temps GPU, évaluation périodique sur val.csv et arrêt anticipé.
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image

from src.data.gan_dataset import CLASSES, load_split_images
from src.models.auxiliary_classifier import classification_consistency, file_sha256, load_frozen_auxiliary
from src.training.early_stop import check_early_stop
from src.utils.native_ops import ensure_native_ops

REPO_ROOT = Path(__file__).resolve().parents[2]
SG_DIR = REPO_ROOT / "src" / "models" / "stylegan2ada"

LOG = logging.getLogger("agrosynth.train")

EXIT_OK, EXIT_DIVERGED = 0, 3


class Diverged(RuntimeError):
    """Pertes ou poids non finis : ne pas relancer automatiquement."""


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg["data"]["classes"] != CLASSES:
        raise ValueError("Ordre des classes différent de l'encodage documenté.")
    if not cfg["data"]["train_split"].endswith("v2/train_reduced.csv") or not cfg["data"]["val_split"].endswith("v2/val.csv"):
        raise ValueError("Seuls v2/train_reduced.csv (entraînement) et v2/val.csv (évaluation) sont autorisés.")
    auxiliary = cfg.get("auxiliary")
    if auxiliary is not None:
        if not auxiliary.get("checkpoint") or not isinstance(auxiliary.get("lambda_cls"), (int, float)) or not math.isfinite(auxiliary["lambda_cls"]) or auxiliary["lambda_cls"] <= 0:
            raise ValueError("B exige un checkpoint auxiliaire et lambda_cls strictement positif et fini.")
    return cfg


def build_networks(cfg: dict, device: torch.device):
    """Construit G, D (initialisation aléatoire) depuis la configuration ; aucun poids externe."""
    if str(SG_DIR) not in sys.path:
        sys.path.insert(0, str(SG_DIR))
    from training.networks import Discriminator, Generator

    m, n = cfg["model"], len(CLASSES)
    common = dict(c_dim=n, img_resolution=cfg["data"]["resolution"], img_channels=3)
    syn = dict(channel_base=m["channel_base"], channel_max=m["channel_max"],
               num_fp16_res=m["num_fp16_res"], conv_clamp=m["conv_clamp"])
    G = Generator(z_dim=m["z_dim"], w_dim=m["w_dim"], mapping_kwargs=dict(num_layers=m["mapping_layers"]),
                  synthesis_kwargs=syn, **common).train().requires_grad_(False).to(device)
    D = Discriminator(block_kwargs={}, mapping_kwargs={}, epilogue_kwargs=dict(mbstd_group_size=m["mbstd_group_size"]),
                      **syn, **common).train().requires_grad_(False).to(device)
    return G, D


def make_optimizer(module, lr: float, beta2: float, eps: float, reg_interval: int):
    """Adam avec régularisation paresseuse (mb_ratio), comme en amont. betas=(0.0, ...) : floats requis par PyTorch 2.14."""
    r = reg_interval / (reg_interval + 1)
    return torch.optim.Adam(module.parameters(), lr=lr * r, betas=(0.0, beta2 ** r), eps=eps)


def disable_unsupported_gradfix() -> None:
    """Désactive les correctifs de gradient non supportés par PyTorch 2 (sans effet, évite les avertissements)."""
    from torch_utils.ops import conv2d_gradfix, grid_sample_gradfix

    conv2d_gradfix.enabled = False
    grid_sample_gradfix.enabled = False


def keep_awake() -> None:
    """Empêche la veille système (Windows) tant que le processus tourne."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def gpu_stats() -> dict[str, float]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,memory.used,utilization.gpu,clocks.gr",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True).stdout
        vals = [float(v) for v in out.strip().splitlines()[0].split(",")]
        return dict(zip(("gpu_power_w", "gpu_temp_c", "gpu_mem_used_mib", "gpu_util_pct", "gpu_clock_mhz"), vals))
    except Exception:
        return {}


class CyclicSampler:
    """Même séquence qu'``InfiniteSampler`` amont (1 GPU, fenêtre 0,5), avec avance rapide pour la reprise.

    Réimplémenté ici : le constructeur amont appelle ``Sampler.__init__(dataset)``, refusé par PyTorch 2.14.
    """

    def __init__(self, n: int, seed: int, skip: int = 0, window_size: float = 0.5) -> None:
        self._it = self._iterate(n, seed, window_size)
        for _ in range(skip):
            next(self._it)

    @staticmethod
    def _iterate(n: int, seed: int, window_size: float):
        order = np.arange(n)
        rnd = np.random.RandomState(seed)
        rnd.shuffle(order)
        window = int(np.rint(order.size * window_size))
        idx = 0
        while True:
            i = idx % order.size
            yield int(order[i])
            if window >= 2:
                j = (i - rnd.randint(window)) % order.size
                order[i], order[j] = order[j], order[i]
            idx += 1

    def next_batch(self, size: int) -> list[int]:
        return [next(self._it) for _ in range(size)]


class Trainer:
    def __init__(self, cfg: dict, run_dir: Path, *, allow_reference_fallback: bool, stop_kimg: float | None = None,
                 enable_eval: bool = True) -> None:
        self.cfg, self.run_dir = cfg, run_dir
        self.stop_kimg, self.enable_eval = stop_kimg, enable_eval
        info = ensure_native_ops(allow_reference_fallback=allow_reference_fallback, logger=LOG)
        self.ops_mode = info["mode"]
        if cfg["mode"] != self.ops_mode:
            raise RuntimeError(f"Mode d'ops obtenu ({self.ops_mode}) différent de la configuration ({cfg['mode']}).")
        self.device = torch.device("cuda", 0)
        t = cfg["training"]
        np.random.seed(t["seed"])
        torch.manual_seed(t["seed"])
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.G, self.D = build_networks(cfg, self.device)
        self.auxiliary = None
        self.auxiliary_sha256 = None
        if cfg.get("auxiliary") is not None:
            aux_path = Path(cfg["auxiliary"]["checkpoint"])
            if not aux_path.is_absolute():
                aux_path = REPO_ROOT / aux_path
            self.auxiliary = load_frozen_auxiliary(aux_path, self.device, expected_split=cfg["data"]["train_split"])
            self.auxiliary_sha256 = file_sha256(aux_path)
        disable_unsupported_gradfix()

        import copy

        from torch_utils import misc, training_stats
        from training.augment import AugmentPipe
        from training.loss import StyleGAN2Loss

        self._misc, self._stats = misc, training_stats
        self.G_ema = copy.deepcopy(self.G).eval()
        assert t["augpipe"] == "bgc"
        self.augment = AugmentPipe(xflip=1, rotate90=1, xint=1, scale=1, rotate=1, aniso=1, xfrac=1, brightness=1,
                                   contrast=1, lumaflip=1, hue=1, saturation=1).train().requires_grad_(False).to(self.device)
        self.augment.p.copy_(torch.as_tensor(0.0))
        self.loss = StyleGAN2Loss(device=self.device, G_mapping=self.G.mapping, G_synthesis=self.G.synthesis, D=self.D,
                                  augment_pipe=self.augment, r1_gamma=t["r1_gamma"], pl_weight=t["pl_weight"])
        self.opt_G = make_optimizer(self.G, t["lr"], t["beta2"], t["eps"], t["g_reg_interval"])
        self.opt_D = make_optimizer(self.D, t["lr"], t["beta2"], t["eps"], t["d_reg_interval"])
        self.phases = [("Gmain", self.G, self.opt_G, 1), ("Greg", self.G, self.opt_G, t["g_reg_interval"]),
                       ("Dmain", self.D, self.opt_D, 1), ("Dreg", self.D, self.opt_D, t["d_reg_interval"])]
        self.ada_stats = training_stats.Collector(regex="Loss/signs/real")
        self.collector = training_stats.Collector(regex=".*")

        imgs, labels, _ = load_split_images(REPO_ROOT / cfg["data"]["train_split"], cfg["data"]["resolution"])
        self.train_imgs_np, self.train_labels_np = imgs, labels
        self.train_imgs, self.train_onehot = self._load_training_tensors(imgs, labels)

        self.state: dict[str, Any] = dict(cur_nimg=0, batch_idx=0, train_seconds=0.0, eval_seconds=0.0, ckpt_seconds=0.0,
                                          sessions=0, history=[], best=None, stop_reason=None, lost_seconds=0.0)
        self._resumed = False

    def _load_training_tensors(self, imgs: np.ndarray, labels: np.ndarray):
        """Lit l'archive via ImageFolderDataset amont et la compare bit à bit au CSV figé."""
        from training.dataset import ImageFolderDataset

        ds = ImageFolderDataset(path=str(REPO_ROOT / self.cfg["data"]["train_zip"]), use_labels=True)
        assert ds.label_dim == len(CLASSES) and ds.resolution == self.cfg["data"]["resolution"] and len(ds) == len(imgs)
        xs, cs = zip(*[ds[i] for i in range(len(ds))])
        x, c = np.stack(xs), np.stack(cs)
        zip_keys = sorted((a.tobytes(), int(l.argmax())) for a, l in zip(x, c))
        csv_keys = sorted((a.transpose(2, 0, 1).tobytes(), int(l)) for a, l in zip(imgs, labels))
        if zip_keys != csv_keys:
            raise RuntimeError("L'archive d'entraînement ne correspond pas à train_reduced.csv.")
        return torch.from_numpy(x).to(self.device), torch.from_numpy(c).float().to(self.device)

    # ---------------------------------------------------------------- checkpoints

    def checkpoint_path(self, nimg: int) -> Path:
        return self.run_dir / "checkpoints" / f"ckpt-{nimg // 1000:06d}.pt"

    def save_checkpoint(self) -> Path:
        t0 = time.time()
        path = self.checkpoint_path(self.state["cur_nimg"])
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(
            config=self.cfg, state=self.state, G=self.G.state_dict(), D=self.D.state_dict(), G_ema=self.G_ema.state_dict(),
            opt_G=self.opt_G.state_dict(), opt_D=self.opt_D.state_dict(), augment=self.augment.state_dict(),
            pl_mean=self.loss.pl_mean.detach().cpu(),
            rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), numpy=np.random.get_state()),
        )
        if self.auxiliary_sha256 is not None:
            data["auxiliary_sha256"] = self.auxiliary_sha256
        tmp = path.with_suffix(".tmp")
        torch.save(data, tmp)
        os.replace(tmp, path)
        self.state["ckpt_seconds"] += time.time() - t0
        self._last_ckpt_time = time.time()
        LOG.info("Checkpoint : %s", path.name)
        return path

    def latest_checkpoint(self) -> Path | None:
        cks = sorted((self.run_dir / "checkpoints").glob("ckpt-*.pt"))
        return cks[-1] if cks else None

    def resume(self, path: Path) -> None:
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data["config"] != self.cfg:
            raise RuntimeError("La configuration a changé depuis le checkpoint : reprise refusée.")
        if self.auxiliary_sha256 is not None and data.get("auxiliary_sha256") != self.auxiliary_sha256:
            raise RuntimeError("Les poids de l'auxiliaire ont changé depuis le checkpoint B : reprise refusée.")
        for name in ("G", "D", "G_ema"):
            getattr(self, name).load_state_dict(data[name])
        self.opt_G.load_state_dict(data["opt_G"])
        self.opt_D.load_state_dict(data["opt_D"])
        self.augment.load_state_dict(data["augment"])
        self.loss.pl_mean.copy_(data["pl_mean"].to(self.device))
        self.state = data["state"]
        torch.set_rng_state(data["rng"]["torch"])
        torch.cuda.set_rng_state(data["rng"]["cuda"])
        np.random.set_state(data["rng"]["numpy"])
        self._resumed = True
        LOG.info("Reprise depuis %s (%.1f kimg)", path.name, self.state["cur_nimg"] / 1e3)

    # ---------------------------------------------------------------- grilles

    def _grid_latents(self):
        cols = self.cfg["sampling"]["grid_cols"]
        gen = torch.Generator(device="cpu").manual_seed(self.cfg["sampling"]["seed"])
        z = torch.randn([cols, self.G.z_dim], generator=gen)
        n = len(CLASSES)
        z_shared = z.repeat(n, 1)
        z_indep = torch.randn([n * cols, self.G.z_dim], generator=gen)
        c = torch.eye(n).repeat_interleave(cols, dim=0)
        return z_shared, z_indep, c, cols

    def save_grid(self, kimg_tag: int) -> None:
        """Grille conditionnelle : 5 classes (lignes) x 8, z partagé par colonne puis z indépendant."""
        z_shared, z_indep, c, cols = self._grid_latents()
        (self.run_dir / "grids").mkdir(parents=True, exist_ok=True)
        res = self.cfg["data"]["resolution"]
        for tag, z in (("shared", z_shared), ("indep", z_indep)):
            with torch.no_grad():
                img = torch.cat([self.G_ema(zb.to(self.device), cb.to(self.device), noise_mode="const").cpu()
                                 for zb, cb in zip(z.split(20), c.split(20))])
            arr = (img * 127.5 + 128).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
            grid = arr.reshape(len(CLASSES), cols, res, res, 3).transpose(0, 2, 1, 3, 4).reshape(len(CLASSES) * res, cols * res, 3)
            Image.fromarray(grid).save(self.run_dir / "grids" / f"grid-{tag}-{kimg_tag:06d}.png")

    # ---------------------------------------------------------------- boucle

    def _accumulate(self, phase, module, opt, interval, real, real_c, z, c):
        opt.zero_grad(set_to_none=True)
        module.requires_grad_(True)
        self.loss.accumulate_gradients(phase=phase, real_img=real, real_c=real_c, gen_z=z, gen_c=c, sync=True, gain=interval)
        if phase == "Gmain" and self.auxiliary is not None:
            cls_loss = classification_consistency(self.G, self.auxiliary, z, c, self.cfg["auxiliary"]["lambda_cls"])
            self._stats.report("Loss/G/cls", cls_loss.detach())
            cls_loss.backward()
        module.requires_grad_(False)
        for p in module.parameters():
            if p.grad is not None:
                self._misc.nan_to_num(p.grad, nan=0, posinf=1e5, neginf=-1e5, out=p.grad)
        opt.step()

    def train_step(self, sampler: CyclicSampler) -> None:
        t = self.cfg["training"]
        bs, st = t["batch_size"], self.state
        idx = torch.as_tensor(sampler.next_batch(bs), device=self.device)
        real = self.train_imgs[idx].float() / 127.5 - 1
        real_c = self.train_onehot[idx]
        all_z = torch.randn([4 * bs, self.G.z_dim], device=self.device).split(bs)
        rand_idx = torch.from_numpy(np.random.randint(len(self.train_onehot), size=4 * bs)).to(self.device)
        all_c = self.train_onehot[rand_idx].split(bs)
        for (name, module, opt, interval), z, c in zip(self.phases, all_z, all_c):
            if st["batch_idx"] % interval == 0:
                self._accumulate(name, module, opt, interval, real, real_c, z, c)
        ema_nimg = t["ema_kimg"] * 1000
        if t["ema_rampup"] is not None:
            ema_nimg = min(ema_nimg, st["cur_nimg"] * t["ema_rampup"])
        beta = 0.5 ** (bs / max(ema_nimg, 1e-8))
        with torch.no_grad():
            for pe, p in zip(self.G_ema.parameters(), self.G.parameters()):
                pe.copy_(p.lerp(pe, beta))
            for be, b in zip(self.G_ema.buffers(), self.G.buffers()):
                be.copy_(b)
        st["cur_nimg"] += bs
        st["batch_idx"] += 1
        if st["batch_idx"] % t["ada_interval"] == 0:
            self.ada_stats.update()
            adj = np.sign(self.ada_stats["Loss/signs/real"] - t["ada_target"]) * (bs * t["ada_interval"]) / (t["ada_kimg"] * 1000)
            self.augment.p.copy_((self.augment.p + adj).clamp(min=0))

    def _crossed(self, prev_nimg: int, step_kimg: float) -> bool:
        s = step_kimg * 1000
        return math.floor(self.state["cur_nimg"] / s) > math.floor(prev_nimg / s)

    def _write_jsonl(self, name: str, row: dict) -> None:
        with (self.run_dir / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def _truncate_logs(self) -> None:
        """À la reprise, supprime des journaux les lignes postérieures au checkpoint (elles seront rejouées)."""
        nimg = self.state["cur_nimg"]
        for name in ("stats.jsonl", "metrics.jsonl"):
            p = self.run_dir / name
            if not p.is_file():
                continue
            kept, lost = [], []
            for line in p.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                (kept if row["nimg"] <= nimg else lost).append(line)
            if lost:
                if name == "stats.jsonl":
                    self.state["lost_seconds"] += sum(json.loads(l)["tick_seconds"] for l in lost)
                with (self.run_dir / f"{name}.lost").open("a", encoding="utf-8") as f:
                    f.write("\n".join(lost) + "\n")
                p.write_text("".join(k + "\n" for k in kept), encoding="utf-8")

    def run_evaluation(self, evaluator, t0_eval: float | None = None) -> dict:
        t0 = time.time()
        rec = dict(kimg=self.state["cur_nimg"] / 1e3, nimg=self.state["cur_nimg"], ada_p=float(self.augment.p.cpu()),
                   **evaluator.evaluate(self.G_ema, self.cfg["sampling"]["seed"]))
        rec["eval_seconds"] = time.time() - t0
        self.state["eval_seconds"] += rec["eval_seconds"]
        self.state["history"].append(rec)
        best = self.state["best"]
        if best is None or (rec["kid"], rec["fid"]) < (best["kid"], best["fid"]):
            self.state["best"] = dict(kimg=rec["kimg"], nimg=rec["nimg"], kid=rec["kid"], fid=rec["fid"])
        self._write_jsonl("metrics.jsonl", rec)
        LOG.info("Éval %.1f kimg : KID=%.5f FID=%.2f sonde=%.3f NN/val=%.3f div=%.3f (%.0fs)", rec["kimg"], rec["kid"], rec["fid"],
                 rec["probe_accuracy"], rec["nn_ratio_vs_val"], rec["diversity_ratio_vs_train"], rec["eval_seconds"])
        return rec

    def run(self, evaluator=None) -> int:
        cfg, t, st = self.cfg, self.cfg["training"], self.state
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        st["sessions"] += 1
        from torch.utils.tensorboard import SummaryWriter

        tb = SummaryWriter(str(self.run_dir / "tb"))
        if self._resumed:
            self._truncate_logs()
            if st.get("finished"):
                LOG.info("Run déjà terminé (%s).", st["stop_reason"])
                return EXIT_OK
        else:
            self.save_grid(0)
            if evaluator is not None:
                (self.run_dir / "references.json").write_text(json.dumps(evaluator.reference, indent=2), encoding="utf-8")
        sampler = CyclicSampler(len(self.train_imgs), t["seed"], st["cur_nimg"])
        total = int(t["total_kimg"] * 1000)
        limit = min(total, int(self.stop_kimg * 1000)) if self.stop_kimg else total
        tick_batches = max(4, round(t["kimg_per_tick"] * 1000 / t["batch_size"] / 4) * 4)
        self._last_ckpt_time = time.time()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        LOG.info("Entraînement de %d à %d images (mode %s)", st["cur_nimg"], limit, self.ops_mode)

        while st["cur_nimg"] < limit:
            keep_awake()
            tick_start_nimg, t0 = st["cur_nimg"], time.time()
            for _ in range(tick_batches):
                self.train_step(sampler)
                if st["cur_nimg"] >= limit:
                    break
            torch.cuda.synchronize()
            tick_s = time.time() - t0
            st["train_seconds"] += tick_s
            self.collector.update()
            stats = {k: v["mean"] for k, v in self.collector.as_dict().items()}
            row = dict(nimg=st["cur_nimg"], kimg=st["cur_nimg"] / 1e3, tick_seconds=tick_s, train_seconds=st["train_seconds"],
                       sec_per_kimg=tick_s / ((st["cur_nimg"] - tick_start_nimg) / 1e3), augment_p=float(self.augment.p.cpu()),
                       peak_vram_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                       peak_vram_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30, timestamp=time.time(), **stats, **gpu_stats())
            torch.cuda.reset_peak_memory_stats()
            self._write_jsonl("stats.jsonl", row)
            for k, v in row.items():
                if isinstance(v, (int, float)) and k not in ("nimg", "kimg", "timestamp"):
                    tb.add_scalar(k, v, st["cur_nimg"] // 1000)
            LOG.info("kimg %.1f | %.1f s/kimg | p=%.3f | G=%.3f D=%.3f | %s°C", row["kimg"], row["sec_per_kimg"], row["augment_p"],
                     row.get("Loss/G/loss", float("nan")), row.get("Loss/D/loss", float("nan")), row.get("gpu_temp_c"))
            bad = [k for k in ("Loss/G/loss", "Loss/D/loss") if not math.isfinite(row.get(k, float("nan")))]
            if bad:
                st["stop_reason"] = f"divergence numérique : {bad}"
                raise Diverged(st["stop_reason"])

            done = st["cur_nimg"] >= limit
            at_eval = self._crossed(tick_start_nimg, t["eval_kimg"]) or (done and limit == total)
            timed = time.time() - self._last_ckpt_time > t["checkpoint_minutes"] * 60
            at_ckpt = done or timed or self._crossed(tick_start_nimg, t["checkpoint_kimg"])
            if at_ckpt:
                self.save_grid(st["cur_nimg"] // 1000)
            if at_eval and evaluator is not None and self.enable_eval:
                rec = self.run_evaluation(evaluator)
                for k in ("kid", "fid", "probe_accuracy", "nn_ratio_vs_val", "diversity_ratio_vs_train"):
                    tb.add_scalar(f"val/{k}", rec[k], st["cur_nimg"] // 1000)
                st["stop_reason"] = check_early_stop(st["history"], cfg["evaluation"]["early_stop"], t["calibration_kimg"])
                if st["stop_reason"] and not done:
                    LOG.warning("Arrêt anticipé : %s", st["stop_reason"])
            if done and limit == total and not st["stop_reason"]:
                st["stop_reason"] = "plafond total_kimg atteint"
            if (done and limit == total) or st["stop_reason"]:
                st["finished"] = True
            if at_ckpt or st.get("finished"):
                self.save_checkpoint()
                tb.flush()
            if st.get("finished"):
                break
        tb.close()
        LOG.info("Fin : %s", st["stop_reason"] or f"stop_kimg={self.stop_kimg}")
        return EXIT_OK
