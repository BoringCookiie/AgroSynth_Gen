"""Critères d'arrêt anticipé (D06/D07/D09), sur l'historique des évaluations val uniquement."""

from __future__ import annotations

import math


def check_early_stop(history: list[dict], cfg: dict, calibration_kimg: float) -> str | None:
    """Retourne le motif d'arrêt, ou None. ``history`` est trié par kimg croissant.

    1. ni le KID ni le FID n'ont amélioré leur minimum antérieur sur ``patience_evals`` évaluations ;
    2. valeur non finie ;
    3. saturation ADA sur ``patience_evals`` points et chute de diversité ;
    4. chute anormale de la distance au plus proche voisin dans train_reduced.
    Les critères 1, 3 et 4 ne s'appliquent qu'à partir de la fin de la calibration.
    """
    if not history:
        return None
    last = history[-1]
    if not all(math.isfinite(last[k]) for k in ("kid", "fid")):
        return "divergence numérique (KID/FID non fini)"
    if last["kimg"] < calibration_kimg:
        return None
    if last["nn_ratio_vs_val"] < cfg["nn_ratio_min"]:
        return f"chute de la distance au plus proche voisin (ratio {last['nn_ratio_vs_val']:.2f})"
    n = cfg["patience_evals"]
    if len(history) < n + 1:
        return None
    recent, before = history[-n:], history[:-n]
    if all(min(h[m] for h in recent) >= min(h[m] for h in before) for m in ("kid", "fid")):
        return f"KID et FID sans nouveau minimum sur {n} évaluations consécutives"
    best_div = max(h["diversity_ratio_vs_train"] for h in history)
    if all(h["ada_p"] >= cfg["ada_p_saturation"] for h in recent) and last["diversity_ratio_vs_train"] < (
        1 - cfg["diversity_drop"]
    ) * best_div:
        return "saturation ADA prolongée avec perte de diversité"
    return None
