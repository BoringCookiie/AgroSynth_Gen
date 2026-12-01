"""Déduplication par hachage perceptuel (pHash) et regroupement par composantes connexes.

Utilisé en Phase 2 (étapes 4, 5 et 8) pour :
- calculer ``imagehash.phash`` de chaque image ;
- détecter les paires à distance de Hamming ``d <= seuil`` ;
- regrouper les quasi-doublons par composantes connexes (Union-Find) afin de garantir
  qu'aucun groupe ne soit scindé entre train, validation et test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import imagehash
import numpy as np
from PIL import Image

# Table de popcount sur octets [0..255] pour un calcul vectorisé rapide de Hamming 64 bits
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UnionFind:
    """Structure Union-Find (disjoint-set) avec compression de chemin et union par rang."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def component_ids(self) -> list[int]:
        """Retourne un identifiant de composante contigu [0..K-1] déterministe par élément."""
        roots = [self.find(i) for i in range(len(self.parent))]
        mapping: dict[int, int] = {}
        ids: list[int] = []
        for r in roots:
            if r not in mapping:
                mapping[r] = len(mapping)
            ids.append(mapping[r])
        return ids


def image_to_phash_u64(image_path: Path | str) -> tuple[int, str]:
    """Calcule ``imagehash.phash`` (64 bits) et renvoie ``(entier_uint64, hex_str)``."""
    with Image.open(image_path) as im:
        ih = imagehash.phash(im.convert("RGB"))
    hex_str = str(ih)
    return int(hex_str, 16), hex_str


def find_hamming_pairs(
    hashes_u64: np.ndarray,
    max_dist: int,
    *,
    chunk_size: int = 256,
) -> list[tuple[int, int, int]]:
    """Trouve toutes les paires ``(i, j, dist)`` avec ``i < j`` et ``dist <= max_dist``."""
    hashes = np.asarray(hashes_u64, dtype=np.uint64)
    n = len(hashes)
    pairs: list[tuple[int, int, int]] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = hashes[start:end, None]  # (B, 1)
        rest = hashes[None, start:]      # (1, N - start)
        xor_vals = np.bitwise_xor(block, rest)
        xor_bytes = xor_vals.view(np.uint8).reshape(end - start, n - start, 8)
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=-1, dtype=np.uint8)

        # Conserver uniquement le triangle strictement supérieur (i < j)
        local_i, local_j = np.where(dists <= max_dist)
        for li, lj in zip(local_i.tolist(), local_j.tolist()):
            gi = start + li
            gj = start + lj
            if gi < gj:
                pairs.append((gi, gj, int(dists[li, lj])))

    return pairs


def find_cross_hamming_pairs(
    hashes_a: np.ndarray,
    hashes_b: np.ndarray,
    max_dist: int,
    *,
    chunk_size: int = 256,
) -> list[tuple[int, int, int]]:
    """Trouve toutes les paires inter-ensembles ``(i_a, j_b, dist)`` avec ``dist <= max_dist``."""
    a = np.asarray(hashes_a, dtype=np.uint64)
    b = np.asarray(hashes_b, dtype=np.uint64)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return []

    pairs: list[tuple[int, int, int]] = []
    for start in range(0, na, chunk_size):
        end = min(start + chunk_size, na)
        xor_vals = np.bitwise_xor(a[start:end, None], b[None, :])
        xor_bytes = xor_vals.view(np.uint8).reshape(end - start, nb, 8)
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=-1, dtype=np.uint8)
        li_arr, lj_arr = np.where(dists <= max_dist)
        for li, lj in zip(li_arr.tolist(), lj_arr.tolist()):
            pairs.append((start + li, lj, int(dists[li, lj])))
    return pairs


def group_by_threshold(
    n_items: int,
    pairs: Iterable[tuple[int, int, int]],
    threshold: int,
) -> list[int]:
    """Regroupe les indices ``0..n_items-1`` par composantes connexes pour ``dist <= threshold``."""
    uf = UnionFind(n_items)
    for i, j, d in pairs:
        if d <= threshold:
            uf.union(i, j)
    return uf.component_ids()
