# Phase 4 — Modèle B (StyleGAN2-ADA conditionnel + cohérence de classe) : bilan final

Branche `aya/agrosynth`, commit de base `00c5afb` (aucun commit ni push effectué). Run : `experiments/model_b_cls_seed42/`.

## 1. Protocole (identique à A sauf la perte auxiliaire)

| | Modèle A (phase 3) | Modèle B (phase 4) |
|---|---|---|
| Architecture / config | StyleGAN2-ADA cond., 64×64, batch 32 | identique (`configs/model_b.yaml` = `model_a.yaml` hors section auxiliaire) |
| Données | split v2 `train_reduced` (500 = 100/classe), sélection sur `val` (240) | identique, archive `gan_train_reduced_64_v2.zip` sha `9796f298…` identique |
| Budget | 2 000 kimg | 2 000 kimg (atteint, pas d'arrêt anticipé) |
| Perte en plus | — | `0,1 × CE(aux(G(z,c)), c)` en phase Gmain, auxiliaire gelé |
| Mode ops | ref (fallback PyTorch, D07) | ref |
| Règle de sélection | min lexicographique (KID, FID) sur val | identique |
| Test set | non utilisé | non utilisé |

**Classifieur auxiliaire** : `experiments/auxiliary_cls_seed42/best.pt` (sha `fb5f4ed0…`), entraîné sur `train_reduced` seul, sélection F1 macro val = **0,8774** (époque 19). Classes : healthy, early_blight, late_blight, septoria_leaf_spot, tylcv.

## 2. Déroulement

- Smoke test (`experiments/model_b_smoke`) OK : λ_cls = 0,1, `Loss/G/cls` fini, sauvegardes/reprise OK.
- Run complet : 2 sessions (pause propre à 1 301,5 kimg, reprise vérifiée depuis `ckpt-001301.pt`, sans `--fresh`), 0 s perdue, 0 crash superviseur. Fin : « plafond total_kimg atteint », code 0.
- `Loss/G/cls` en fin d'entraînement ≈ 0,011 : les images générées sont quasi parfaitement classées par l'auxiliaire.

## 3. Courbe d'évaluation (val, seed 42)

| kimg | KID | FID | Sonde |
|---:|---:|---:|---:|
| 400,8 | 0,0362 | 80,7 | 0,823 |
| 1 003,9 | 0,0097 | 55,4 | 0,897 |
| 1 503,9 | 0,0065 | 53,0 | 0,926 |
| 1 702,3 | 0,0058 | 52,3 | 0,912 |
| **1 900,7** | **0,00518** | **51,0** | 0,910 |
| 2 000,0 | 0,00537 | 51,5 | 0,935 |

**Meilleur checkpoint B : `experiments/model_b_cls_seed42/checkpoints/ckpt-001900.pt`** (sha `1679b0e4…`), même kimg que le meilleur de A.

## 4. Comparaison finale A vs B (moyenne ± écart-type sur seeds 42/123/456)

| Métrique | A best (1 900,7) | B best (1 900,7) | A last (2 000) | B last (2 000) |
|---|---:|---:|---:|---:|
| KID ↓ | 0,00709 ± 0,0002 | **0,00510 ± 0,0002** | 0,00749 | 0,00522 |
| FID ↓ | 57,65 ± 0,54 | **51,29 ± 0,30** | 56,26 | 51,52 |
| Précision sonde ↑ | **0,926 ± 0,004** | 0,917 ± 0,007 | 0,914 | **0,938** |
| Diversité / train ↑ | 0,822 | **0,896** | 0,826 | 0,916 |
| Ratio NN/val (≥ 0,5 OK) | 0,902 | 0,923 | 0,913 | 0,930 |

Référence réel train vs val : KID 0,00069, FID 46,47, sonde 0,946.

**KID par classe (best, moyenne 3 seeds)**

| | healthy | early_blight | late_blight | septoria | tylcv |
|---|---:|---:|---:|---:|---:|
| A | 0,0147 | 0,0235 | 0,0288 | 0,0267 | 0,0130 |
| B | **0,0099** | **0,0114** | **0,0178** | **0,0160** | **0,0109** |

**Rappel par classe de la sonde (best)** — A : 0,999 / 0,908 / 0,776 / 0,961 / 0,988 ; B : 0,980 / 0,864 / 0,780 / 0,972 / 0,989. La confusion early ↔ late blight reste la principale faiblesse des deux modèles.

**Mémorisation** (2 400 images, LPIPS vs train + miroirs) :

| | A | B |
|---|---:|---:|
| Médiane gen→train | 0,320 | 0,330 |
| Fraction < p01 val→train | 5,4 % | 6,3 % |
| Fraction < min val→train | 1,2 % | 1,4 % |
| Plus proches voisins distincts dans train (par classe) | 28 / 72 / 68 / 62 / 55 | **57 / 109 / 122 / 81 / 74** |

B s'appuie sur beaucoup plus d'images d'entraînement différentes (moins de mode collapse), avec une proximité au train comparable à A. Aucun signe de mémorisation n'apparaît : le ratio NN/val reste ≥ 0,9.

## 5. Coûts

| | A | B |
|---|---:|---:|
| GPU | RTX 3060 12 Go | RTX 4060 Laptop 8 Go |
| Temps d'entraînement | 20,0 h | 25,7 h |
| Débit | 100 kimg/h | 78 kimg/h |
| VRAM pic (alloc / réservée) | 6,50 / 7,05 Go | 6,50 / 7,04 Go |
| Temp. max | 71 °C | 68 °C |

L'écart de débit reflète surtout le GPU différent, plus le surcoût d'un passage avant et arrière dans l'auxiliaire en phase Gmain.

## 6. Conclusion

À protocole, budget et règle de sélection identiques, **B améliore nettement le réalisme mesuré** :
- KID −28 % (0,0071 → 0,0051), FID −6,4 points (57,7 → 51,3) ;
- KID meilleur sur toutes les classes, en particulier early_blight (−51 %) et septoria (−40 %) ;
- diversité nettement plus élevée (0,82 → 0,90 du train).

La séparabilité des classes mesurée par la sonde est équivalente : 0,917 contre 0,926 au best (écart dans le bruit inter-seeds), et B est meilleur au dernier checkpoint (0,938 contre 0,914). La perte de cohérence de classe n'a donc pas dégradé la fidélité ; elle l'a améliorée. Le gain de séparabilité attendu ne ressort pas au checkpoint sélectionné par la règle (KID, FID).

## 7. Réserves

- B a été entraîné sur un autre GPU que A (RTX 4060 Laptop contre RTX 3060). Le code, torch 2.14.1+cu130, cuDNN et le mode ref sont identiques. numpy 2.4.6 et scipy 1.17.1 ont été installés via pip, aux versions épinglées dans `environment.yml`, pour contourner un crash d'OpenBLAS conda-forge. Les références de l'évaluateur correspondent à celles de A à 1e-7 près.
- Un seul seed d'entraînement par modèle : les écarts-types ci-dessus portent sur les seeds d'évaluation, pas d'entraînement.
- La sonde et l'auxiliaire sont tous deux entraînés sur `train_reduced`. B est optimisé contre un classifieur proche de la sonde, ce qui peut biaiser la sonde en sa faveur (effet non observé ici).
- La classe healthy reste peu diverse visuellement (diversité 0,36 contre 0,45 pour le train).

## 8. Artefacts

**Poids versionnés (Git LFS)**

| Fichier | Taille | SHA-256 |
|---|---:|---|
| `experiments/model_b_cls_seed42/checkpoints/ckpt-001900.pt` (meilleur, 1 900,7 kimg) | 669 738 535 o | `1679b0e44b7fe06ede927344179684c44976f6fa716af6444d70af007229cabf` |
| `experiments/model_b_cls_seed42/checkpoints/ckpt-002000.pt` (final, 2 000 kimg) | 669 738 983 o | `1c649c948e3a2aad16c9dd05f9abd258efa5c51a6b682e87dbbea1dad39f0219` |
| `experiments/auxiliary_cls_seed42/best.pt` (auxiliaire) | 1 013 477 o | `fb5f4ed0e5d464a3eb1adecce705b1e9dd5ac56f32a460036055327b2e036dfe` |

Chaque checkpoint contient G, D, G_ema, les optimiseurs, l'état ADA, `pl_mean`, les RNG, la config et le sha de l'auxiliaire : il permet l'inférence comme la reprise. Les 38 autres checkpoints restent uniquement en local.

**Rapport et résultats** (`reports/phase4_model_b/`)
- `final_evaluation.json`, `curves.png`, `samples_best_random.png`, `samples_real_train.png`, `nearest_neighbours.png`
- grilles `grid-indep-000400/001003/001900/002000.png`, `grid-shared-001900/002000.png`
- `run/` : `config.yaml`, `metrics.jsonl`, `stats.jsonl`, `references.json`, `train.log.txt`, `train_console.txt`, `supervisor.txt`, `final_eval_console.txt` (dans les journaux, les chemins locaux sont remplacés par `<REPO>`, `<CONDA_ENV>` et `<LOCALAPPDATA>`)
- `auxiliary/` : `result.json`, `train_stdout.txt`

**Reproduction**
- `python scripts/train_auxiliary.py --device cuda`
- `python scripts/supervise_model_b.py`, qui appelle `scripts/train_model_b.py --allow-reference-fallback` avec `configs/model_b.yaml` et reprend automatiquement depuis le dernier checkpoint
- `python scripts/evaluate_model_b.py --allow-reference-fallback`
