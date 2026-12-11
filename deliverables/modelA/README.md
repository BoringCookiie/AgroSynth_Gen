# Livrables Modèle A — StyleGAN2-ADA conditionnel (*baseline from scratch*)

Ce dossier contient le générateur **Modèle A** entraîné **depuis zéro** (sans poids préentraînés) uniquement sur `data/splits/v2/train_reduced.csv` (`500` images réelles, `100` par classe, `64 × 64 px` RGB, `c_dim = 5`), ainsi que les lots d'images synthétiques générées et l'audit anti-mémorisation.

---

## 1. Contenu du dossier

| Fichier | Taille | Description |
| :--- | :---: | :--- |
| `modelA_best760_G_ema.pkl` | `86,0 Mo` | Meilleur générateur `G_ema` (checkpoint `760 kimg`, sélectionné exclusivement sur `val.csv`). Directement utilisable avec `scripts/generate_samples.py`. |
| `samples_best760_100perclass.zip` | `4,7 Mo` | **500 images synthétiques** (`100` / classe, ratio `1:1`) + `dataset.json` + `sample_grid.png` + `generation_manifest.json`. |
| `samples_best760_200perclass.zip` | `9,0 Mo` | **1 000 images synthétiques** (`200` / classe, ratio `2:1`) + `dataset.json` + `sample_grid.png` + `generation_manifest.json`. |
| `fakes_000760.png` | — | Planche visuelle des 5 classes générées au meilleur checkpoint (`760 kimg`). |
| `generated_vs_nearest_real.png` | — | Planche anti-mémorisation : les 4 images synthétiques les plus proches de `train_reduced.csv` par classe (avec distance cosinus Inception). |
| `audit_metrics.json` | — | Métriques complètes d'audit (KID/FID validation, distances NN réel, taux pHash, diversité intra-classe). |

---

## 2. Protocole et résultats clés (sélection sur `val.csv` uniquement)

- **Architecture** : StyleGAN2-ADA conditionnel (`c_dim = 5`, `64 × 64`, `fmaps = 0.5`, `mapping_layers = 2`, ADA `augpipe = bgc`, `ada_target = 0.6`, `batch_size = 32`, `lr = 0.0025`, `r1_gamma = 0.0256`, `seed = 42`).
- **Budget total** : `1 000 kimg` (`2 000` passages sur les `500` images réelles), checkpoints et évaluations validation tous les `40 kimg`.
- **Meilleur checkpoint** : **`760 kimg`** (sélectionné sur `val.csv` ; `test.csv` et `plantdoc_external.csv` n'ont jamais été vus).

### Encodage canonique des 5 classes (`dataset.json`)

| ID | Classe | Dossier dans les archives |
| :---: | :--- | :--- |
| `0` | `healthy` | `00_healthy/` |
| `1` | `early_blight` | `01_early_blight/` |
| `2` | `late_blight` | `02_late_blight/` |
| `3` | `septoria_leaf_spot` | `03_septoria_leaf_spot/` |
| `4` | `tylcv` | `04_tylcv/` |

### Métriques de génération et contrôle anti-mémorisation (lot `100` / classe = `500` images)

| Métrique | Valeur |
| :--- | :---: |
| **`val_KID`** (↓) | **`0,0319 ± 0,0030`** |
| **`val_FID`** (↓) | **`98,52`** |
| **Quasi-doublons `syn → train_reduced` (`pHash ≤ 6`)** (↓) | **`0,0 %`** *(distance de Hamming min. = `8`)* |
| **Distance cosinus Inception min. `syn → train_reduced`** (↑) | **`0,0731`** *(moyenne `0,1448`)* |
| **Diversité intra-classe moyenne (cosinus)** (↑) | **`0,1302`** |
| **Taux de proximité intra-synthétique (`cos < 0,03`)** | `29,8 %` *(notamment sur `healthy` et `tylcv`)* |

---

## 3. Générer d'autres images depuis `modelA_best760_G_ema.pkl`

```bash
python scripts/generate_samples.py \
  --snapshot deliverables/modelA/modelA_best760_G_ema.pkl \
  --out-dir experiments/modelA_samples_custom \
  --per-class 100 \
  --truncation-psi 1.0 \
  --seed 42 \
  --allow-reference-fallback
```

*(Si vos noyaux CUDA natifs fonctionnent sans blocage Smart App Control, vous pouvez omettre `--allow-reference-fallback`.)*
