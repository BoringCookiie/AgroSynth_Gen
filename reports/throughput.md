# Mesure du débit (Throughput) — Phase 1

- **Date** : 2026-11-27
- **Matériel** : NVIDIA GeForce RTX 3060 (12 Go VRAM, architecture Ampere sm_86), pilote `610.88`
- **Logiciel** : Python `3.11.9`, PyTorch `2.14.1+cu130` (CUDA `13.0`, cuDNN `92400`), `NVlabs/stylegan2-ada-pytorch` (commit `d72cc7d`, code amont non modifié)

## Protocole de mesure

- **Aucun jeu de données téléchargé et aucun entraînement réel** : mesure réalisée sur des tenseurs aléatoires générés en mémoire GPU (`torch.randn` + étiquettes *one-hot* aléatoires sur 4 classes).
- **Architecture testée** : StyleGAN2-ADA conditionnel officiel (`Generator`, `Discriminator`, `StyleGAN2Loss`, `AugmentPipe`) en configuration `auto` pour `64 × 64 px` sur 1 GPU :
  - `img_resolution = 64`, `c_dim = 4`, `z_dim = 512`, `w_dim = 512`
  - `channel_base = 16384` (`fmaps = 0.5`), `channel_max = 512`, `mapping_layers = 2`, `mbstd_group_size = 4`
  - **Précision mixte activée** (`num_fp16_res = 4`, `conv_clamp = 256`, `cudnn.benchmark = True`)
  - **Pipeline ADA actif** (`bgc` à probabilité `p = 0.5`)
  - **Régularisation paresseuse incluse** : `Gmain` et `Dmain` à chaque itération, `Greg` (path length) toutes les 4 itérations, `Dreg` (R1) toutes les 16 itérations (gradients d'ordre 2 vérifiés sans erreur ni avertissement sur PyTorch 2.14).
- **Implémentation des ops personnalisées (`upfirdn2d`, `bias_act`)** : **implémentation PyTorch de repli (`ref`)** du dépôt officiel, suite à l'échec de compilation CUDA dû à l'absence de compilateur C++ MSVC (`cl.exe`) sur la machine (voir `reports/decisions.md`, entrée D05).
- **Chauffe & mesure** : 4 itérations de chauffe suivies de 32 itérations chronométrées avec synchronisation CUDA (`torch.cuda.synchronize()`).

## Résultats mesurés

| Batch size | Itérations mesurées | Images traitées | Durée mesurée | Vitesse (img/s) | Temps / kimg | **Débit (kimg/h)** | Pic VRAM allouée | Observations |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **32** (`auto`) | 32 | 1 024 | 43,25 s | 23,67 img/s | 42,24 s/kimg | **85,23 kimg/h** | **6,01 Go** | Configuration optimale ; marge VRAM confortable |
| 64 | 32 | 2 048 | 260,07 s | 7,87 img/s | 126,99 s/kimg | 28,35 kimg/h | 10,42 Go | Saturation VRAM (~11,8 Go utilisés avec WDDM) → paging lent |

*Avertissements PyTorch pendant l'exécution : `0`.*

## Calibration indicative du budget temps (à `batch_size = 32`, mode repli)

Avec un débit mesuré de **85,2 kimg/h** en mode repli (`ref`), voici les durées brutes estimées par run complet (hors temps de calcul périodique des métriques FID/KID et sauvegarde des checkpoints horaires) :

| Budget cible | Durée estimée (mode repli : ~85 kimg/h) | Ordre de grandeur attendu avec noyaux CUDA compilés (~2× à 3×) |
| :---: | :---: | :---: |
| 500 kimg | ~5,9 h | ~2,0 – 3,0 h |
| 1 000 kimg | ~11,7 h | ~3,9 – 5,9 h |
| 2 000 kimg | ~23,5 h | ~7,8 – 11,7 h |
| 3 000 kimg | ~35,2 h | ~11,7 – 17,6 h |
| 5 000 kimg | ~58,7 h | ~19,6 – 29,3 h |

## Analyse pour la décision *(dépassée — remplacée par D06 et D07)*

> **Note (2026-12-01)** : cette section initiale est **dépassée**. La recommandation d'installer Visual Studio Build Tools 2022 a été remplacée par les décisions **D06** (compilation avec MSVC 18 / v143 et mesure CUDA native ci-dessous) puis **D07** (mode effectif retenu : repli homogène tout-`ref` à `85,23 kimg/h` sous Smart App Control).

- **Point positif** : le dépôt officiel `NVlabs/stylegan2-ada-pytorch` tourne **sans modification et sans erreur** sur PyTorch `2.14.1+cu130` et RTX 3060 (y compris les gradients d'ordre 2 pour R1 et *path length* et la précision mixte FP16), avec `6,01 Go` de VRAM à `batch_size = 32`.
- **Point de vigilance** : à **85,2 kimg/h** en mode repli, un run de 2 000 à 3 000 kimg demande **24 à 35 heures** par expérience (ce qui devient vite lourd lorsqu'on enchaîne Modèle A, Modèle B, ablations et éventuelles relances).
- **Recommandation *(dépassée)*** : installer **Visual Studio Build Tools 2022 (C++)** afin de compiler les noyaux CUDA natifs (`upfirdn2d`, `bias_act`) et remesurer le débit avant de figer le budget définitif, sauf si la contrainte machine empêche cette installation (auquel cas le mode repli reste fonctionnel avec un budget calibré autour de 1 000–2 000 kimg).

---

## Mode CUDA natif

- **Date** : 2026-12-01
- **Conditions de mesure** : même machine (NVIDIA GeForce RTX 3060 12 Go, pilote `610.88`, PyTorch `2.14.1+cu130`, CUDA `13.0` / `nvcc 13.2.51`), **avec les applications gourmandes fermées**.
- **Compilation & chargement** : noyaux CUDA natifs `upfirdn2d_plugin.pyd` et `bias_act_plugin.pyd` compilés avec Visual Studio 18 / toolset MSVC v143 (`vcvars64.bat -vcvars_ver=14.44`, `cl.exe 19.44.35230`) et chargés en mode natif via ajout des dossiers de cache `torch_extensions` à `sys.path` côté script lanceur externe (aucune modification de `src/models/stylegan2ada/` ; voir `reports/cuda_build_log.txt` et `reports/decisions.md`, entrée D06).
- **Vérification préalable** : `_init() -> True`, `_plugin` non nul et `0` avertissement de repli pour les deux ops ; équivalence numérique FP32 validée contre `ref` (`max_abs_err` global = `1,526e-05 < 1e-4` ; forward `upfirdn2d` = `0,000e+00`, backward `upfirdn2d` = `9,537e-07`, forward `bias_act` = `0,000e+00`, backward `bias_act` x/b = `1,192e-07` / `1,526e-05`).
- **Protocole** : strictement identique au mode repli (`64 × 64 px`, `c_dim = 4`, `batch_size = 32`, `num_fp16_res = 4`, `conv_clamp = 256`, `cudnn.benchmark = True`, `allow_tf32 = False`, ADA `bgc` à `p = 0,5`, régularisations paresseuses `Greg` / 4 et `Dreg` / 16, 4 itérations de chauffe puis 32 itérations chronométrées avec synchronisation CUDA).

### Résultat mesuré et comparaison avec le mode repli

| Mode (`batch_size = 32`, 64 px, FP16) | Itérations mesurées | Images traitées | Durée mesurée | Vitesse (img/s) | Temps / kimg | **Débit (kimg/h)** | Pic VRAM allouée | Gain vs repli |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Repli PyTorch (`ref`, référence) | 32 | 1 024 | 43,25 s | 23,67 img/s | 42,24 s/kimg | 85,23 kimg/h | 6,01 Go | 1,00× (réf.) |
| **CUDA natif (`upfirdn2d` + `bias_act`)** | **32** | **1 024** | **23,83 s** | **42,98 img/s** | **23,27 s/kimg** | **154,72 kimg/h** | **5,40 Go** | **×1,82 (+81,5 %)** |

- **Gain réel mesuré** : **×1,82** (**+81,5 %** de débit par rapport à `85,23 kimg/h`, soit **−44,9 %** de temps de calcul) et **−0,61 Go** de pic VRAM (`5,40 Go` contre `6,01 Go`).
- *Avertissements PyTorch pendant le benchmark : `0`.*

### Calibration du budget temps en mode CUDA natif (`154,72 kimg/h`)

| Jalons / budgets cibles | Durée estimée (mode repli : 85,23 kimg/h) | **Durée estimée (mode CUDA natif : 154,72 kimg/h)** |
| :--- | :---: | :---: |
| 200 kimg (calibration bas) | ~2,3 h | **~1,3 h** |
| 400 kimg (calibration haut) | ~4,7 h | **~2,6 h** |
| 1 000 kimg | ~11,7 h | **~6,5 h** |
| 1 500 kimg (plafond bas Modèle A) | ~17,6 h | **~9,7 h** |
| 2 000 kimg (plafond haut Modèle A) | ~23,5 h | **~12,9 h** |
| 3 000 kimg | ~35,2 h | **~19,4 h** |

- **Fréquence de checkpoints en mode natif (≥ 1/heure)** : à `154,72 kimg/h` (`~2,58 kimg/min`), un checkpoint complet tous les **`100 kimg`** (~39 min) — ou déclenché par minuterie horaire (`≤ 45 min`) — garantit strictement plus d'une sauvegarde par heure.

## Run réel du Modèle A (RTX 4060 Laptop 8 Go, mode `ref`, 2026-12-02/03)

2 000 kimg en 19,98 h d'entraînement, soit **100,1 kimg/h** (102,0 avant la pause, 90,6 après ; cause non établie), hors évaluations (6,5 min) et checkpoints (19 s). Pic VRAM 6,50 Go allouée, 7,05 Go réservée. Banc préalable : 88,0 kimg/h (D10).
