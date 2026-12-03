# Guide de passation — Phase 3 : Entraînement & Évaluation (AgroSynth Gen)

Ce document contient toutes les informations nécessaires pour prendre le relais sur la **Phase 3 (entraînement du générateur StyleGAN2-ADA, génération synthétique et évaluation applicative)** sur votre PC local avec GPU.

Les **Phases 1 (socle technique)** et **2 v2 (données, 5 classes, déduplication, splits figés et contrôles anti-fuite)** sont **terminées, vérifiées et poussées sur GitHub**.

- **Dépôt GitHub** : `https://github.com/BoringCookiie/AgroSynth_Gen` (branche `main`)
- **Point de départ** : aucune image synthétique générée, aucun modèle entraîné pour l'instant — vous partez sur une base propre et reproductible.

---

## 1. Installation sur votre PC local (4 commandes)

> Vous n'avez **pas besoin de copier les datasets manuellement ni de clé Kaggle** : un script télécharge les sources exactes via Git et reconstruit tous les recadrages en vérifiant chaque empreinte SHA-256.

```bash
# 1. Cloner le dépôt AVEC le sous-module officiel StyleGAN2-ADA
git clone --recurse-submodules https://github.com/BoringCookiie/AgroSynth_Gen.git
cd AgroSynth_Gen

# 2. Créer l'environnement Python 3.11 + PyTorch CUDA (adapté à votre GPU)
conda env create -f environment.yml
conda activate agrosynth-gen
# (Alternative sans Conda : python -m venv .venv + pip install torch torchvision CUDA + dépendances de environment.yml)

# 3. Télécharger PlantVillage + PlantDoc aux commits figés, recadrer PlantDoc C1 et vérifier les SHA-256
python scripts/download_data.py

# 4. Vérifier que toute la suite de tests passe (attendu : 32 passed)
python -m pytest -v tests/
```

Si `download_data.py` affiche `SUCCÈS : 9017 références vérifiées (0 fichier manquant, 0 écart SHA-256)` et `pytest` affiche **`32 passed`**, votre poste est **100 % prêt**.

---

## 2. Les données : quoi utiliser et où (règles strictes d'étanchéité)

Utilisez **exclusivement les listes de `data/splits/v2/`** (le dossier `data/splits/v1/` est une archive historique à 4 classes, ne pas l'utiliser).

### Les 5 classes et leur encodage entier (`c_dim = 5`)

| Label (`c`) | Nom canonique (`class`) | PlantVillage (interne) | PlantDoc (test externe) |
| :---: | :--- | :--- | :--- |
| `0` | `healthy` | `Tomato___healthy` | `Tomato leaf` *(images pures H1)* |
| `1` | `early_blight` | `Tomato___Early_blight` | `Tomato Early blight leaf` |
| `2` | `late_blight` | `Tomato___Late_blight` | `Tomato leaf late blight` |
| `3` | `septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | `Tomato Septoria leaf spot` |
| `4` | `tylcv` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | `Tomato leaf yellow virus` |

### Rôle strict de chaque fichier CSV dans `data/splits/v2/`

| Fichier CSV | Effectif | Équilibre | Usage autorisé en Phase 3 |
| :--- | :---: | :--- | :--- |
| **`train_reduced.csv`** | **500** (`100` / classe) | **Parfaitement équilibré (20 %/classe)** | **UNIQUE jeu réel d'entraînement** du générateur StyleGAN2-ADA et du classifieur en régime réduit. |
| **`val.csv`** | **240** (`48` / classe, `12` gr/classe) | **Parfaitement équilibré (20 %/classe)** | Validation : calcul KID/FID intermédiaire, sélection du meilleur checkpoint, réglage d'hyperparamètres. **Jamais en entraînement.** |
| **`test.csv`** | **772** (`152–156` / classe, `38` gr/classe) | Quasi équilibré (`19,7–20,2 %`) | **SANCTUARISÉ** : évaluation interne finale **une seule fois**. Jamais vu pendant l'entraînement ni pour choisir un checkpoint/seuil. |
| **`plantdoc_external.csv`** | **1 861** crops (`458` groupes) | Déséquilibré (`199` à `689` crops) | **SANCTUARISÉ** : évaluation externe hors domaine **une seule fois** (déjà recadré en `64 × 64` PNG dans `data/processed/plantdoc_c1_64_v2/`). |
| `train_pool.csv` | 5 644 (`716–2 534` / classe) | Déséquilibré (`×3,5` sur `tylcv`) | **Ne pas utiliser pour le générateur en régime réduit.** Réservé uniquement à une éventuelle borne supérieure classifieur *full-data* (avec `class_weight` + F1 macro). |

> **Prétraitement PlantVillage** : les images pointées par `train_reduced.csv`, `val.csv` et `test.csv` sont des JPEG `256 × 256` RGB. Pour l'entraînement et l'évaluation, elles doivent être redimensionnées en **`64 × 64 px` RGB** (redimensionnement Lanczos/bicubique cohérent avec PlantDoc C1). Les recadrages PlantDoc sont **déjà** en `64 × 64 px` PNG.

---

## 3. Entraînement du générateur — StyleGAN2-ADA conditionnel (*from scratch*)

### Contraintes non négociables sur les poids et l'architecture
1. **ZÉRO poids préentraînés (entraînement 100 % *from scratch*)** :
   - Les poids de `G` (Générateur) et `D` (Discriminateur) doivent être **initialisés aléatoirement depuis zéro**.
   - **Interdiction absolue** d'utiliser `--resume` à partir d'un modèle préentraîné externe (FFHQ, AFHQ, ImageNet, CIFAR, etc.) ou de faire du *transfer learning* / *fine-tuning*.
   - L'option `--resume` est autorisée **uniquement** pour reprendre un de vos propres checkpoints intermédiaires en cas d'interruption de session.
2. **Code source StyleGAN2-ADA** :
   - Utiliser le sous-module officiel déjà présent dans `src/models/stylegan2ada/` (`NVlabs/stylegan2-ada-pytorch`, commit `d72cc7d`).
   - **Ne pas modifier** `src/models/stylegan2ada/` ni `custom_ops.py` (si une adaptation est vraiment nécessaire, l'isoler dans `src/training/` ou consigner une décision `D10` dans `reports/decisions.md`).
3. **Conditionnement de classe (`c_dim = 5`)** :
   - Activer le mode conditionnel (`--cond=1`) avec **`5` classes** (`c_dim = 5`, décision `D09`).
   - Préparer le dataset au format attendu par `stylegan2-ada-pytorch` (archive `.zip` ou dossier d'images `64 × 64` généré **exclusivement depuis `data/splits/v2/train_reduced.csv`**, contenant un `dataset.json` au format `{"labels": [["img_0001.png", 0], ...]}`).
4. **Configuration matérielle, précision et ADA** :
   - **Résolution** : `64 × 64 px`, RGB (`3` canaux).
   - **Précision mixte** : **FP16 activé** (recommandé pour la vitesse et la VRAM : `5,4–6,0 Go` en `batch_size = 32`).
   - **Batch size** : `32` (référence benchmarkée sur RTX 3060 12 Go ; ajustable uniquement si votre VRAM impose `16`, à documenter dans `reports/decisions.md`).
   - **ADA (Adaptive Discriminator Augmentation)** : activée (`--aug=ada`, indispensable en régime *few-shot* de `500` images). Surveiller la courbe de probabilité adaptative `p` dans TensorBoard / logs.
   - **Graine générateur** : `42` (définie dans `configs/seeds.yaml` → `generator.train_seed` et `generator.sample_seed`).

### Garde-fou CUDA (`src/utils/native_ops.py`) — À vérifier sur votre PC
Tout script d'entraînement doit appeler `ensure_native_ops()` avant de construire le modèle (règle `D07`, interdit tout repli silencieux) :
- **Testez d'abord le mode CUDA natif sur votre PC** :
  ```bash
  python scripts/check_native_ops.py
  ```
  - **Code de sortie `0`** : votre PC charge `upfirdn2d_plugin` et `bias_act_plugin` en **CUDA natif** (cas normal sur Linux, ou Windows sans Smart App Control bloquant). C'est **×1,82 plus rapide** (`~155 kimg/h` sur RTX 3060 12 Go) : utilisez ce mode et notez-le dans `reports/decisions.md` !
  - **Code de sortie `1`** (blocage Windows Smart App Control sur les `.pyd` compilés localement) : lancez explicitement avec `--allow-reference-fallback` (repli homogène tout-`ref`, `~85,2 kimg/h` sur RTX 3060, sans mode hybride).

### Budget d'entraînement, checkpoints et critères d'arrêt anticipé (`D06`, `D07`, `D09`)

| Phase / Paramètre | Valeur recommandée | Remarques |
| :--- | :--- | :--- |
| **Calibration initiale (Modèle A)** | **`200 à 400 kimg`** | ~1,3–2,6 h en CUDA natif (~2,3–4,7 h en `ref`). Vérifier stabilité des pertes `G`/`D`, évolution de `p` (ADA), absence de *mode collapse* et séparation visuelle des 5 classes. |
| **Plafond final (Modèle A & Modèle B)** | **`1 500 à 2 000 kimg`** | Correspond à `3 000–4 000` passages sur les `500` images réelles. **Modèle A et Modèle B doivent être comparés à budget identique.** |
| **Fréquence des checkpoints (≥ 1/heure)** | **`100 kimg`** (CUDA natif) ou **`40–50 kimg`** (`ref`) | Sauvegarder systématiquement `G`, `D`, `G_ema`, optimiseurs, état ADA et une grille conditionnelle (ex. 5 lignes = 5 classes × 8 colonnes) dans `experiments/<run>/`. |

**Critères d'arrêt anticipé (à surveiller à chaque point d'évaluation, strictement hors jeu de test)** :
1. Stagnation ou dégradation monotone du **KID** (et FID) évalué sur **`val.csv`** sur **3 points d'évaluation consécutifs** ;
2. Divergence numérique (`NaN` / `Inf`) ou *mode collapse* visible sur les grilles conditionnelles ;
3. Saturation prolongée de la probabilité ADA (**`p ≥ 0,85`**) accompagnée d'une perte de diversité intra-classe ;
4. Chute anormale de la **distance perceptuelle au plus proche voisin** dans `train_reduced.csv` (signal de mémorisation / recopie des images d'entraînement) ;
5. **Toujours sélectionner le meilleur checkpoint intermédiaire sur `val.csv`**, jamais aveuglément le dernier checkpoint.

### Règles pour le Modèle B (amélioration / variante) et les réseaux auxiliaires
Si vous implémentez un **Modèle B** (amélioration de la génération : perte auxiliaire, régularisation, conditionnement renforcé, filtrage de qualité, etc.) :
- **Budget strictement identique** à celui du Modèle A.
- **Étanchéité perte / évaluation** : un réseau utilisé dans une fonction de perte ou de filtrage ne doit **jamais** être le même réseau que le classifieur d'évaluation finale.
- **Réseaux auxiliaires** : entraînés uniquement sur `train_reduced.csv`, **gelés**, et **systématiquement ablatés** (mesurer l'impact avec et sans chaque ajout).

---

## 4. Protocole d'évaluation applicative (Classifieur & Statistiques)

Le but scientifique du projet est de mesurer l'**utilité réelle** des images générées pour un classifieur de maladies foliaires, et **non** de juger uniquement à l'œil ou au FID.

### Expériences minimales à mener (à budget d'entraînement classifieur identique)
1. **Baseline réelle seule** : classifieur entraîné sur `train_reduced.csv` (`500` images réelles), avec et sans augmentations classiques standards (rotations, flips, color jitter).
2. **Réel + Synthétique (Modèle A)** : entraîné sur `train_reduced.csv` + images générées conditionnellement (équilibrées entre les 5 classes), avec **au moins 2 ratios synthétique/réel** (ex. **`1:1`** = `500` réelles + `500` synthétiques, et **`2:1`** ou **`3:1`** = `500` réelles + `1 000` ou `1 500` synthétiques).
3. **Réel + Synthétique (Modèle B)** + **ablations** aux mêmes ratios et même budget.

### Règles statistiques obligatoires (`configs/seeds.yaml`)
- **Graines classifieur** : entraîner chaque configuration sur au moins **3 graines indépendantes** : `[42, 123, 456]` (moyenne ± écart-type).
- **Sélection du modèle** : choix du meilleur epoch classifieur sur **`val.csv`** uniquement.
- **Évaluation finale (une seule fois)** sur :
  1. **`data/splits/v2/test.csv`** (interne PlantVillage, `772` images / `190` groupes) ;
  2. **`data/splits/v2/plantdoc_external.csv`** (externe terrain PlantDoc, `1 861` crops / `458` groupes).
- **Métriques à rapporter** :
  - **Métrique principale** : **F1 macro** (poids égal pour les 5 classes — indispensable car PlantDoc est déséquilibré : `199` à `689` crops par classe).
  - **Détails** : F1 par classe (en particulier `tylcv` et `septoria_leaf_spot`), matrice de confusion, accuracy.
  - **Intervalles de confiance à 95 % par bootstrap (`1 000` tirages, `bootstrap_seed = 42`)** :
    - **Règle critique sur PlantDoc** : le rééchantillonnage bootstrap se fait **STRICTEMENT par `group_id` (`458` groupes, JAMAIS par boîte)**, car plusieurs boîtes proviennent de la même photo et sont corrélées.
    - Rapporter également le score sur le sous-ensemble officiel `pd_split == "TEST"` de PlantDoc (`42` images / `110` crops).
- **Contrôle anti-mémorisation du générateur** : mesurer la distance perceptuelle (LPIPS ou embeddings entraînés sur train / SSIM) entre un échantillon d'images générées et leur plus proche voisin dans `train_reduced.csv`, et présenter une planche visuelle « Généré vs Plus proche voisin réel ».

---

## 5. Règles Git, gouvernance et points de vigilance

### Ce qu'il ne faut JAMAIS commiter
- `data/raw/`, `data/processed/`, `experiments/`, checkpoints (`.pkl`, `.pt`, `.pth`) — déjà bloqués par `.gitignore`.
- Ne modifiez **pas** les fichiers de `data/splits/v1/` ni `data/splits/v2/` (splits figés et vérifiés par `tests/test_splits.py`).

### Traçabilité
- Consignez toute décision nouvelle (mode CUDA utilisé sur votre PC, architecture du classifieur, choix du Modèle B, hyperparamètres finaux) dans **`reports/decisions.md`** (`D10`, `D11`, ...).
- Placez vos scripts d'entraînement dans `src/training/`, vos scripts d'évaluation dans `src/evaluation/`, et vos points d'entrée CLI dans `scripts/`.

### Points en attente de validation par l'encadrante (`D09`)
À mentionner dans le rapport final et à faire confirmer dès que possible par l'encadrante :
1. Validation visuelle de la planche TYLCV PlantVillage (`reports/tylcv_expert_review.png`) actée par l'équipe sans retour dans les délais.
2. Exclusions déclaratives PlantDoc (`configs/plantdoc_exclusions.yaml`) de `tylcv-seminar-1-638.jpg` (diapositive sur fond noir) et `glyphosate.jpg` (étiquette douteuse herbicide).
3. Conséquence assumée : le split `TEST` officiel de PlantDoc ne compte plus que **`4` images (`29` crops)** pour `tylcv` ; l'évaluation externe de `tylcv` repose donc presque entièrement sur PlantDoc `TRAIN` (`68` images / `660` crops, `71` groupes, bootstrap par `group_id`).

---

## 6. Documents clés déjà disponibles dans le dépôt
- [`README.md`](../README.md) : vue d'ensemble et démarrage rapide.
- [`reports/decisions.md`](decisions.md) : historique complet `D01 → D11` (dont `D07` CUDA/budget et `D09` passage à 5 classes).
- [`reports/data_card_v2.md`](data_card_v2.md) : fiche complète des données actives (5 classes, SHA-256, limites).
- [`reports/throughput.md`](throughput.md) : benchmarks de débit StyleGAN2-ADA (`64 × 64`, FP16, RTX 3060).
- [`configs/seeds.yaml`](../configs/seeds.yaml) : toutes les graines figées du projet.
