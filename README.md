# AgroSynth Gen

Projet de recherche et d'ingénierie en IA générative visuelle visant à évaluer rigoureusement l'**utilité applicative** d'images synthétiques générées par **StyleGAN2-ADA** (entraîné **depuis zéro**, sans poids préentraînés, en régime *few-shot*) pour la classification de maladies foliaires de la tomate.

> **État d'avancement** : **Phase 1** et **Phase 2 v2** sont closes. **Phase 3, Modèle A** : entraîné jusqu'à 2 000 kimg et évalué (voir [`reports/phase3_rapport_final.md`](reports/phase3_rapport_final.md)) ; poids non versionnés. **Phase 4, Modèle B** : code et tests CPU présents, auxiliaire et B non entraînés. L'exploitabilité des images de A reste à valider par l'encadrante ([`reports/phase3_point_s4.md`](reports/phase3_point_s4.md)). Le classifieur d'évaluation applicative reste à créer séparément.

---

## 1. Démarrage rapide (passation vers la Phase 3 sur un nouveau PC)

Les données brutes (`data/raw/`) et les recadrages (`data/processed/`) sont exclus de Git (`.gitignore`) en raison de leur volume. En revanche, toutes les **listes figées avec empreintes SHA-256** (`data/splits/v2/*.csv`) et un **script de téléchargement automatique** sont versionnés : **vous n'avez pas besoin de copier manuellement le dataset ni de clé Kaggle**.

### Étape 1 — Cloner le dépôt avec le sous-module StyleGAN2-ADA
```bash
git clone --recurse-submodules https://github.com/BoringCookiie/AgroSynth_Gen.git
cd AgroSynth_Gen
```
*(Si vous avez déjà cloné sans `--recurse-submodules`, exécutez `git submodule update --init --recursive`.)*

### Étape 2 — Créer l'environnement Python (Python 3.11 + PyTorch CUDA)
- **Via Conda** :
  ```bash
  conda env create -f environment.yml
  conda activate agrosynth-gen
  ```
- **Ou via `venv` + `pip`** (adaptez l'index `--index-url` de PyTorch à la version CUDA de votre GPU local si besoin) :
  ```bash
  python -m venv .venv
  # Windows PowerShell : .\.venv\Scripts\Activate.ps1
  # Linux / macOS     : source .venv/bin/activate
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  pip install numpy pandas scikit-learn pillow imagehash matplotlib tensorboard pyyaml pytest ninja scipy tqdm click requests pyspng
  ```

### Étape 3 — Télécharger automatiquement les données et reconstruire les recadrages C1
Une **seule commande** télécharge PlantVillage (5 classes tomate + `leaf-map.json` au commit exact `7f7ecc7`), PlantDoc (746 images tomate extraites au commit exact `4730a23`, compatible Windows/Linux), régénère les `1 861` recadrages `64 × 64` dans `data/processed/plantdoc_c1_64_v2/` **sans modifier les splits figés**, et vérifie chaque fichier contre son `sha256` dans `data/splits/v2/*.csv` :

```bash
python scripts/download_data.py
```

*(Option `--verify-only` pour revérifier les chemins et empreintes SHA-256 sans rien retélécharger.)*

### Étape 4 — Vérifier l'intégrité complète avant de lancer un entraînement
```bash
python -m pytest -v tests/
```
Résultat attendu : **`32 passed`** (vérifie le garde-fou CUDA, les 5 classes, l'absence de fuite entre splits, l'absence d'images hors `leaf-map.json`, l'exclusion des fichiers PlantDoc bannis, et l'identité de l'archive v1 avec le tag `phase2-v1-4classes`).

---

## 2. Vue d'ensemble des données (Phase 2 v2 — 5 classes)

Toutes les décisions de données sont documentées dans [`reports/data_card_v2.md`](reports/data_card_v2.md) et [`reports/decisions.md`](reports/decisions.md) (`D08` et `D09`).

### Paramètres figés actifs (`v2`)

| Paramètre | Valeur |
| :--- | :--- |
| Espèce | Tomate (*Solanum lycopersicum*) |
| Résolution cible | **`64 × 64 px`** (RGB) |
| Nombre de classes | **`5`** (`c_dim = 5` à configurer en Phase 3) |
| Régime réduit (entrée réelle unique du générateur et du classifieur) | **`100` images réelles / classe** (`500` images au total) |
| Graines aléatoires figées | [`configs/seeds.yaml`](configs/seeds.yaml) (`split_seed=42`, `subsample_seed=42`, `classifier.seeds=[42, 123, 456]`) |

### Les 5 classes retenues et correspondance PlantVillage ↔ PlantDoc

| ID | Classe canonique | Dossier PlantVillage (`data/raw/plantvillage/raw/color/`) | Classe PlantDoc (`Object Detection`) |
| :---: | :--- | :--- | :--- |
| 0 | `healthy` | `Tomato___healthy` | `Tomato leaf` *(images pures uniquement — règle H1)* |
| 1 | `early_blight` | `Tomato___Early_blight` | `Tomato Early blight leaf` |
| 2 | `late_blight` | `Tomato___Late_blight` | `Tomato leaf late blight` |
| 3 | `septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | `Tomato Septoria leaf spot` |
| 4 | `tylcv` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | `Tomato leaf yellow virus` |

### Effectifs réels des partitions figées (`data/splits/v2/`)

| Classe | `train_pool.csv` (groupes) | **`train_reduced.csv`** | `val.csv` (12 gr) | `test.csv` (38 gr) | `plantvillage_excluded.csv` | `plantdoc_external.csv` (crops C1 / groupes) | `PlantDoc TEST` seul (img / crops) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `healthy` | 799 (200) | **100** | **48** | **152** | 592 | 348 / 58 | 8 / 27 |
| `early_blight` | 799 (200) | **100** | **48** | **152** | 1 | 199 / 82 | 9 / 18 |
| `late_blight` | 716 (179) | **100** | **48** | **156** | 989 | 210 / 106 | 10 / 13 |
| `septoria_leaf_spot` | 796 (198) | **100** | **48** | **156** | 771 | 415 / 141 | 11 / 23 |
| `tylcv` | 2 534 (628) | **100** | **48** | **156** | 2 619 | 689 / 71 | **4 / 29** |
| **Total** | **5 644** (1 405) | **500** | **240** (60) | **772** (190) | **4 972** | **1 861 / 458** | **42 / 110** |

> **Archive v1 (4 classes)** : les splits initiaux à 4 classes (sans TYLCV) sont archivés intacts dans `data/splits/v1/` (identiques au tag Git `phase2-v1-4classes`). Pour la Phase 3, utilisez exclusivement **`data/splits/v2/`**.

### Format des fichiers CSV (`data/splits/v2/`)
- **PlantVillage** (`train_pool.csv`, `train_reduced.csv`, `val.csv`, `test.csv`) :
  - Colonnes : `path,class,source,group_id,group_source,sha256`
  - `path` pointe vers des JPEG `256 × 256` RGB relatifs à la racine du dépôt (ex. `data/raw/plantvillage/raw/color/Tomato___healthy/...JPG`) : à redimensionner en **`64 × 64 px`** lors du prétraitement d'entraînement/évaluation.
- **PlantDoc externe** (`plantdoc_external.csv`) :
  - Colonnes : `path,class,source,group_id,group_source,sha256,pd_split,n_boxes`
  - `path` pointe directement vers des recadrages PNG **déjà en `64 × 64 px`** (`data/processed/plantdoc_c1_64_v2/<classe>/*.png`), générés selon la règle C1 (clamping, `min(w,h) ≥ 32 px`, `max/min ≤ 3,0`, carré centré étendu dans l'image sinon padding réflexion, redimensionnement Lanczos).

---

## 3. Règles strictes à respecter en Phase 3 (entraînement & évaluation)

1. **Zéro poids préentraînés pour le générateur** : StyleGAN2-ADA conditionnel (`c_dim = 5`) entraîné **depuis zéro** uniquement sur **`data/splits/v2/train_reduced.csv`** (`500` images réelles).
2. **Test strictement sanctuarisé** :
   - **`data/splits/v2/val.csv`** (`240` images) sert à la validation, à la sélection des checkpoints (KID/FID, précision validation) et au réglage d'hyperparamètres.
   - **`data/splits/v2/test.csv`** (`772` images, interne) et **`data/splits/v2/plantdoc_external.csv`** (`1 861` crops, externe) ne sont **jamais** vus pendant l'entraînement ni pour choisir un checkpoint ou un seuil.
3. **Protocole statistique obligatoire** :
   - Classifieur entraîné sur au moins **3 graines indépendantes** (`configs/seeds.yaml` : `[42, 123, 456]`).
   - Comparaisons à budget d'entraînement identique, avec au moins **2 ratios synthétique/réel**.
   - **Évaluation PlantDoc** : rapporter impérativement le **F1 macro** avec **intervalle de confiance bootstrap à 95 % rééchantillonné par `group_id` (`458` groupes, JAMAIS par boîte)**, car les effectifs par classe sont très inégaux (`199` à `689` boîtes) et les boîtes d'une même image sont corrélées. Rapporter également le score sur le sous-ensemble `pd_split == "TEST"`.
4. **Réseaux auxiliaires & étanchéité** : un réseau utilisé dans une fonction de perte ne sert jamais à l'évaluation ; tout réseau auxiliaire est entraîné uniquement sur `train_reduced.csv`, gelé et systématiquement ablaté.
5. **Sous-module `src/models/stylegan2ada/`** : ne pas modifier les fichiers amont sans justification consignée dans `reports/decisions.md`.

### Points de vigilance & gouvernance à garder en tête
- **Validation encadrante en attente (`D09`)** : la validation visuelle de la planche TYLCV PlantVillage (`reports/tylcv_expert_review.png`) ainsi que les exclusions PlantDoc déclarées dans `configs/plantdoc_exclusions.yaml` (`tylcv-seminar-1-638.jpg` et `glyphosate.jpg`) ont été actées par prudence méthodologique sans retour dans les délais — à faire confirmer a posteriori par l'encadrante.
- **Faible `TEST` officiel résiduel pour TYLCV dans PlantDoc** : seulement `4` images (`29` recadrages C1) en `TEST` seul ; l'évaluation externe de `tylcv` repose presque entièrement sur `TRAIN` (`68` images / `660` crops, `71` groupes).
- **Périmètre PlantVillage P1** : limité aux images couvertes par `leaf-map.json` (`6 656` sur `11 628`, dont `2 738 / 5 357` = `51,1 %` pour TYLCV). Échantillon non aléatoire (supprime `0 %` de singletons non tracés et les `148` fonds noirs purs de `late_blight`, mais les résultats ne se généralisent pas au dataset complet).

---

## 4. GPU, ops CUDA StyleGAN2-ADA et budget d'entraînement (`D06`, `D07`, `D09`)

Le projet intègre un garde-fou (`src/utils/native_ops.py` + `configs/native_ops.yaml`) que tout script d'entraînement ou de mesure doit appeler via `ensure_native_ops()` afin d'interdire tout repli CPU/PyTorch silencieux :

- **Sur votre PC local (Linux ou Windows sans Smart App Control bloquant)** :
  Testez d'abord le chargement des noyaux CUDA natifs (`upfirdn2d_plugin`, `bias_act_plugin`) :
  ```bash
  python scripts/check_native_ops.py
  ```
  Si la commande renvoie le code `0`, vous bénéficiez du **mode CUDA natif** (~×1,82 plus rapide : `~155 kimg/h` sur RTX 3060 à `64 × 64`, FP16, `batch_size = 32`, `5,4 Go` VRAM).
- **Si votre poste Windows bloque les `.pyd` non signés (ex. Smart App Control sur `On`, cas du poste Phase 1 — voir `D07`)** :
  Passez explicitement l'option `--allow-reference-fallback` (bascule homogène tout-`ref`, `~85,2 kimg/h` sur RTX 3060, `6,0 Go` VRAM) :
  ```bash
  python scripts/check_native_ops.py --allow-reference-fallback
  ```
- **Budget recommandé Modèle A (`64 × 64 px`, FP16, `500` images réelles, `c_dim = 5`)** :
  - **Calibration** : `200 à 400 kimg` (vérifier convergence, dynamique ADA `p` et séparation visuelle des 5 classes).
  - **Plafond final** : `1 500 à 2 000 kimg` (`3 000` à `4 000` passages sur les `500` images).
  - **Checkpoints obligatoires (≥ 1/heure)** : sauvegarde complète (`G`, `D`, `G_ema`, optimiseurs, état ADA, grilles) tous les `40–50 kimg` en mode `ref` ou `100 kimg` en mode CUDA natif.
  - **Arrêt anticipé** : arrêt si stagnation/dégradation KID/FID (sur `val.csv` uniquement) sur 3 évaluations consécutives, divergence/`mode collapse`, saturation ADA (`p ≥ 0,85`) ou chute de distance au plus proche voisin dans `train_reduced`.

---

## 5. Arborescence et documentation de référence

### Phase 4 — Modèle B

`configs/auxiliary.yaml` définit un petit CNN à cinq sorties, entraîné par
`scripts/train_auxiliary.py` uniquement sur `v2/train_reduced.csv`. La validation
`v2/val.csv` choisit `experiments/auxiliary_cls_seed42/best.pt` au F1 macro
(perte de validation en départage). Aucun test ni image PlantDoc n'entre dans cet
entraînement. Le checkpoint enregistre l'ordre des classes et l'empreinte du CSV.

`configs/model_b.yaml` reprend le budget de A et ajoute `auxiliary.checkpoint`
et `auxiliary.lambda_cls`. `scripts/train_model_b.py` utilise l'entraîneur de A,
avec une entropie croisée de classe ajoutée à `Gmain` uniquement. Les paramètres
de l'auxiliaire sont gelés en mode `eval()`, tandis que le gradient de cette perte
traverse l'auxiliaire vers le générateur. B démarre de zéro dans un dossier de run
distinct ; la sonde de diagnostic de A et le futur classifieur d'évaluation ne
sont pas utilisés comme auxiliaire.

Sur le poste GPU, après reconstruction des données et de l'archive GAN :

```powershell
python scripts/train_auxiliary.py --device cuda
python scripts/train_model_b.py --allow-reference-fallback --stop-kimg 0.128 --no-eval --run-dir experiments/model_b_smoke
python scripts/train_model_b.py --allow-reference-fallback
```

Le run court écrit dans un dossier distinct et ne remplace pas le run complet.

```text
.
├── configs/
│   ├── seeds.yaml                  # Graines figées (split, subsample, générateur, classifieur, bootstrap)
│   ├── groupings_overrides.yaml    # Surcharge déclarative PlantVillage (PV-SEPTORIA-87-88)
│   ├── plantdoc_exclusions.yaml    # Exclusions déclaratives PlantDoc (D08 & D09, aucune codée en dur)
│   └── native_ops.yaml             # Paramètres du garde-fou CUDA StyleGAN2-ADA (D07)
├── data/
│   ├── raw/                        # Données brutes (non versionnées — créées par scripts/download_data.py)
│   ├── processed/                  # Recadrages PlantDoc C1 64x64 (non versionnés — créés par download_data.py)
│   └── splits/
│       ├── v1/                     # Archive intacte 4 classes (tag phase2-v1-4classes)
│       └── v2/                     # Listes figées ACTIVES 5 classes (versionnées avec sha256)
├── scripts/
│   ├── download_data.py            # Téléchargement reproductible + crops C1 + vérif SHA-256
│   └── check_native_ops.py         # Diagnostic CUDA natif / repli explicite
├── src/
│   ├── data/
│   │   ├── dedup.py                # Hachage perceptuel pHash 64 bits + Union-Find
│   │   └── prepare_data.py         # Pipeline complet reproductible Phase 2 v2
│   ├── models/stylegan2ada/        # Sous-module officiel NVlabs/stylegan2-ada-pytorch (intact)
│   ├── training/                   # [Phase 3] Boucles d'entraînement générateur
│   ├── evaluation/                 # [Phase 3] Classifieur et métriques (F1 macro, bootstrap par group_id)
│   └── utils/native_ops.py         # Garde-fou CUDA natif / repli explicite
├── tests/
│   ├── test_native_ops.py          # 10 tests garde-fou CUDA
│   └── test_splits.py              # 12 tests anti-fuite et intégrité des partitions v2 + archive v1
├── reports/
│   ├── decisions.md                # Journal complet des décisions D01 → D11
│   ├── data_card_v2.md             # Data Card ACTIVE (5 classes, limites, SHA-256)
│   ├── data_card_v1.md             # Archive Data Card v1 (4 classes, remplacée par v2)
│   ├── data_inventory.md           # Inventaire brut PlantVillage + PlantDoc (v1 + section v2 TYLCV)
│   ├── class_mapping.md            # Correspondance exacte des 5 classes et règle C1/H1
│   ├── phash_threshold.md          # Audits pHash et vérification visuelle exhaustive (143/143 paires d=7-10)
│   ├── tylcv_presence_check.md     # Vérification initiale TYLCV dans les deux datasets
│   ├── tylcv_expert_review*.png    # Planches visuelles de validation experte TYLCV (PV + PD)
│   ├── phase3_rapport_final.md     # Modèle A : rapport final (résultats, limites)
│   ├── phase3_point_s4.md          # Point S4 et dossier pour l'encadrante
│   ├── phase3_model_a/             # Planches, courbes et JSON d'évaluation
│   └── throughput.md               # Benchmarks de débit StyleGAN2-ADA (CUDA natif vs ref)
├── environment.yml                 # Dépendances Python épinglées
└── README.md
```
