# Journal des décisions — AgroSynth Gen

Ce document consigne toute décision technique, méthodologique ou architecturale non triviale prise au cours du projet.

---

## [2026-11-27] D01 — Paramètres expérimentaux figés par le groupe (Phase 1)

- **Résolution** : `64 × 64 px`
- **Espèce** : `tomate`
- **Classes** : `4` (1 classe saine + 3 classes de maladies, à confirmer après inspection réelle du jeu de données en phase 2) — **classes remplacées par D09 (5 classes : ajout de TYLCV)**.
- **Régime réduit** : `100` images réelles par classe (appliqué de manière équitable au générateur comme au classifieur)
- **Environnement matériel** : machine locale équipée d'un GPU NVIDIA GeForce RTX 3060 (12 Go VRAM), pilote NVIDIA 610.88, CUDA Toolkit 13.2 (UMD 13.3)

**Justification** : Ces paramètres définissent un périmètre réaliste pour un entraînement *from scratch* de StyleGAN2-ADA en régime de données rares sur GPU local unique, tout en ménageant une marge pour le point de contrôle de fin de S4.

---

## [2026-11-27] D02 — Racine du dépôt dans le workspace existant

- **Décision** : Initialiser l'arborescence directement à la racine du dossier de travail `agroSynth/` plutôt que de créer un sous-dossier supplémentaire `agroSynth/agrosynth-gen/`.
- **Justification** : Évite un double niveau d'imbrication redondant (`agroSynth/agrosynth-gen/`), garantit que `.git/`, `.gitignore` et `environment.yml` se trouvent à la racine du workspace, tout en conservant exactement la hiérarchie interne demandée (`configs/`, `data/`, `src/`, `experiments/`, `reports/`, `scripts/`, `tests/`).

---

## [2026-11-27] D03 — Gestion de l'environnement Python (`venv` + `environment.yml`)

- **Constat** : `conda` n'est pas installé sur le poste (seul Python 3.11.9 avec `pip` est disponible).
- **Décision** : Créer un environnement virtuel isolé Python 3.11 dans `.venv/` (exclu du dépôt Git) et exporter un fichier `environment.yml` reproductible avec versions épinglées (compatible `conda env create -f environment.yml` via la section `pip:`).
- **Justification** : Permet d'isoler immédiatement le projet sans imposer l'installation de Miniconda/Anaconda, tout en fournissant le livrable `environment.yml` épinglé demandé.

---

## [2026-11-27] D04 — Intégration de StyleGAN2-ADA en sous-module Git

- **Décision** : Cloner le dépôt officiel `NVlabs/stylegan2-ada-pytorch` en tant que **sous-module Git** dans `src/models/stylegan2ada/` (commit `d72cc7d`, code amont strictement intact à ce stade).
- **Justification** : Le sous-module verrouille le SHA exact du dépôt officiel pour la reproductibilité, évite de polluer l'historique Git du projet avec les fichiers amont et rendra toute adaptation future explicitement traçable et isolée.

---

## [2026-11-27] D05 — Échec de compilation des ops CUDA personnalisées (`upfirdn2d`, `bias_act`) et choix en attente

- **Constat** : La tentative de compilation des extensions CUDA du dépôt officiel (`upfirdn2d_plugin` et `bias_act_plugin`) échoue avec l'erreur exacte suivante :
  ```text
  RuntimeError: Could not find MSVC/GCC/CLANG installation on this computer. Check _find_compiler_bindir() in "c:\Users\aicha\Documents\01_Studies\projects\agroSynth\src\models\stylegan2ada\torch_utils\custom_ops.py".
  ```
- **Cause identifiée** : Bien que `nvcc` (CUDA Toolkit `13.2`) et `ninja` (`1.13.2`) soient présents, aucun compilateur C++ MSVC (`cl.exe` / Visual Studio Build Tools) n'est installé sur le poste Windows. Sous Windows, `nvcc` exige impérativement `cl.exe` comme compilateur hôte.
- **Note secondaire sur le dépôt amont** :
  - Dans `torch_utils/ops/upfirdn2d.py` (ligne 28), `_init()` omet d'affecter `_inited = True`, ce qui provoquerait une nouvelle tentative de compilation à chaque appel en cas d'échec si le mode repli est retenu (contournable côté script appelant sans modifier le sous-module).
  - Dans `torch_utils/custom_ops.py` (lignes 29–34), `_find_compiler_bindir()` ne scanne que `C:/Program Files (x86)/Microsoft Visual Studio/...`, alors que Visual Studio 2022 s'installe sous `C:/Program Files/Microsoft Visual Studio/2022/...`. Si Visual Studio Build Tools 2022 est installé, il faudra exposer `cl.exe` dans le `PATH` (via *x64 Native Tools Command Prompt* ou script de lancement) afin de ne pas modifier le sous-module.
- **Action provisoire (Phase 1)** : Mesure du débit réalisée sur l'**implémentation PyTorch de repli (`ref`)** intégrée au dépôt officiel (`85,23 kimg/h` à `64 × 64 px`, `batch_size = 32`, FP16, `6,01 Go` VRAM ; voir `reports/throughput.md`). Aucune incompatibilité PyTorch `2.14.1+cu130` détectée (0 erreur, 0 avertissement).
- **Correction proposée & statut** : **EN ATTENTE DE DÉCISION** avant la phase 2 :
  1. **Option A (recommandée)** : installer **Visual Studio Build Tools 2022** (*Desktop development with C++*), ajouter `cl.exe` au `PATH`, recompiler `upfirdn2d` + `bias_act` et remesurer le débit (gain attendu : ×2 à ×3).
  2. **Option B (repli)** : conserver l'implémentation PyTorch de référence (`ref`) sans compiler de noyaux CUDA et calibrer le budget d'entraînement sur `~85 kimg/h`.

---

## [2026-12-01] D06 — Validation de l'Option A (A1 + A2) : mode CUDA natif retenu, débit et budget Modèle A

> **Statut** : Partiellement remplacée par D07 : le mode effectif retenu est le repli `ref`. Les mesures CUDA natives restent valides et documentées.

- **Contexte** : Visual Studio Community 2026 (v18) est installé dans `C:\Program Files\Microsoft Visual Studio\18\Community\` avec deux toolsets MSVC (`14.52.37025` par défaut et `14.44.35207` / v143). Le code amont de `src/models/stylegan2ada/` (y compris `custom_ops.py`) n'a subi **aucune modification**.
- **Historique des tentatives (log complet dans `reports/cuda_build_log.txt`)** :
  1. **Essai par défaut (MSVC `14.52.37025`, `cl.exe 19.52.37029`)** : `cl.exe` compile les `.cpp`, mais `nvcc 13.2.51` (`cudafe++`) plante avec `0xC0000005 (ACCESS_VIOLATION)` sur `upfirdn2d.cu` et `bias_act.cu`.
  2. **Tentative A1 (`vcvars64.bat -vcvars_ver=14.44`, `cl.exe 19.44.35230`, `nvcc 13.2.51`, `ninja 1.13.2`, cache `torch_extensions` nettoyé)** : compilation et édition de liens **100 % réussies** (`upfirdn2d_plugin.pyd` et `bias_act_plugin.pyd` générés dans `%LOCALAPPDATA%\torch_extensions\torch_extensions\Cache\py311_cu130\`), mais `importlib.import_module()` échoue ligne 111 de `custom_ops.py` sous PyTorch `2.14` (`load()` n'ajoute plus le dossier de build à `sys.path`).
  3. **Tentative A2 (ajout des deux dossiers de cache `.pyd` à `sys.path` dans un script lanceur externe, sans recompilation ni modification du sous-module)** :
     - **Étape 2 (chargement natif)** : **SUCCÈS** — `upfirdn2d._init() -> True` (`upfirdn2d_plugin.pyd`), `bias_act._init() -> True` (`bias_act_plugin.pyd`), `0` avertissement de repli.
     - **Étape 3 (équivalence numérique FP32, graine fixée `42`, seuil `< 1e-4`)** : **SUCCÈS** — écart maximal global = **`1,526e-05`** (`upfirdn2d` forward `0,000e+00`, backward `9,537e-07` ; `bias_act` forward `0,000e+00`, backward x `1,192e-07`, backward b `1,526e-05`).
     - **Étape 4 (remesure du débit à `64 × 64 px`, FP16, `batch_size = 32`, applications gourmandes fermées)** : **`154,72 kimg/h`** (`42,98 img/s`, `23,27 s/kimg`, pic VRAM `5,40 Go`, `0` avertissement), soit un gain réel de **×1,82 (+81,5 %)** par rapport au mode repli (`85,23 kimg/h`, `6,01 Go` VRAM).
- **Note technique conservée** : dans `src/models/stylegan2ada/torch_utils/ops/upfirdn2d.py` (ligne 28), `_init()` omet d'affecter `_inited = True` en cas d'échec (sans impact en mode natif grâce au cache `_cached_plugins` de `custom_ops.py`, mais à garder en tête si le repli devait être réactivé).
- **Mode retenu** : **Mode CUDA natif (Option A2)**, lancé systématiquement avec `call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44` et ajout des dossiers de cache `torch_extensions` à `sys.path` côté script lanceur externe. Le mode repli (`ref`, `85,23 kimg/h`) reste documenté comme solution de secours.
- **Budget retenu / proposé pour le Modèle A (`64 × 64 px`, 4 classes × 100 images = 400 images réelles)** :
  - **Budget de calibration** : **`200 à 400 kimg`** (~1,3 à 2,6 h en mode CUDA natif ; ~2,3 à 4,7 h en repli) pour valider la convergence initiale, la stabilité des pertes, la dynamique ADA (`p`) et la séparation visuelle des 4 classes.
  - **Budget final (plafond maximal)** : **`1 500 à 2 000 kimg`** (~9,7 à 12,9 h cumulées en mode CUDA natif ; ~17,6 à 23,5 h en repli), soit `3 750` à `5 000` passages sur les 400 images réelles — compromis réaliste limitant la mémorisation en régime *few-shot* tout en permettant des comparaisons à budget identique (Modèle A, Modèle B, ablations) avant le jalon de fin de S4.
  - **Fréquence des checkpoints (≥ 1/heure)** : sauvegarde complète (`G`, `D`, `G_ema`, optimiseurs, état ADA, grilles) tous les **`100 kimg`** (~39 min en mode CUDA natif, ou déclencheur horaire explicite `≤ 45 min`), et tous les **`40 à 50 kimg`** (~28 à 35 min) en cas de bascule sur le mode repli.
  - **Critères d'arrêt anticipé** :
    1. Stagnation ou dégradation monotone du KID/FID (évalué strictement hors jeu de test sanctuarisé) sur 3 points d'évaluation consécutifs ;
    2. Divergence numérique (`NaN`/`Inf`) ou *mode collapse* visible sur les grilles conditionnelles ;
    3. Saturation prolongée de la probabilité ADA (`p ≥ 0,85`) accompagnée d'une perte de diversité ;
    4. Chute anormale de la distance perceptuelle au plus proche voisin dans le *train* (indice de mémorisation / recopie) ;
    5. Sélection systématique du **meilleur checkpoint intermédiaire** (hors jeu de test sanctuarisé), jamais aveuglément du dernier.

---

## [2026-12-01] D07 — Acte du mode repli explicite (`ref`) sous Smart App Control et validation du garde-fou

- **Constat de sécurité (bloquant pour le mode natif complet)** : **Windows Smart App Control est activé (`On`)** sur la machine et bloque le chargement de `upfirdn2d_plugin.pyd` (binaire recompilé, non signé : `ImportError: DLL load failed while importing upfirdn2d_plugin: An Application Control policy has blocked this file`). En revanche, `bias_act_plugin.pyd`, déjà présent dans le cache, se charge normalement (`_init() -> True`, `0` avertissement). Tous les `.pyd` ne sont donc pas bloqués, mais l'échec sur `upfirdn2d` empêche un fonctionnement CUDA natif complet.
- **Décision validée** :
  1. **Ne pas désactiver Smart App Control** et ne modifier ni `src/models/stylegan2ada/` ni `custom_ops.py`.
  2. **Mode opérationnel retenu (bascule homogène tout-`ref`, aucun mode hybride)** :
     - `upfirdn2d` = `ref` (blocage Application Control) ;
     - `bias_act` = `ref` (**forcé**, par repli homogène bien que `bias_act_plugin.pyd` soit chargeable).
     - Activé **uniquement de façon explicite** via l'option CLI `--allow-reference-fallback`.
     - Le débit de référence **`85,23 kimg/h`** (`batch_size = 32`, `64 × 64 px`, précision mixte FP16, `6,01 Go` VRAM) a été mesuré en **tout-`ref`** et reste donc la référence valide.
  3. **Conservation du chemin CUDA natif** : le chargeur natif (`src/utils/native_ops.py` + `configs/native_ops.yaml`) est conservé dans le code et documenté, mais **non utilisé / désactivé par défaut** tant que la politique de sécurité Windows ne change pas.
  4. **Garde-fou obligatoire (`src/utils/native_ops.py`)** :
     - Configuration externalisée dans `configs/native_ops.yaml` (racine du cache calculée dynamiquement depuis `%LOCALAPPDATA%`, `python_tag = py311`, `cuda_tag = cu130`, `allow_reference_fallback = false`, `reference_throughput_kimg_per_hour = 85.23`).
     - Tout script d'entraînement ou de mesure doit appeler `ensure_native_ops()` avant de construire le modèle.
     - **Sans `--allow-reference-fallback`** : arrêt immédiat avec `NativeOpsError` (code de sortie `1`, **aucun repli silencieux**).
     - **Avec `--allow-reference-fallback`** : poursuite autorisée avec journalisation obligatoire d'un avertissement `MODE REPLI EXPLICITE` indiquant le débit attendu (`85,23 kimg/h`) et neutralisation en mémoire des tentatives répétées de recompilation (`upfirdn2d._inited = True`).
  5. **Vérification & tests** : script CLI `scripts/check_native_ops.py` validé dans les deux modes (code `1` sans option, code `0` avec `--allow-reference-fallback`, sorties complètes archivées dans `reports/native_ops_check.txt`) et suite unitaire `tests/test_native_ops.py` verte sous `pytest`.
- **Budget Modèle A recalibré sur le débit `ref` (`85,23 kimg/h`, `64 × 64 px`, 4 classes × 100 images = 400 images réelles)** :
  - **Budget de calibration** : **`200 à 400 kimg`** (**~2,3 à 4,7 h**).
  - **Plafond final** : **`1 500 à 2 000 kimg`** (**~17,6 à 23,5 h** cumulées, découpables en sessions grâce aux reprises sur checkpoint).
  - **Fréquence des checkpoints (≥ 1/heure)** : sauvegarde complète (`G`, `D`, `G_ema`, optimiseurs, état ADA, grilles) tous les **`40 à 50 kimg`** (**toutes les ~28 à 35 min**, garantissant ≥ 1,7 checkpoint/heure).
  - **Critères d'arrêt anticipé** (inchangés par rapport à D06) :
    1. Stagnation ou dégradation monotone du KID/FID (évalué strictement hors jeu de test sanctuarisé) sur 3 évaluations consécutives ;
    2. Divergence numérique (`NaN`/`Inf`) ou *mode collapse* visible sur les grilles conditionnelles ;
    3. Saturation prolongée de la probabilité ADA (`p ≥ 0,85`) accompagnée d'une perte de diversité ;
    4. Chute anormale de la distance perceptuelle au plus proche voisin dans le *train* (indice de mémorisation / recopie) ;
    5. Sélection systématique du **meilleur checkpoint intermédiaire** (hors jeu de test sanctuarisé), jamais aveuglément du dernier.
- **Point de propreté noté (non bloquant, non corrigé)** : sous Windows, `Path.resolve()` retourne une lettre de lecteur en majuscule (`C:\...`) alors que `build.ninja` initial (A1) enregistrait la minuscule (`c:\...`), ce qui déclenche une recompilation superflue en mode natif. Consigné pour propreté future ; sans effet sur le mode repli retenu.

### [2026-12-01] Complément D07 — Diagnostic par op et bascule homogène tout-en-`ref` (Option 1)

- **État réel diagnostiqué par op** (processus unique sous `vcvars64.bat -vcvars_ver=14.44`) :
  - `upfirdn2d` : **bloqué** (`_init() -> False`, `_plugin -> None`, `1` avertissement de repli : `ImportError: DLL load failed while importing upfirdn2d_plugin: An Application Control policy has blocked this file`) suite à la recompilation liée à la casse du lecteur (`C:\` vs `c:\`).
  - `bias_act` : **natif chargé** (`_init() -> True`, `bias_act_plugin.pyd`, `0` avertissement).
- **Mode effectif retenu (Option 1 — aucun mode hybride)** : **tout-`ref` par bascule homogène**. En mode `--allow-reference-fallback`, dès qu'au moins une op échoue, les **deux** ops (`upfirdn2d` et `bias_act`) basculent en `ref` afin de préserver la reproductibilité et d'éviter un régime hybride non mesuré.
- **Transparence du reporting** : `src/utils/native_ops.py` et `scripts/check_native_ops.py` séparent désormais l'état **détecté** (`detected`, avant bascule) de l'état **effectif** (`effective`, après bascule homogène), et normalisent la casse des chemins par rapport à `build.ninja` (`ninja: no work to do.` vérifié sans recompilation).
- **Validité du débit et du mode par défaut** : le débit de référence **`85,23 kimg/h`** (`batch_size = 32`, `64 × 64 px`, FP16) reste pleinement valide car il a été mesuré en **tout-`ref`** ; le mode CUDA natif reste **désactivé par défaut** tant que Smart App Control demeure sur `On`.

---

## [2026-12-01] D08 — Périmètre P1, déduplication, partitions figées et règles PlantDoc (Phase 2)

- **Périmètre PlantVillage retenu (Option P1)** : restriction aux **`3 918` images** officiellement présentes dans `data/raw/plantvillage/leaf_grouping/leaf-map.json` (dépôt `spMohanty/PlantVillage-Dataset`, commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`) : `999` `healthy`, `999` `early_blight`, `920` `late_blight`, `1 000` `septoria_leaf_spot`.
  - Les `2 353` images hors JSON (`GH_HL`, `GHLB2`, `JR_Sept.L.S`, `Keller.St_CG`, etc.) sont exclues et tracées dans `data/splits/plantvillage_excluded.csv` (`reason = hors_leaf_map_json`).
  - **Justification** : assure `0 %` de singletons non tracés (`230–250` feuilles physiques officielles de 4 vues par classe) et élimine simultanément les `148` images à fond noir pur qui biaisaient exclusivement `Tomato___Late_blight` hors JSON. Limite documentée : échantillon non aléatoire issu des séries `RS_*` et `Matt.S_CG`.
- **Déduplication & regroupement de partition (Option D2)** :
  - **Déduplication** : `imagehash.phash` (64 bits), *Union-Find* à **`d ≤ 4`**, un représentant déterministe par groupe (`0` image supprimée sur P1).
  - **Groupes de partition (intra-classe strict, aucune fusion entre classes)** : *Union-Find* combinant (1) les identifiants officiels `leaf-map.json`, (2) les surcharges déclaratives de `configs/groupings_overrides.yaml`, et (3) les paires intra-classe à **`pHash d ≤ 6`** (`2` fusions `pHash` : 1 en `late_blight`, 1 en `septoria_leaf_spot`).
  - **Surcharge déclarée (`PV-SEPTORIA-87-88` dans `configs/groupings_overrides.yaml`)** : fusion explicite de `Tomato___Septoria_leaf_spot:::87.0` et `88.0` (`17e3282e-f327-4245-95b1-a4fee7b33838___Matt.S_CG 2619.JPG` et `a11dad0c-2ed0-4d57-bd0b-0b19a0d7f17c___Matt.S_CG 2622.JPG`), vrai doublon de même feuille physique à `d = 8` dû à une erreur de frontière dans `leaf-map.json`. Aucune fusion codée en dur dans `src/data/`.
- **Tailles réelles des partitions PlantVillage (figées dans `data/splits/`)** :
  - Stratification par classe et par **groupes entiers** (`split_seed = 42` dans `configs/seeds.yaml`), cible `38` groupes test / `12` groupes validation :
    - `test.csv` : **616** images (`152` healthy, `152` early_blight, `156` late_blight, `156` septoria — écart de `+2` à `+6` sur la cible nominale `150` dû à la taille 4 ou 8 des groupes entiers).
    - `val.csv` : **192** images (`48` par classe — écart de `-2` sur la cible nominale `50` pour `12` groupes de 4).
    - `train_pool.csv` : **3 110** images (`799` healthy, `799` early_blight, `716` late_blight, `796` septoria).
    - `train_reduced.csv` : **400** images (`100` par classe, tirées dans `train_pool` avec `subsample_seed = 42` — unique entrée réelle du générateur et du classifieur).
- **Écart de taille de test** :
  - Effectifs du split `test` PlantVillage : `healthy = 152`, `early_blight = 152`, `late_blight = 156`, `septoria_leaf_spot = 156` (38 groupes par classe).
  - Cause : tailles multiples de 4 imposées par les groupes officiels de 4 vues par feuille physique (et présence d'un groupe fusionné de taille 8 en `late_blight` et `septoria_leaf_spot`).
  - L'écart de `+6` par rapport à la cible nominale (`150`), soit `+1` au-delà de la tolérance initiale (`±5`) pour `late_blight` et `septoria_leaf_spot`, est explicitement accepté et documenté afin de préserver l'intégrité des groupes entiers.
  - Validation : `48` images par classe (`12` groupes de 4), écart de `-2` par rapport à la cible nominale (`50`), accepté.
- **Contrôle post-partition (partition finale)** :
  - **Bloquant** : `0` paire intra-classe `d ≤ 6` à cheval, `0` groupe officiel à cheval, `0` surcharge à cheval (reproduit automatiquement dans `tests/test_splits.py`).
  - **Informatif** : audit visuel exhaustif des **`88` paires intra-classe `d = 7–10` à cheval** (`9` à `d = 8`, `79` à `d = 10` ; grilles `reports/phash_threshold/final_d2_d7_10_page1.png` à `page8.png`) → **`88 / 88` feuilles physiques distinctes** (`0` vrai doublon).
- **Règles PlantDoc (test externe pur — `data/splits/plantdoc_external.csv`)** :
  - Périmètre `TRAIN + TEST` combinés (colonne `pd_split` conservée pour rapporter aussi `TEST` seul), après déduplication du nom partagé `early-blight-septoria-ls-fig-3.jpg` (copie `TEST` conservée).
  - **H1 (`Tomato leaf`)** : seules les images pures (sans boîte de maladie) sont retenues (`12` images mixtes / `34` boîtes exclues).
  - **Exclusions explicites** :
    - `Basil%2Binfected%2Bby%2BTomato%2BSpotted%2BWilt%2BVirus.jpg` (`2` boîtes) : espèce non tomate (basilic TSWV) ; `mortgage-lifter-yellow-leaves-2.jpg` conservée après contrôle visuel (tomate saine dans les 7 boîtes).
    - `3` paires de doublons exacts (`d = 0`) à labels contradictoires, **toutes copies exclues** (`6` images, `23` boîtes : `MPC105550...`, `b54d0e4002...`, `p1020084s.jpg` / `tomato_late-blight_04_zoom.jpg`).
    - Proximité PlantVillage (`d ≤ 10`) : `3` images entières (`5008922249_880e15c21f.jpg`, `TomatoLateBlightTop.jpg`, `early-blight-or-target-spot-alternaria-solani-lesions-on-a-tomato-BY9J8R.jpg`) + `5` crops post-recadrage exclus (`0` paire PV ↔ PD à `d ≤ 10` vérifié en test).
  - **Recadrage C1** : *clamping* aux bornes image, `min(w, h) ≥ 32 px` (`9` boîtes exclues), `max/min ≤ 3,0` (`10` boîtes exclues), `1` boîte invalide exclue ; carré centré étendu dans l'image sinon réflexion, redimensionnement **Lanczos `64 × 64 px`** dans `data/processed/plantdoc_c1_64/`.
  - **Effectif final PlantDoc** : **`1 178` recadrages** (`350` healthy / `58` gr, `199` early_blight / `82` gr, `210` late_blight / `106` gr, `419` septoria / `142` gr ; `81` crops sur `TEST` seul).
  - **Règle de bootstrap** : les doublons intra-PlantDoc de même label (`d ≤ 4`) partagent un `group_id` commun (`group_source = pHash`), et toutes les boîtes d'une même image partagent le même `group_id`. **Le bootstrap à 95 % s'effectue strictement par `group_id`, jamais par boîte.**

---

## [2026-12-02] D09 — Passage à 5 classes (ajout de TYLCV — Phase 2 v2)

> **Statut de gouvernance** : **Décisions prises par l'équipe en l'absence de retour de l'encadrante dans les délais, à faire valider a posteriori** (concerne la validation experte de la planche PlantVillage TYLCV, l'exclusion déclarative de `tylcv-seminar-1-638.jpg` et `glyphosate.jpg` dans PlantDoc, et le faible effectif résiduel du split `TEST` officiel de PlantDoc pour TYLCV).

- **Classes retenues (5 — remplace les 4 classes de D01)** :
  1. `healthy` (`Tomato___healthy` / `Tomato leaf`)
  2. `early_blight` (`Tomato___Early_blight` / `Tomato Early blight leaf`)
  3. `late_blight` (`Tomato___Late_blight` / `Tomato leaf late blight`)
  4. `septoria_leaf_spot` (`Tomato___Septoria_leaf_spot` / `Tomato Septoria leaf spot`)
  5. **`tylcv`** (`Tomato___Tomato_Yellow_Leaf_Curl_Virus` / `Tomato leaf yellow virus`)
- **Raison du choix de TYLCV** : la phase 2 v1 ne comportant encore aucun modèle entraîné, le passage à 5 classes n'entraîne aucune perte de résultats. TYLCV introduit une pathologie **virale** aux symptômes morphologiques et chromatiques distincts (chlorose internervaire, cloquage, enroulement foliaire) complétant les 3 maladies fongiques (taches/nécroses), tout en étant directement représentée dans PlantVillage (`5 357` images) et PlantDoc (`76` images brutes, `0` image mixte, vérifié dans `reports/tylcv_presence_check.md`).
- **Archivage v1** : les 6 listes de la v1 (4 classes) sont archivées sans modification dans `data/splits/v1/` sous le tag Git `phase2-v1-4classes` (commit `b27b392`, archivage commit `1b5522b`), et `reports/data_card_v1.md` est marquée remplacée par v2.
- **Validation experte TYLCV (PlantVillage)** : acceptée sur la planche de 20 images aléatoires couvertes par `leaf-map.json` (`reports/tylcv_expert_review.png`, `seed = 42`), présentant toutes des symptômes cohérents de TYLCV sur fond studio uniforme (`0` fond noir).
- **Couverture `leaf-map.json` et groupes TYLCV (périmètre P1)** :
  - Sur `5 357` images brutes (`256 × 256` RGB, `0` doublon exact), **`2 738` images (`51,11 %`)** sont couvertes par `leaf-map.json` (`685` groupes officiels : `683` de taille 4 et `2` de taille 3 ; séries `YLCV_GCREC` et `YLCV_NREC`).
  - **`2 619` images (`48,89 %`)** hors `leaf-map.json` (100 % série `UF.GRC_YLCV_Lab`) sont exclues et tracées dans `data/splits/v2/plantvillage_excluded.csv`.
  - Après déduplication `pHash d ≤ 4` intra-classe (`0` supprimée sur P1) et regroupement *Union-Find* (`leaf-map.json` + `configs/groupings_overrides.yaml` + `pHash d ≤ 6` intra-classe : `7` fusions `pHash` dans `tylcv`, `9` au total sur 5 classes), TYLCV compte **`678` groupes de partition** (`671` officiels + `7` `pHash`, tailles `{3: 2, 4: 669, 8: 7}`).
- **Effectifs réels des partitions PlantVillage v2 (figées dans `data/splits/v2/`)** :
  - `train_pool.csv` : **`5 644`** (`799` healthy, `799` early_blight, `716` late_blight, `796` septoria_leaf_spot, `2 534` tylcv).
  - `train_reduced.csv` : **`500`** (`100` par classe, `subsample_seed = 42`).
  - `val.csv` : **`240`** (`48` par classe, `12` groupes/classe ; écart de `-2` sur la cible `50`, accepté).
  - `test.csv` : **`772`** (`152` healthy, `152` early_blight, `156` late_blight, `156` septoria_leaf_spot, `156` tylcv ; `38` groupes/classe ; écart de `+2` à `+6` sur la cible `150` dû aux groupes entiers de 4 et 8 vues, accepté comme en D08).
  - Contrôles post-partition v2 : bloquant = **`0`** violation (`cross_le6 = 0`, `cross_off = 0`, `cross_override = 0`) ; informatif = **`143` paires `d = 7–10` à cheval** (`88` v1 + `55` `tylcv`) toutes inspectées visuellement → **`143 / 143` feuilles physiques distinctes** (`0` vrai doublon, `reports/phash_threshold.md` §8).
- **Exclusions déclaratives et effectifs PlantDoc v2 (`configs/plantdoc_exclusions.yaml` + `data/splits/v2/plantdoc_external.csv`)** :
  - Toutes les exclusions nominatives PlantDoc sont externalisées dans `configs/plantdoc_exclusions.yaml` (aucune codée en dur dans `src/data/prepare_data.py`) :
    1. `tylcv-seminar-1-638.jpg` (`TRAIN` et `TEST`, `10` boîtes) : exclue — diapositive de présentation, fond noir, source non comparable (élimine aussi l'unique fichier partagé `TRAIN`/`TEST` de TYLCV).
    2. `glyphosate.jpg` (`TEST`, `6` boîtes) : exclue — étiquette incertaine, confusion possible avec dégâts d'herbicide.
    3. `Basil%2Binfected%2Bby%2BTomato%2BSpotted%2BWilt%2BVirus.jpg` (`TRAIN`, `2` boîtes) : exclue — espèce non tomate (reprise de D08).
  - Effectifs PlantDoc v2 retenus après recadrage C1 (`64 × 64` Lanczos, `data/processed/plantdoc_c1_64_v2/`) et exclusions (`H1`, `3` paires `d = 0` contradictoires, `4` images + `10` crops à `d ≤ 10` de PlantVillage) :
    - Total : **`1 861` recadrages C1** sur **`468` images uniques** et **`458` groupes** (`110` crops / `42` images sur `TEST` seul).
    - **TYLCV PlantDoc** : **`72` images uniques**, **`689` boîtes C1 valides**, **`71` groupes** (`≥ 20`), dont **`4` images / `29` recadrages** seulement sur le split `TEST` officiel résiduel. L'évaluation externe de TYLCV repose donc presque entièrement sur `TRAIN`, en **F1 macro avec bootstrap 95 % par `group_id`**.
- **Impact sur la configuration et la phase 3 (`c_dim = 5`)** :
  - Aucun fichier YAML existant de `configs/` (`seeds.yaml`, `native_ops.yaml`, `groupings_overrides.yaml`) ne code en dur le nombre de classes ; le code de préparation (`src/data/prepare_data.py`) et les tests (`tests/test_splits.py`) sont passés à `5` classes.
  - **Point à appliquer obligatoirement en phase 3** : configurer la dimension de conditionnement du générateur StyleGAN2-ADA à **`c_dim = 5`** (non modifié en phase 2, sous-module `src/models/stylegan2ada/` strictement intact). Le jeu d'entraînement réel réduit passe de `400` à **`500` images** (`5 × 100`), soit `3 000` à `4 000` passages pour le plafond `1 500–2 000 kimg` (budget D07 conservé).


---

## [2026-12-02] D10 — Modèle A : poste d'entraînement, mode d'ops, hyperparamètres et règles fixés avant le run (Phase 3)

> **Statut** : décisions techniques prises et consignées **avant** le lancement de l'entraînement. Aucune décision réservée à l'encadrante (résolution, nombre de classes) n'est prise ici.

- **Poste** : NVIDIA RTX 4060 Laptop (8 Go VRAM, Windows 11, pilote 616.92), Ryzen 9 7845HX, 32 Go RAM, PyTorch `2.14.1+cu130`. Remplace la RTX 3060 12 Go de D01 pour l'exécution de la phase 3 (résolution, classes et données inchangées).
- **Mode d'ops : repli explicite homogène tout-`ref` (D07)**. `scripts/check_native_ops.py` renvoie `1` : `upfirdn2d_plugin.pyd` et `bias_act_plugin.pyd` sont absents du cache. Contrairement au poste de phase 1, Smart App Control est désactivé (`VerifiedAndReputablePolicyState = 0`) : la cause ici est l'absence de chaîne de compilation (ni MSVC, ni CUDA Toolkit / `nvcc`) et l'absence de droits administrateur pour l'installer. Le repli est lancé uniquement par l'option explicite `--allow-reference-fallback` ; aucune protection n'est contournée et le sous-module reste intact (`d72cc7d`). Conséquence : durée environ ×1,8 plus longue que le natif de D06, sans effet attendu sur la qualité (même calcul).
- **Débit mesuré** (64 × 64, batch 32, FP16, `bgc` p = 0,5, régularisations comprises, `c_dim = 5`) : **88,0 kimg/h** au banc (pic VRAM allouée 5,56 Go, 6,63 Go réservée). Le batch 32 tient dans 8 Go ; il n'est pas réduit.
- **Incompatibilités amont avec PyTorch 2.14, contournées dans `src/training/` sans modifier le sous-module** : `betas=[0, …]` refusé par `Adam` (remplacé par `0.0`) ; `misc.InfiniteSampler.__init__` refusé (séquence réimplémentée, équivalence testée) ; `conv2d_gradfix` / `grid_sample_gradfix` désactivés (amont ne les prend en charge que jusqu'à 1.9, replis identiques, gradients d'ordre 2 vérifiés par `Greg` et `Dreg`).
- **Boucle propre (`src/training/stylegan2ada_trainer.py`)** : `training_loop.py` amont ne sauvegarde ni optimiseurs, ni RNG, ni état ADA fin. Checkpoint complet et atomique (G, D, G_ema, 2 Adam, `p` ADA, `pl_mean`, RNG torch/CUDA/numpy, compteurs, historique) et avance rapide de l'échantillonneur. Hyperparamètres : configuration amont `auto` (voir `configs/model_a.yaml`).
- **Modèle A** : `c_dim = 5`, FP16, batch 32, ADA `bgc` cible 0,6, `mirror = false` (les symétries passent par ADA), `r1_gamma = 0,0256`, graine 42. **Aucun poids préentraîné** n'est chargé dans G ou D.
- **Données** : `data/processed/gan_train_reduced_64_v2.zip` généré depuis `train_reduced.csv` seul (500 images, Lanczos, SHA-256 contrôlés ; `zip_sha256 = 9796f298c48b4499fcaa3f4976fed7ec693ba2b7a37654eb161a3b8550da8a31`). Le chargeur compare l'archive au CSV avant l'entraînement.
- **Budget** : calibration 400 kimg, plafond 2 000 kimg. Checkpoint + grilles tous les 50 kimg (et au plus tard toutes les 50 min).
- **Évaluation intermédiaire** tous les 100 kimg, sur `val.csv` (240 images) seulement : KID, FID (2 400 images générées, 480 par classe), KID par classe, distance LPIPS au plus proche voisin dans `train_reduced`, diversité intra-classe, sonde linéaire Inception apprise sur `train_reduced` (diagnostic de cohérence des classes ; pas le classifieur d'évaluation applicative). FID avec 240 images réelles : valeur de référence relative, biaisée ; le KID est la métrique principale. Référence réelle `train` vs `val` : KID 0,0007, FID 46,5 (plancher lié à la taille d'échantillon).
- **Sélection du meilleur checkpoint** : KID minimal sur `val.csv` (FID en départage), jamais le dernier par défaut. `test.csv` et PlantDoc ne sont pas lus.
- **Arrêt anticipé** (actif après 400 kimg, formalisation des critères D06/D07/D09) : (1) ni le KID ni le FID n'ont amélioré leur minimum antérieur sur 3 évaluations consécutives ; (2) NaN/Inf ; (3) `p ≥ 0,85` sur 3 évaluations et diversité en baisse d'au moins 20 % par rapport à son maximum ; (4) médiane LPIPS (généré → plus proche voisin `train`) < 0,50 × médiane (`val` → plus proche voisin `train`). Le critère visuel (mode collapse) est contrôlé à la main sur les grilles.
- **Réseaux de mesure préentraînés** : Inception-v3 et VGG16-LPIPS NVIDIA (`stylegan2-ada-pytorch`) servent aux métriques uniquement, jamais à une perte, au filtrage ou à l'initialisation de G/D. Empreintes SHA-256 dans `configs/model_a.yaml`.

## [2026-12-03] D11 — Modèle A : fin du run, checkpoint retenu et pause/reprise (Phase 3)

- **Fin** : plafond de 2 000 kimg atteint (19,98 h d'entraînement) ; aucun critère d'arrêt anticipé D10 satisfait. Débit réel moyen 100,1 kimg/h (le 88,0 de D10 est le débit au banc).
- **Checkpoint retenu** : `ckpt-001900.pt` (KID `val` minimal = 0,00726), règle D10 appliquée telle quelle. Les KID de 1 603 à 2 000 kimg sont à égalité au bruit près ; le FID est meilleur à 1 702 kimg.
- **Pause demandée par l'utilisateur** à 1 702,272 kimg, reprise du même checkpoint avec configuration inchangée. Écarts : statistiques ADA entre deux ajustements non sauvegardées ; égalité au bit près non vérifiée ; débit plus bas après la reprise (90,6 contre 102,0 kimg/h), cause non établie.
- **Réservé à l'encadrante** : exploitabilité des images, résolution, nombre de classes, réseaux de mesure (`reports/phase3_point_s4.md`). Rien n'est décidé ici.
