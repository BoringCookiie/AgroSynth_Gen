# Journal des décisions — AgroSynth Gen

Ce document consigne toute décision technique, méthodologique ou architecturale non triviale prise au cours du projet.

---

## [2026-11-27] D01 — Paramètres expérimentaux figés par le groupe (Phase 1)

- **Résolution** : `64 × 64 px`
- **Espèce** : `tomate`
- **Classes** : `4` (1 classe saine + 3 classes de maladies, à confirmer après inspection réelle du jeu de données en phase 2)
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
