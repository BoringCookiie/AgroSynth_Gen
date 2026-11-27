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
