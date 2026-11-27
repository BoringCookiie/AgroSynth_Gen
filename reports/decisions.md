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
