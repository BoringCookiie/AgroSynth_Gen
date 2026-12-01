# AgroSynth Gen

Projet de recherche et d'ingénierie en IA générative visuelle visant à évaluer rigoureusement l'**utilité applicative** d'images synthétiques générées par **StyleGAN2-ADA** (entraîné depuis zéro en régime *few-shot*) pour la classification de maladies foliaires de la tomate.

## Paramètres figés (Phase 1)

| Paramètre | Valeur |
| :--- | :--- |
| Résolution | 64 × 64 px |
| Espèce | Tomate |
| Nombre de classes | 4 (1 saine + 3 maladies, à confirmer en phase 2) |
| Régime réduit | 100 images réelles par classe |
| Environnement | Local, GPU NVIDIA RTX avec CUDA |

## Contraintes méthodologiques

- **Zéro poids préentraînés** pour le générateur (StyleGAN2-ADA conditionnel entraîné *from scratch*).
- **Partitions figées avant toute génération**, précédées d'une déduplication par hachage perceptuel.
- **Test sanctuarisé** : aucun usage dans l'entraînement, la sélection d'hyperparamètres ou le réglage de seuils.
- **Étanchéité perte / évaluation** : un réseau utilisé dans une fonction de perte ne sert jamais à l'évaluation.
- **Réseaux auxiliaires** : entraînés uniquement sur le *train*, gelés et systématiquement ablatés.
- **Protocole statistique** : au moins 3 graines pour le classifieur, intervalles de confiance bootstrap à 95 %, comparaisons à budget identique et au moins deux ratios synthétique/réel.
- **Résilience calcul** : précision mixte et checkpoints au moins toutes les heures.

## Arborescence

```text
.
├── configs/          # Configurations YAML (dont seeds.yaml)
├── data/
│   ├── raw/          # Données brutes (non versionnées)
│   ├── processed/    # Données nettoyées et sous-ensembles (non versionnés)
│   └── splits/       # Listes train/val/test figées (versionnées)
├── src/
│   ├── data/         # Préparation, déduplication, partition
│   ├── models/       # StyleGAN2-ADA et composants
│   ├── training/     # Boucles d'entraînement
│   ├── evaluation/   # Classifieur et métriques
│   └── utils/        # Graines, logs, checkpoints
├── experiments/      # Sorties par run (non versionnées)
├── reports/          # Décisions, data card, vérifications et rapports
├── scripts/          # Points d'entrée CLI
├── tests/            # Tests unitaires et contrôles de fuite
├── environment.yml   # Dépendances Python épinglées
└── README.md
```

## Procédure de lancement et garde-fou CUDA (D07)

Sur ce poste Windows, **Smart App Control est activé (`On`)** et bloque le chargement de `upfirdn2d_plugin.pyd` (binaire recompilé, non signé) ; `bias_act_plugin.pyd` se charge, mais le projet applique une **bascule homogène tout-`ref`** (aucun mode hybride). Par décision validée (`reports/decisions.md`, entrée `D07`), la politique de sécurité Windows n'est pas modifiée :
- **Mode opérationnel recommandé et retenu** : **repli PyTorch explicite tout-`ref` (`85,23 kimg/h` à `64 × 64 px`, `batch_size = 32`, FP16)**, activé volontairement via `--allow-reference-fallback`.
- **Mode CUDA natif *(désactivé par défaut)*** : conservé dans le code (`src/utils/native_ops.py`, `configs/native_ops.yaml`) et documenté, mais non utilisé tant que la politique Smart App Control ne change pas (le sous-module `src/models/stylegan2ada/` reste strictement intact).
- **Garde-fou obligatoire** : tout script d'entraînement ou de mesure appelle `ensure_native_ops()` avant de construire le modèle. Sans `--allow-reference-fallback`, l'exécution s'arrête immédiatement en code `1` (aucun repli silencieux) ; avec `--allow-reference-fallback`, un avertissement `MODE REPLI EXPLICITE` indiquant le débit attendu (`85,23 kimg/h`) est journalisé dans le run.

1. **Lancement recommandé — vérification en mode repli explicite (`--allow-reference-fallback` → code `0`)** :
   ```powershell
   cmd /c 'set "PATH=%CD%\.venv\Scripts;%PATH%" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 && .\.venv\Scripts\python.exe scripts\check_native_ops.py --allow-reference-fallback'
   ```
2. **Mode CUDA natif *(désactivé par défaut — test du garde-fou sans option → code `1` sous Smart App Control)*** :
   ```powershell
   cmd /c 'set "PATH=%CD%\.venv\Scripts;%PATH%" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 && .\.venv\Scripts\python.exe scripts\check_native_ops.py'
   ```
3. **Configuration** : les chemins du cache (`%LOCALAPPDATA%` par défaut), les tags (`py311`, `cu130`) et le débit de référence sont définis dans `configs/native_ops.yaml`.
4. **Exécuter les tests unitaires** :
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/
   ```

## Journal des décisions

Toutes les décisions techniques et scientifiques non triviales sont consignées dans `reports/decisions.md`.
