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

## Journal des décisions

Toutes les décisions techniques et scientifiques non triviales sont consignées dans `reports/decisions.md`.
