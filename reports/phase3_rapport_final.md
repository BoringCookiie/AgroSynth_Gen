# Phase 3 — Modèle de référence A : rapport final (2026-12-03)

Toutes les valeurs viennent du run `model_a_ref_seed42` ; source machine : [`phase3_model_a/final_evaluation.json`](phase3_model_a/final_evaluation.json). Point S4 et dossier pour l'encadrante : [`phase3_point_s4.md`](phase3_point_s4.md).

## 1. Conclusion

- Modèle A entraîné **from scratch jusqu'au plafond prévu, 2 000 kimg** ; aucun critère d'arrêt anticipé D10 atteint.
- Checkpoint retenu selon D10 (KID minimal sur `val`) : **`ckpt-001900.pt`** (1 900,672 kimg).
- Feuilles reconnaissables, cinq classes distinctes. **Réserves** : diversité réduite (surtout `healthy`), confusion `late_blight` → `early_blight`, génération plus proche du train que ne l'est `val`.
- Aucun seuil d'« exploitabilité » n'était fixé avant le run : ce jugement reste à valider par l'encadrante. Ni la résolution ni le nombre de classes n'ont été modifiés.

## 2. Travail réalisé

Archive d'entraînement déterministe (500 images), boucle avec checkpoints complets et reprise, évaluateur, superviseur, tests (commit `b77da1f`) ; run complet ; évaluation finale (`scripts/evaluate_model_a.py`). Protocole et hyperparamètres : `configs/model_a.yaml` (inchangé pendant le run) et D10.

## 3. Déroulement et temps GPU

| | Valeur |
|---|---|
| Session 1 | 2 déc. 20:07 → 3 déc. 12:55 (0 → 1 702,272 kimg), 102,0 kimg/h |
| Session 2 (reprise) | 3 déc. 13:40 → 16:58 (→ 2 000 kimg), 90,6 kimg/h |
| **Temps d'entraînement réel** | **19,98 h** (100,1 kimg/h en moyenne) |
| Évaluations / écriture des checkpoints | 6,5 min / 19 s |
| Progression perdue | 0 kimg (quelques secondes de calcul non journalisées à l'arrêt) |
| VRAM max allouée / réservée | 6,50 / 7,05 Go |
| Puissance moyenne / température max | 74,6 W / 71 °C |

Les bancs d'essai, le test de reprise et l'évaluation finale (environ 3 min) ne sont pas comptés.

**Écarts liés à la reprise** :
- l'arrêt a été demandé par l'utilisateur et fait juste après l'écriture de `ckpt-001702.pt` (contenu, CRC et rechargement vérifiés ; SHA-256 recontrôlé avant reprise) ;
- les statistiques ADA accumulées entre deux ajustements ne sont pas dans le checkpoint ;
- l'égalité au bit près avec un run ininterrompu **n'a pas été vérifiée** ;
- la session 2 est environ 11 % plus lente ; cause non établie (GPU à 54–58 °C lors d'un relevé).

Pertes, `p` et métriques ne montrent pas de rupture visible à la reprise ([courbes](phase3_model_a/curves.png)) ; il n'y a pas de run témoin.

## 4. Résultats sur `val` (2 400 images générées, graine 42)

| kimg | p ADA | KID | FID | Sonde | NN/val | Diversité / train |
|---:|---:|---:|---:|---:|---:|---:|
| 103,2 | 0,087 | 0,1617 | 188,1 | 0,413 | 1,121 | 0,454 |
| 202,4 | 0,110 | 0,0899 | 131,4 | 0,596 | 1,038 | 0,515 |
| 301,6 | 0,131 | 0,0659 | 108,6 | 0,799 | 0,993 | 0,555 |
| 400,8 | 0,144 | 0,0365 | 83,6 | 0,811 | 0,942 | 0,679 |
| 503,9 | 0,164 | 0,0397 | 86,3 | 0,787 | 0,969 | 0,757 |
| 603,1 | 0,190 | 0,0337 | 81,5 | 0,784 | 0,970 | 0,755 |
| 702,3 | 0,204 | 0,0245 | 74,9 | 0,863 | 0,933 | 0,763 |
| 801,5 | 0,232 | 0,0159 | 65,5 | 0,850 | 0,933 | 0,748 |
| 900,7 | 0,255 | 0,0179 | 65,0 | 0,849 | 0,925 | 0,752 |
| 1003,9 | 0,275 | 0,0160 | 61,7 | 0,889 | 0,892 | 0,759 |
| 1103,1 | 0,297 | 0,0131 | 62,5 | 0,881 | 0,896 | 0,763 |
| 1202,3 | 0,317 | 0,0120 | 62,5 | 0,903 | 0,910 | 0,790 |
| 1301,5 | 0,338 | 0,0116 | 59,0 | 0,928 | 0,917 | 0,776 |
| 1400,7 | 0,361 | 0,0113 | 59,5 | 0,930 | 0,901 | 0,792 |
| 1503,9 | 0,382 | 0,0091 | 57,2 | 0,903 | 0,899 | 0,809 |
| 1603,1 | 0,396 | 0,0078 | 55,9 | 0,883 | 0,896 | 0,815 |
| 1702,3 | 0,422 | 0,0077 | **54,8** | **0,943** | 0,894 | 0,802 |
| 1801,5 | 0,439 | 0,0074 | 56,8 | 0,940 | 0,922 | 0,823 |
| **1900,7** | 0,449 | **0,00726** | 58,2 | 0,930 | 0,912 | 0,824 |
| 2000,0 | 0,471 | 0,0074 | 56,4 | 0,913 | 0,919 | **0,829** |
| *Réel train vs val* | – | *0,0007* | *46,5* | *0,946* | *1* | *1* |

**La sélection est presque une égalité** : de 1 603 à 2 000 kimg, les KID diffèrent de moins de 0,0006, alors que l'écart-type de sous-échantillonnage est de 0,0007 à 0,0009. Le choix de 1 900 applique la règle fixée à l'avance ; il ne prouve pas que ce checkpoint est meilleur que ses voisins. Le FID y est même plus élevé (58,2 contre 54,8 à 1 702).

Contrôle avec d'autres graines de génération (même `val`) :

| Checkpoint | KID (graines 42 / 123 / 456) | FID |
|---|---|---|
| `ckpt-001900` (retenu) | 0,00726 / 0,00684 / 0,00716 | 58,2 / 57,1 / 57,7 |
| `ckpt-002000` (dernier) | 0,00744 / 0,00740 / 0,00761 | 56,4 / 56,0 / 56,4 |

La graine 42 redonne exactement le KID journalisé. `val` a servi à choisir : ces valeurs sont légèrement optimistes. Le FID (240 images réelles) est biaisé et seulement relatif.

## 5. Qualité par classe (`ckpt-001900`, graine 42)

| Classe | KID | KID réel train/val | Sonde (sur 480) | Diversité LPIPS | Diversité train | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| healthy | 0,0163 | 0,0026 | 480 | 0,308 | 0,447 | **0,69** |
| early_blight | 0,0231 | 0,0050 | 441 | 0,463 | 0,526 | 0,88 |
| late_blight | 0,0285 | 0,0003 | **377** (85 vues `early_blight`) | 0,483 | 0,564 | 0,86 |
| septoria_leaf_spot | 0,0274 | 0,0081 | 462 | 0,447 | 0,511 | 0,88 |
| tylcv | 0,0133 | 0,0052 | 472 | 0,378 | 0,474 | 0,80 |

KID par classe sur 48 images réelles : très bruité. La sonde, apprise sur les mêmes 500 images que le GAN, peut être optimiste. Elle confond aussi ces deux classes sur le réel (4 `late_blight` de `val` sur 48).

Lecture visuelle ([échantillon aléatoire](phase3_model_a/samples_best_random.png), [réel](phase3_model_a/samples_real_train.png), grilles `grid-*.png`) :
- silhouettes, nervures, ombres et lésions plausibles à 64 px, évolution nette entre 400 et 1 900 kimg ;
- `healthy` : poses quasi identiques répétées, compatible avec un **effondrement de modes partiel** ;
- `late_blight`, `early_blight`, `tylcv` : mêmes gabarits repris avec des variations de couleur ; quelques formes incohérentes et fragments de feuille récurrents dans les coins ;
- examen fait par l'agent, non par un expert en phytopathologie.

## 6. Mémorisation

2 400 images (graine 123) contre `train_reduced` **et ses miroirs**, LPIPS ; référence : `val` contre les mêmes images.

| | min | 1 % | 5 % | médiane |
|---|---:|---:|---:|---:|
| Généré → train | 0,214 | 0,249 | 0,274 | 0,320 |
| Val → train | 0,252 | 0,275 | 0,305 | 0,354 |

- 5,4 % des images générées sont plus proches du train que le 1er centile de `val` ; 1,2 % sont sous le minimum de `val` (minimum calculé sur 240 images seulement, contre 2 400 générées).
- Médiane généré → `val` : 0,360 (train → `val` : 0,378). À effectif réel égal (240 images), généré → train vaut 0,339 : les images sont **modérément plus proches du train que de `val`**.
- Sur la [planche des plus proches voisins](phase3_model_a/nearest_neighbours.png) (5 plus proches et 5 au hasard par classe), les paires se ressemblent en pose et fond, mais contours et lésions diffèrent : **aucune copie exacte constatée**. Cela n'exclut pas une mémorisation partielle, notamment pour `tylcv` (distance minimale).
- Images réelles distinctes servant de plus proche voisin, pour 480 générées : healthy 28, early_blight 72, late_blight 68, septoria 62, tylcv 55 (sans référence réelle de même taille).
- Critère D10 (ratio < 0,50) jamais approché : minimum du run 0,892.

## 7. Décisions, difficultés, solutions

- Mode `ref` homogène explicite (pas de compilateur ni de droits administrateur) ; aucune protection contournée.
- Incompatibilités amont avec PyTorch 2.14 (`Adam`, `InfiniteSampler`, `gradfix`) contournées dans `src/training/`, sous-module intact (`d72cc7d`).
- Boucle propre, car l'amont ne sauvegarde ni optimiseurs ni RNG.
- Des empreintes SHA-256 non vérifiées, écrites d'abord par erreur, ont été remplacées avant le run par celles des fichiers réellement téléchargés.
- Pas d'arrêt à la demande dans le Trainer : la pause a attendu un checkpoint périodique.

## 8. Vérifications

`pytest` : 32 réussis. `download_data.py --verify-only` : 9 017 références, 0 écart (contrôle d'empreintes seulement). Splits inchangés ; `test.csv` et PlantDoc jamais utilisés par l'entraînement, la sélection ou les métriques. `evaluate_model_a.py` n'a pas de test unitaire dédié.

## 9. Limites

Un seul run et une seule graine d'entraînement ; `val` petit (240 images) et utilisé pour la sélection ; Inception/VGG préentraînés ImageNet servant **uniquement à mesurer** (à faire valider) ; KID non plafonné par un critère de plateau formel ; reprise non équivalente au bit près ; utilité applicative non mesurée : classifieurs, Modèle B et évaluations sur `test`/PlantDoc ne font pas partie de cette mission.

## 10. Livrables et conservation

Versionnés : code, configuration, tests, D10-D11, ce rapport, le point S4, `reports/phase3_model_a/`. Locaux seulement (non versionnés, **sans copie de sauvegarde**) : `experiments/model_a_ref_seed42/` (tous les checkpoints, journaux, grilles).

SHA-256 : `ckpt-001900.pt` `9c07099e88ced15c34e5d4bf860a0c801001a21677bd9d63aa3526e477a871b5` ; `ckpt-002000.pt` `bdbf52431cbf1c2cb834a318763ea56b97611bb021df29b9daed0796a1df2ad2`.
