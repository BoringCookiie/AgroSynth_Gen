# Point de fin de S4 — Modèle A, dossier pour l'encadrante

Constats et options seulement : **aucune décision n'est prise ici**. Détails : [`phase3_rapport_final.md`](phase3_rapport_final.md).

## Constat

2 000 kimg, 19,98 h de GPU, checkpoint retenu 1 900 kimg : KID 0,0073 (réel : 0,0007), FID 58,2 (réel : 46,5), sonde de classe 0,930 (réel : 0,946), diversité intra-classe 82 % de celle du train.

| Question | Observation |
|---|---|
| Feuilles reconnaissables ? | Oui, à 64 px |
| Cinq classes distinctes ? | Oui ; `late_blight` reconnue à 79 %, souvent lue `early_blight` |
| Diversité suffisante ? | Réservée : `healthy` à 69 % du train, poses répétées |
| Mémorisation ? | Pas de copie exacte vue ; images un peu plus proches du train que ne l'est `val` |
| Convergence ? | KID stable (au bruit près) depuis environ 1 600 kimg |

**Avis technique de l'agent** : images utilisables *sous réserves* pour tester leur utilité, ce que seul le classifieur mesurera ; la condition « images non exploitables » ne paraît pas atteinte, mais aucun seuil n'avait été fixé et l'avis d'un expert manque.

## À décider par l'encadrante

1. Les images sont-elles exploitables (planches dans `phase3_model_a/`) ?
2. Si non, quelle option ? (effets attendus, non mesurés)

| Option | Pour | Contre |
|---|---|---|
| Garder 64 px et 5 classes | protocole inchangé, résultats présents | faible diversité de `healthy` conservée |
| Réduire la résolution (32 px) | calcul plus léger | lésions fines perdues ; PlantDoc C1 (64 px) à retraiter ; run à refaire |
| Réduire le nombre de classes | supprime une confusion (ex. `late_blight`) | change D09 et la comparabilité ; run à refaire |

3. Le recours à Inception/VGG préentraînés pour mesurer (jamais pour entraîner) est-il accepté ?
4. Points D09 en attente : planche TYLCV, exclusions PlantDoc, TYLCV du `TEST` PlantDoc réduit à 4 images.
