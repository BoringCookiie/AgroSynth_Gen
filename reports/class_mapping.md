# Correspondance des classes PlantVillage → PlantDoc et proposition de recadrage — Phase 2

- **Date** : 2026-12-01
- **Statut** : **EN ATTENTE DE VALIDATION (STOP étape 2 : ambiguïté classe saine + STOP étape 3 : règle de recadrage PlantDoc)**

---

## 1. Tableau de correspondance PlantVillage → PlantDoc

Toutes les 3 maladies cibles (`Early blight`, `Late blight`, `Septoria leaf spot`) disposent d'un équivalent direct dans PlantDoc. La classe saine dispose également d'un équivalent nommé (`Tomato leaf`), mais présente des **ambiguïtés documentées ci-dessous**.

| Classe canonique (projet) | Nom exact PlantVillage (`raw/color`) | Nb images PV | Nom exact PlantDoc (Object Detection) | Nb images PD (TRAIN / TEST) | Nb boîtes PD (TRAIN / TEST) | Différences de prise de vue & biais relevés |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `healthy` | `Tomato___healthy` | 1 591 | `Tomato leaf` | 72 (64 / 8) | 396 (369 / 27) | PV : feuille isolée posée à plat sur fond studio gris uniforme (`256×256`).<br>PD : plantes en champ/serre multi-feuilles (moy. `5,5` boîtes/image), **26,4 % d'images sur fond blanc/stock**, **12 images mixtes avec maladies** (`34` boîtes), **2 noms de fichiers suspects** (voir §2). |
| `early_blight` | `Tomato___Early_blight` | 1 000 | `Tomato Early blight leaf` | 90 (81 / 9) | 214 (195 / 19) | PV : feuille unique centrée, éclairage contrôlé, fond gris.<br>PD : 100 % fonds naturels complexes (terre, tiges, autres feuilles), occlusions, éclairage extérieur variable, symptômes à différents stades. |
| `late_blight` | `Tomato___Late_blight` | 1 909 | `Tomato leaf late blight` | 112 (102 / 10) | 221 (207 / 14) | PV : feuille unique, fond gris (89,5 %) ou **fond noir pur (7,8 %, 148 images)**.<br>PD : 98,2 % fonds naturels, grandes lésions souvent sur feuillage dense ou tiges, boîtes plus grandes (médiane `251 px`). |
| `septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | 1 771 | `Tomato Septoria leaf spot` | 151 (140 / 11) | 436 (412 / 24) | PV : feuille unique centrée, petites taches bien visibles à `256×256`.<br>PD : 93,4 % fonds naturels, taches parfois très fines risquant de s'atténuer fortement lors du passage à `64 × 64 px`. |
| `tylcv` *(ajout v2 — D09)* | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5 357 *(2 738 P1)* | `Tomato leaf yellow virus` | 72 retenues après exclusions (68 / 4)<br>*(75 brutes : 69 / 6)* | 689 boîtes C1 retenues (660 / 29)<br>*(829 brutes)* | PV : feuille isolée sur fond gris uniforme (`0` fond noir), symptômes nets d'enroulement/cloquage et chlorose internervaire (`51,1 %` couvert par `leaf-map.json`, `2 619` `UF.GRC_YLCV_Lab` exclues hors P1).<br>PD : `96 %` fonds naturels en champ/serre, très forte densité de petites boîtes par image (médiane `65 px`, ~10 boîtes/image) ; **2 exclusions déclaratives** (`configs/plantdoc_exclusions.yaml`) : `tylcv-seminar-1-638.jpg` (diapositive fond noir, TRAIN+TEST) et `glyphosate.jpg` (étiquette douteuse herbicide, TEST), en attente de confirmation de l'encadrante. **0 image mixte** (règle H1 non nécessaire pour cette classe). |

> **Note v2 (D09)** : Le périmètre passe de 4 à **5 classes** avec l'ajout de `tylcv` (`Tomato Yellow Leaf Curl Virus`). **Aucune image mixte** n'a été détectée pour `Tomato leaf yellow virus` dans PlantDoc (`0` image co-annotée avec une autre classe), si bien que la règle H1 (filtrage des images mixtes appliqué à `Tomato leaf`) n'est pas nécessaire pour `tylcv`.
> **Classes tomate hors périmètre (5 classes figées v2)** : `Bacterial spot`, `Leaf Mold`, `Mosaic virus`, `Spider mites` (seulement 2 boîtes dans PlantDoc), `Target Spot` (absente de PlantDoc).

---

## 2. Alerte STOP (Étape 2) — Ambiguïté de la classe saine (`Tomato leaf`) dans PlantDoc

Même si `Tomato leaf` est officiellement la classe saine dans la nomenclature PlantDoc (cohérente avec `Apple leaf`, `Potato leaf`, `Peach leaf`, etc.), l'inspection réelle révèle **quatre sources d'ambiguïté / bruit** à valider avant de figer le test externe :

1. **Co-occurrence avec des maladies (12 images `TRAIN`, `34` boîtes `Tomato leaf` sur `396`)** :
   - 12 photographies de plants malades (`early_blight_tomato.jpg`, `late_blight_tomato_leaf4x1200.jpg`, `Diseased-Tomato-Plant.jpg`, `dscn3168.jpg`, `20020531-early%20blight...jpg`, `Bacterial-leaf-spot-transplants1.jpg`, etc.) contiennent à la fois des boîtes de maladie et des boîtes annotées `Tomato leaf` (feuilles non symptomatiques sur un plant malade, ou incertitude d'annotation).
   - Aucune de ces 12 images mixtes ne se trouve dans le split `TEST` de PlantDoc (`TEST` n'a que 8 images pures / 27 boîtes).
2. **Erreurs manifestes d'annotation dans 2 images « pures » de `TRAIN`** :
   - `TRAIN/Basil%2Binfected%2Bby%2BTomato%2BSpotted%2BWilt%2BVirus.jpg` : basilic infecté par TSWV (espèce et statut sanitaire erronés).
   - `TRAIN/mortgage-lifter-yellow-leaves-2.jpg` : feuilles jaunissantes.
3. **Biais de fond blanc spécifique à `Tomato leaf`** :
   - **`19 / 72` images (`26,4 %`)** de `Tomato leaf` sont des photos de banque d'images sur fond blanc uniforme, contre `0 %` pour `Early blight`, `0,9 %` pour `Late blight` et `4,6 %` pour `Septoria`. Un classifieur entraîné sur les fonds uniformes de PlantVillage pourrait donc artificiellement mieux classer `Tomato leaf` sur PlantDoc uniquement à cause de ces fonds blancs.
4. **Effectif très faible dans `PlantDoc TEST` seul** :
   - Si l'on se restreint au split `TEST` officiel de PlantDoc, on ne dispose que de **8 à 11 images** (**14 à 27 boîtes**) par classe, ce qui donne des intervalles de confiance bootstrap à 95 % très larges.
   - Puisque PlantDoc n'est **jamais utilisé pour l'entraînement ni pour la sélection d'hyperparamètres** (test externe pur), l'utilisation conjointe de `PlantDoc TRAIN + TEST` (en dédupliquant le fichier partagé `early-blight-septoria-ls-fig-3.jpg`) fait passer l'effectif à **72 à 151 images** (**214 à 436 boîtes**) par classe.

---

## 3. Proposition explicite de règle de recadrage PlantDoc (STOP — Étape 3, NON APPLIQUÉE)

Aucune image PlantDoc n'a été recadrée à ce stade. Voici la règle proposée à valider avant exécution :

### Règle proposée (R-PD1)
1. **Périmètre PlantDoc pour le test externe** :
   - **Proposition (recommandée)** : utiliser **`TRAIN + TEST` combinés** (après déduplication exacte/nom du fichier partagé `early-blight-septoria-ls-fig-3.jpg`), car PlantDoc n'intervient jamais dans l'entraînement ni dans la validation ; cela fournit **~210 à 430 recadrages par classe** au lieu de 14–27.
   - *Alternative* : restreindre à `TEST` seul (14–27 boîtes/classe) ou conserver une colonne `pd_split` dans le CSV pour pouvoir rapporter les deux scores (`global` et `TEST seul`).
2. **Unité d'extraction et label** :
   - **Un recadrage par boîte englobante annotée**, portant le **label de la boîte** (mappé vers `{healthy, early_blight, late_blight, septoria_leaf_spot}`).
   - **Clamping** des coordonnées aux bornes réelles de l'image `[0, W] × [0, H]` avant découpe (3 boîtes dépassent de 1–2 px).
3. **Exclusion des boîtes trop petites (seuil chiffré)** :
   - Exclure toute boîte dont **`min(largeur, hauteur) < 32 px`** (soit moins de la moitié de la résolution cible `64 × 64 px`, évitant un sur-échantillonnage > 2× destructeur).
   - *Impact chiffré (`TRAIN + TEST`)* : exclut seulement **10 boîtes sur 1 267 (0,8 %)** — `0` Early blight, `0` Late blight, `3` Septoria, `7` Tomato leaf.
   - *(Alternative plus stricte `min(w, h) < 48 px` : 48 boîtes exclues ; `< 64 px` : 100 boîtes exclues.)*
4. **Exclusion des ratios extrêmes** :
   - Exclure toute boîte dont le ratio d'aspect **`max(w, h) / min(w, h) > 3,0`** (exclut **11 boîtes sur 1 267**, évitant une forte distorsion géométrique en `64 × 64 px`).
5. **Mise au format carré `64 × 64 px`** :
   - **Proposition** : recadrage carré centré sur la boîte (extension du petit côté dans l'image si disponible, ou *letterbox* / padding bord par réflexion si proche du bord) puis redimensionnement bicubique/Lanczos à `64 × 64 px`, afin de préserver les proportions naturelles des feuilles et des lésions.
   - *Alternative* : redimensionnement direct de la boîte brute en `64 × 64 px` (même distorsion que le *resize* standard).
6. **Traitement de l'ambiguïté de `Tomato leaf` (à trancher)** :
   - **Option H1 (règle objective sans curation manuelle)** : conserver toutes les boîtes `Tomato leaf` issues d'**images pures** (images ne contenant aucune boîte de maladie, soit **60 images / 362 boîtes** avant filtres de taille), en excluant objectivement les **34 boîtes `Tomato leaf` issues des 12 images mixtes de plants malades**. Les éventuels labels bruités restants (ex. les 2 noms suspects) sont conservés tels quels et documentés honnêtement comme limite connue de PlantDoc dans la *Data Card* (zéro filtrage manuel subjectif).
   - **Option H2 (PlantDoc brut sans filtre inter-classes)** : conserver aussi les 34 boîtes issues des 12 images mixtes (en faisant confiance au label de chaque boîte individuelle) et tout documenter en limite connue.

### Effectifs estimés sous la règle proposée (R-PD1 + Option H1, `min(w,h) ≥ 32 px`, `ratio ≤ 3,0`)
- `healthy` (`Tomato leaf`, images pures) : **~353 boîtes** (60 images)
- `early_blight` (`Tomato Early blight leaf`) : **~210 boîtes** (90 images)
- `late_blight` (`Tomato leaf late blight`) : **~220 boîtes** (112 images)
- `septoria_leaf_spot` (`Tomato Septoria leaf spot`) : **~429 boîtes** (151 images)
- **Total test externe PlantDoc** : **~1 212 recadrages** (avec colonne `pd_split` conservée pour traçabilité).
