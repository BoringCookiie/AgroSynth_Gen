# Inventaire des données brutes — Phase 2

- **Date** : 2026-12-01
- **Emplacement local (non versionné)** : `data/raw/` (exclu par `.gitignore`)
- **Espèce cible** : Tomate (`Solanum lycopersicum`)
- **Classes cibles (4)** : saine (`healthy`), `Early blight`, `Late blight`, `Septoria leaf spot`

---

## 1. Sources téléchargées

| Jeu de données | Dépôt officiel | Commit SHA | Licence | Périmètre téléchargé |
| :--- | :--- | :---: | :--- | :--- |
| **PlantVillage** (`raw/color`) | `https://github.com/spMohanty/PlantVillage-Dataset` | `7f7ecc7` | Accès ouvert recherche (Mohanty et al., 2016) | Sous-ensemble tomate (4 classes cibles via *sparse-checkout*) |
| **PlantDoc** (Object Detection) | `https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset` | `4730a23` | CC BY 4.0 (Singh et al., CoDS-COMAD 2020) | Dépôt complet cloné ; 746 images tomate extraites (0 manquante, 0 corrompue) |

> **Note technique Windows (PlantDoc)** : 20 fichiers image du sous-ensemble tomate contenaient le caractère `?` dans leur nom d'origine (URL *scrapées*, interdit sur NTFS). Les 746 images tomate ont été extraites directement depuis les blobs Git vers `data/raw/plantdoc/tomato_images/{TRAIN,TEST}/` avec une table de correspondance déterministe (`data/raw/plantdoc/tomato_filename_map.csv`) — aucune image perdue.

---

## 2. Inventaire — PlantVillage (`raw/color/`, 4 classes tomate retenues)

Le dépôt `spMohanty/PlantVillage-Dataset` contient 10 classes tomate au total ; les 4 classes cibles sont toutes présentes et intactes (`0` image corrompue).

| Classe PlantVillage | Nb images | Résolutions (W×H) | Format / Mode | Types de fonds (analyse des 4 coins) | Versions augmentées (rotations / miroirs / fonds modifiés) | Doublons exacts (SHA-256 / pHash `d=0`) |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| `Tomato___healthy` | **1 591** | 100 % `256 × 256` | JPEG / RGB | **Uniforme studio** : 1 585 gris/neutre (99,6 %), 0 noir, 6 coloré/autre | **0** rotation (90°/180°/270°), **0** miroir (flipLR/TB), **0** motif d'augmentation dans les noms | 6 / 6 |
| `Tomato___Early_blight` | **1 000** | 100 % `256 × 256` | JPEG / RGB | **Uniforme studio** : 997 gris/neutre (99,7 %), 0 noir, 3 coloré/autre | **0** rotation, **0** miroir, **0** motif d'augmentation dans les noms | 0 / 0 |
| `Tomato___Late_blight` | **1 909** | 100 % `256 × 256` | JPEG / RGB (`1 .jpeg`) | **Uniforme studio + fond noir** : 1 709 gris/neutre (89,5 %), **148 noir/segmenté (7,8 %)**, 52 coloré/autre | **0** rotation, **0** miroir ; **biais de fond modifié** : 148 images sur fond noir pur présentes **uniquement** dans cette classe | 8 / 8 |
| `Tomato___Septoria_leaf_spot` | **1 771** | 100 % `256 × 256` | JPEG / RGB | **Uniforme studio** : 1 630 gris/neutre (92,0 %), 0 noir, 141 coloré/autre (carton/ombre) | **0** rotation, **0** miroir, **0** motif d'augmentation dans les noms | 0 / 0 |
| **Total (4 classes)** | **6 271** | `256 × 256` | JPEG / RGB | Très majoritairement **uniforme de laboratoire** (sat. médiane coins `0,107–0,130`) | **Aucune pré-augmentation synthétique** (contrairement aux copies Kaggle augmentées) ; **148 fonds noirs** concentrés sur `Late_blight` | **14 / 14** |

### Points notables (PlantVillage)
- **Absence de pré-augmentation** : aucune image n'est une rotation exacte ou un miroir exact d'une autre dans la même classe (`0` match `d=0` sur les 5 transformations diédrales testées). Des quasi-doublons (prises multiples d'une même feuille sous angle légèrement différent) peuvent néanmoins exister et seront détectés à l'étape 4 (hachage perceptuel `pHash` + *union-find*).
- **Biais potentiel de fond (`Late_blight`)** : `148` images (`7,8 %`) de `Tomato___Late_blight` possèdent un fond noir pur (0 dans les 3 autres classes). Ce biais devra être documenté dans la *Data Card* et surveillé lors de l'analyse des erreurs.
- **Marge pour les splits figés** : la classe la plus petite (`Tomato___Early_blight`, `1 000` images) offre une marge confortable pour `150` test + `50` validation + `≥ 100` train réduit (`300` images minimum requises avant regroupement par quasi-doublons).

---

## 3. Inventaire — PlantDoc (Object Detection, sous-ensemble tomate)

Le dépôt contient `8 921` annotations (`8 469` TRAIN, `452` TEST) sur `29` classes dont `9` classes tomate (`2 932` boîtes sur `746` images uniques). Les **4 classes correspondant aux cibles** sont détaillées ci-dessous :

| Classe PlantDoc | Images uniques (TRAIN / TEST) | Boîtes annotées (TRAIN / TEST) | Résolutions images (W × H, min..max, méd.) | Types de fonds (analyse des coins) | Versions augmentées / anomalies | Boîtes hors bornes / invalides |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: |
| `Tomato leaf` *(saine)* | **72** (64 / 8) | **396** (369 / 27) | W: `236..4000` (méd `1118`)<br>H: `273..3780` (méd `1083`) | **Mixte** : 51 naturel (70,8 %), **19 fond blanc/isolé (26,4 %)**, 2 noir | Aucune augmentation synthétique ; **12 images mixtes** contenant aussi des boîtes de maladie (`34` boîtes) + **2 images pures au nom suspect** (dont 1 basilic infecté par TSWV) | 0 / 0 |
| `Tomato Early blight leaf` | **90** (81 / 9) | **214** (195 / 19) | W: `150..3872` (méd `600`)<br>H: `150..2592` (méd `478`) | **Naturel (terrain)** : 90 naturel (100 %), 0 blanc, 0 noir | Aucune augmentation synthétique ; plusieurs images contiennent de nombreuses boîtes sur un même plant | 0 / 0 |
| `Tomato leaf late blight` | **112** (102 / 10) | **221** (207 / 14) | W: `225..4416` (méd `900`)<br>H: `154..3370` (méd `657`) | **Naturel (terrain)** : 110 naturel (98,2 %), 1 blanc, 1 noir | Aucune augmentation synthétique | 1 / 0 |
| `Tomato Septoria leaf spot` | **151** (140 / 11) | **436** (412 / 24) | W: `143..6000` (méd `600`)<br>H: `137..4000` (méd `533`) | **Naturel (terrain)** : 141 naturel (93,4 %), 7 blanc (4,6 %), 3 noir | Aucune augmentation synthétique ; **1 nom de fichier partagé** entre `TRAIN` et `TEST` (`early-blight-septoria-ls-fig-3.jpg`) | 2 / 0 |
| **Total (4 classes cibles)** | **416*** (378 / 38) | **1 267** (1 183 / 84) | Très hétérogènes (`143` à `6000` px) | Très majoritairement **naturel** (sat. médiane `0,301–0,479`), sauf **26,4 % de fonds blancs** dans `Tomato leaf` | Images *web-scraped* hétérogènes, multi-feuilles, labels bruités | 3 / 0 |

*\*Certaines images apparaissent dans 2 classes à la fois (9 images partagées parmi ces 4 classes), d'où 416 images uniques pour une somme par classe de 425.*

### Distribution des tailles de boîtes englobantes (`min(largeur, hauteur)`) sur les 4 classes cibles

| Classe PlantDoc | `min` | `p10` | `p25` | Médiane | `p75` | `max` | `< 24 px` | `< 32 px` | `< 48 px` | `< 64 px` | Ratio `max/min > 3,0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tomato leaf` | 23 | 72 | 114 | 190 | 324 | 2 344 | 3 | 7 | 16 | 25 | 2 |
| `Tomato Early blight leaf` | 34 | 59 | 90 | 156 | 263 | 1 497 | 0 | 0 | 13 | 25 | 4 |
| `Tomato leaf late blight` | 40 | 119 | 178 | 251 | 473 | 2 504 | 0 | 0 | 1 | 7 | 1 |
| `Tomato Septoria leaf spot` | 16 | 64 | 94 | 174 | 325 | 1 556 | 2 | 3 | 18 | 43 | 4 |
| **Total (1 267 boîtes)** | **16** | — | — | — | — | **2 504** | **5** | **10** | **48** | **100** | **11** |

---

## 4. Section v2 — Inventaire complémentaire TYLCV (`Tomato Yellow Leaf Curl Virus`)

Ajout de la 5e classe (**TYLCV**, code interne `tylcv`) lors du passage de la phase 2 v1 (4 classes) à la v2 (5 classes), à partir des mêmes dépôts sources (`PlantVillage` commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` et `PlantDoc` commit `4730a23`).

### 4.1. PlantVillage — `Tomato___Tomato_Yellow_Leaf_Curl_Virus`

| Indicateur | Valeur | Détail |
| :--- | :---: | :--- |
| **Nombre total d'images** | **5 357** | 100 % `.JPG`, 100 % `256 × 256` px, RGB, **0** image corrompue |
| **Doublons exacts (total / couverts)** | **0 / 0** | `0` doublon SHA-256 et `0` doublon pHash (`d = 0`) |
| **Types de fonds (total 5 357)** | `5 316` gris/neutre (`99,2 %`) | **`0` fond noir (`0,0 %`)**, `41` coloré/autre |
| **Couvertes par `leaf-map.json` (périmètre P1)** | **2 738 (`51,11 %`)** | **`685` groupes officiels** (`683` de taille 4, `2` de taille 3) ; fonds : `2 697` gris/neutre (`98,5 %`), `0` noir, `41` autre |
| **Couvertes uniquement par radical (`.k`)** | **0 (`0,00 %`)** | Aucun multi-vues hors JSON |
| **Singletons hors `leaf-map.json` (exclus P1)** | **2 619 (`48,89 %`)** | 100 % issus de la série `UF.GRC_YLCV_Lab` (numérotation séquentielle sans suffixe multi-vues, 100 % gris/neutre) |

- **Vérification du critère de capacité P1** : la part de singletons hors JSON (`48,89 %`) ne déclenche pas d'arrêt car le périmètre P1 exclut systématiquement toute image hors `leaf-map.json`. Les **`685` groupes officiels (`2 738` images)** couvrent très largement les besoins de partition (`38` groupes test + `12` groupes validation = `50` groupes, laissant `~635` groupes / `~2 538` images dans `train_pool`, bien au-delà du minimum de `100` images).
- **Traçabilité des exclusions** : les `2 619` images hors `leaf-map.json` seront listées individuellement dans `data/splits/v2/plantvillage_excluded.csv` avec le motif `outside_leaf_map_json`.

### 4.2. PlantDoc — `Tomato leaf yellow virus`

| Classe PlantDoc | Images uniques brutes (TRAIN / TEST) | Images distinctes après dédup fichier partagé | Boîtes brutes (TRAIN / TEST) | Résolutions images (W × H) | Types de fonds | Anomalies / recouvrement | Boîtes hors bornes / invalides |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :---: |
| `Tomato leaf yellow virus` | **76** (70 / 6) | **75** (69 / 6) | **829** (787 / 42)<br>*(824 après dédup)* | W : `115..4320` (méd `638`)<br>H : `159..3405` (méd `512`) | **Naturel** : `72` (`96,0 %`), `2` blanc (`2,7 %`), `1` noir (`1,3 %`) | **0** image mixte (aucune boîte d'une autre classe) ; **1** fichier partagé `TRAIN`/`TEST` (`tylcv-seminar-1-638.jpg`) | `0 / 0` |

#### Distribution des tailles de boîtes (`min(w, h)`) sur les `824` boîtes (après déduplication du fichier partagé)

| Classe PlantDoc | `min` | `p10` | `p25` | Médiane | `p75` | `max` | `< 24 px` | `< 32 px` | `< 48 px` | `< 64 px` | Ratio `max/min > 3,0` | Boîtes C1 valides |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tomato leaf yellow virus` | 10 | 28 | 40 | 65 | 110 | 958 | 40 | 121 | 275 | 403 | 5 | **700** (`74/75` images) |

> **Remarque d'inventaire (PlantDoc TYLCV)** : forte densité de petites boîtes par image (médiane `65 px` contre `156–251 px` sur les 4 classes v1 ; moyenne ~11 boîtes/image), souvent sur plants complets en champ ou en serre ; `700` boîtes (`85,0 %`) passent les filtres C1 (`min(w,h) >= 32 px` et `ratio <= 3,0`).

### 4.3. Planches de validation experte (étape 2)

- PlantVillage (20 images aléatoires couvertes par `leaf-map.json`, `seed = 42`) : `reports/tylcv_expert_review.png`
- PlantDoc (20 images aléatoires avec boîtes annotées et recadrage C1 `64 × 64`, `seed = 42`) : `reports/tylcv_expert_review_plantdoc.png`

