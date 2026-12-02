# Calibration du seuil de déduplication pHash — Phase 2 (Étape 4)

- **Date** : 2026-12-01
- **Statut** : **EN ATTENTE DE VALIDATION VISUELLE (STOP étape 4 — aucun seuil figé)**
- **Algorithme** : `imagehash.phash` (64 bits) + composantes connexes par *Union-Find* pour distance de Hamming `d ≤ seuil`.
- **Note PlantDoc** : conformément aux consignes, le recadrage C1 n'a **pas** encore été appliqué ; les statistiques PlantDoc ci-dessous portent sur les **images entières retenues** (niveau image, après H1, déduplication du fichier partagé `TRAIN`/`TEST` et exclusion de `Basil+infected+by+Tomato+Spotted+Wilt+Virus.jpg`).

## 0. Contrôle visuel préalable sur PlantDoc (`Tomato leaf`)

- `Basil%2Binfected%2Bby%2BTomato%2BSpotted%2BWilt%2BVirus.jpg` : **EXCLUE** (feuilles de basilic atteintes de TSWV — espèce non tomate et symptomatique).
- `mortgage-lifter-yellow-leaves-2.jpg` : **CONSERVÉE** après contrôle visuel direct — il s'agit bien d'un plant de tomate (*Mortgage Lifter*), et les **7 boîtes annotées** ciblent exclusivement des folioles vertes saines (l'unique feuille sénescente/jaunie en bas à droite est hors boîtes).

## 1. Statistiques PlantVillage (`N = 6 271` images, 4 classes tomate)

| Seuil (`d ≤ T`) | Nb paires (`d ≤ T`) | Paires frontière (`d = T`) | Nb groupes | Groupes taille ≥ 2 | Images en groupes ≥ 2 | Taille max groupe | **Groupes multi-classes** | Grille visuelle |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`d ≤ 0`** | 14 | 14 | 6257 | 14 | 28 | **2** | **0** | `phash_threshold/plantvillage_pairs_d00.png` |
| **`d ≤ 2`** | 15 | 1 | 6256 | 15 | 30 | **2** | **0** | `phash_threshold/plantvillage_pairs_d02.png` |
| **`d ≤ 4`** | 22 | 7 | 6249 | 22 | 44 | **2** | **0** | `phash_threshold/plantvillage_pairs_d04.png` |
| **`d ≤ 6`** | 83 | 61 | 6188 | 80 | 163 | **3** | **7** | `phash_threshold/plantvillage_pairs_d06.png` |
| **`d ≤ 8`** | 239 | 156 | 6037 | 194 | 428 | **5** | **42** | `phash_threshold/plantvillage_pairs_d08.png` |
| **`d ≤ 10`** | 986 | 747 | 5365 | 445 | 1351 | **178** | **147** | `phash_threshold/plantvillage_pairs_d10.png` |

### Nombre de groupes disponibles par classe (PlantVillage) selon le seuil

| Seuil (`d ≤ T`) | `healthy` (1 591 img) | `early_blight` (1 000 img) | `late_blight` (1 909 img) | `septoria_leaf_spot` (1 771 img) |
| :---: | :---: | :---: | :---: | :---: |
| `d ≤ 0` | 1585 | 1000 | 1901 | 1771 |
| `d ≤ 2` | 1584 | 1000 | 1901 | 1771 |
| `d ≤ 4` | 1578 | 1000 | 1900 | 1771 |
| `d ≤ 6` | 1563 | 1000 | 1875 | 1758 |
| `d ≤ 8` | 1525 | 996 | 1839 | 1721 |
| `d ≤ 10` | 1369 | 915 | 1685 | 1567 |

### Détail des groupes multi-classes détectés (PlantVillage)

- **`d ≤ 6`** : **7** groupe(s) multi-classes — combinaisons principales : `{('late_blight', 'septoria_leaf_spot'): 2, ('early_blight', 'healthy'): 1, ('healthy', 'late_blight'): 1, ('early_blight', 'late_blight'): 1, ('early_blight', 'septoria_leaf_spot'): 1}`
- **`d ≤ 8`** : **42** groupe(s) multi-classes — combinaisons principales : `{('late_blight', 'septoria_leaf_spot'): 15, ('early_blight', 'septoria_leaf_spot'): 13, ('early_blight', 'healthy'): 4, ('healthy', 'late_blight'): 3, ('healthy', 'septoria_leaf_spot'): 3}`
- **`d ≤ 10`** : **147** groupe(s) multi-classes — combinaisons principales : `{('late_blight', 'septoria_leaf_spot'): 43, ('early_blight', 'septoria_leaf_spot'): 33, ('healthy', 'septoria_leaf_spot'): 17, ('early_blight', 'late_blight'): 12, ('early_blight', 'healthy'): 11}`

## 2. Statistiques PlantDoc (images entières retenues : `N = 411` images uniques)

| Seuil (`d ≤ T`) | Nb paires (`d ≤ T`) | Nb groupes | Groupes taille ≥ 2 | Taille max groupe | Groupes multi-classes |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `d ≤ 0` | 13 | 398 | 13 | 2 | 3 |
| `d ≤ 2` | 14 | 397 | 14 | 2 | 3 |
| `d ≤ 4` | 16 | 395 | 16 | 2 | 3 |
| `d ≤ 6` | 16 | 395 | 16 | 2 | 3 |
| `d ≤ 8` | 16 | 395 | 16 | 2 | 3 |
| `d ≤ 10` | 16 | 395 | 16 | 2 | 3 |

- Grille des paires PlantDoc (`d ≤ 10`) : `phash_threshold/plantdoc_pairs_d10.png` (16 paire(s) au total).

## 3. Contrôle de fuite inter-datasets (PlantVillage ↔ PlantDoc)

- Nombre de paires PlantVillage ↔ PlantDoc à `d ≤ 10` : **8**.
  - `d=6` : PV `late_blight/3de67462-9ae4-455d-8d0d-a625c92c7120___RS_Late.B 5148.JPG` ↔ PD `late_blight/TomatoLateBlightTop.jpg`
  - `d=8` : PV `early_blight/3726eff6-547d-411e-bc00-f8b533d067e3___RS_Erly.B 6494.JPG` ↔ PD `late_blight/TomatoLateBlightTop.jpg`
  - `d=10` : PV `healthy/170e86b9-f51d-49a6-a992-15e00c85ee5d___GH_HL Leaf 189.JPG` ↔ PD `early_blight/early-blight-or-target-spot-alternaria-solani-lesions-on-a-tomato-BY9J8R.jpg`
  - `d=10` : PV `early_blight/a47435d5-cd96-4f92-96b9-edd35046c88f___RS_Erly.B 6390.JPG` ↔ PD `septoria_leaf_spot/5008922249_880e15c21f.jpg`
  - `d=10` : PV `late_blight/7f4621fe-72ce-4f4c-a20e-320250ec8a9d___RS_Late.B 5556.JPG` ↔ PD `late_blight/TomatoLateBlightTop.jpg`
  - `d=10` : PV `late_blight/badd718d-0a43-411b-889c-d46a01834dba___RS_Late.B 5547.JPG` ↔ PD `late_blight/TomatoLateBlightTop.jpg`
  - `d=10` : PV `late_blight/bd5b09dc-ca07-455b-9ff4-e02a5c7e8a42___RS_Late.B 6202.JPG` ↔ PD `late_blight/TomatoLateBlightTop.jpg`
  - `d=10` : PV `septoria_leaf_spot/dd5b3796-c2c2-4277-ab0f-cfee6d0f661a___Matt.S_CG 7589.JPG` ↔ PD `septoria_leaf_spot/5008922249_880e15c21f.jpg`

## 4. Vérification visuelle ciblée intra-classe (`d = 5–6` et `d = 7–10`) — **STOP DÉCLENCHÉ**

- **Date** : 2026-12-01 (graine `42` depuis `configs/seeds.yaml`, échantillon aléatoire parmi `53` paires intra-classe à `d = 5–6` et `572` paires intra-classe à `d = 7–10`)
- **Grilles visuelles** :
  - `phash_threshold/verify_intraclass_d5_6.png` (12 paires intra-classe à `d = 5–6`)
  - `phash_threshold/verify_intraclass_d7_10.png` (12 paires intra-classe à `d = 7–10`)

### 4.1 Audit visuel — 12 paires intra-classe à `d = 5–6`

| # | `d` | Classe | Fichier A ↔ Fichier B | Verdict visuel |
| :---: | :---: | :--- | :--- | :--- |
| 1 | 6 | `septoria_leaf_spot` | `JR_Sept.L.S 8519` ↔ `Matt.S_CG 1531` | Feuilles différentes |
| 2 | 6 | `healthy` | `GH_HL Leaf 254.1` ↔ `GH_HL Leaf 254` | **Vrai doublon (même feuille physique)** |
| 3 | 6 | `healthy` | `GH_HL Leaf 519.1` ↔ `GH_HL Leaf 519.4` | **Vrai doublon (même feuille physique)** |
| 4 | 6 | `septoria_leaf_spot` | `JR_Sept.L.S 2724` ↔ `JR_Sept.L.S 2728` | Feuilles différentes |
| 5 | 6 | `late_blight` | `GHLB2 Leaf 8600` ↔ `GHLB2 Leaf 8599` | **Vrai doublon (même feuille physique)** |
| 6 | 6 | `late_blight` | `GHLB2 Leaf 9042` ↔ `GHLB2 Leaf 9038` | **Vrai doublon (même feuille physique)** |
| 7 | 6 | `healthy` | `GH_HL Leaf 515.1` ↔ `GH_HL Leaf 515.2` | **Vrai doublon (même feuille physique)** |
| 8 | 6 | `healthy` | `GH_HL Leaf 263` ↔ `GH_HL Leaf 263.1` | **Vrai doublon (même feuille physique)** |
| 9 | 6 | `healthy` | `GH_HL Leaf 372.2` ↔ `GH_HL Leaf 372.1` | **Vrai doublon (même feuille physique)** |
| 10 | 6 | `septoria_leaf_spot` | `Keller.St_CG 1808` ↔ `Keller.St_CG 1933` | Feuilles différentes |
| 11 | 6 | `late_blight` | `GHLB2 Leaf 9083` ↔ `GHLB2 Leaf 9087` | **Vrai doublon (même feuille physique)** |
| 12 | 6 | `healthy` | `GH_HL Leaf 177.1` ↔ `GH_HL Leaf 177.2` | **Vrai doublon (même feuille physique)** |

- **Résultat `d = 5–6`** : **9 / 12 (75 %)** de vrais quasi-doublons (même feuille physique reprise), `3 / 12` feuilles distinctes.

### 4.2 Audit visuel — 12 paires intra-classe à `d = 7–10`

| # | `d` | Classe | Fichier A ↔ Fichier B | Verdict visuel |
| :---: | :---: | :--- | :--- | :--- |
| 1 | 10 | `septoria_leaf_spot` | `JR_Sept.L.S 8443` ↔ `JR_Sept.L.S 2664` | Feuilles différentes |
| 2 | 10 | `healthy` | **`GH_HL Leaf 237.JPG` ↔ `GH_HL Leaf 237.1.JPG`** | **Vrai doublon (même feuille physique, légère translation)** |
| 3 | 10 | `healthy` | **`GH_HL Leaf 189.JPG` ↔ `GH_HL Leaf 189.1.JPG`** | **Vrai doublon (même feuille physique, légère translation)** |
| 4 | 10 | `healthy` | **`GH_HL Leaf 364.JPG` ↔ `GH_HL Leaf 364.1.JPG`** | **Vrai doublon (même feuille physique, légère translation)** |
| 5 | 10 | `early_blight` | `RS_Erly.B 9429` ↔ `RS_Erly.B 7519` | Feuilles différentes |
| 6 | 10 | `early_blight` | `RS_Erly.B 6369` ↔ `RS_Erly.B 6340` | Feuilles différentes |
| 7 | 10 | `septoria_leaf_spot` | `Matt.S_CG 2542` ↔ `Matt.S_CG 7542` | Feuilles différentes |
| 8 | 10 | `healthy` | `RS_HL 0103` ↔ `RS_HL 0009` | Feuilles différentes |
| 9 | 10 | `early_blight` | `RS_Erly.B 8216` ↔ `RS_Erly.B 8245` | Feuilles différentes |
| 10 | 8 | `septoria_leaf_spot` | `JR_Sept.L.S 8555` ↔ `JR_Sept.L.S 8353` | Feuilles différentes |
| 11 | 10 | `septoria_leaf_spot` | `Keller.St_CG 1977` ↔ `Keller.St_CG 1967` | Feuilles différentes |
| 12 | 10 | `early_blight` | `RS_Erly.B 7362` ↔ `RS_Erly.B 9493` | Feuilles différentes |

- **Résultat `d = 7–10`** : **3 / 12 (25 %)** de vrais quasi-doublons (paires #2, #3 et #4 — toutes issues de la série `GH_HL Leaf <N>` / `<N>.1` dans `Tomato___healthy`) → **dépasse le seuil d'arrêt fixé (> 2 paires sur 12)**.
- **Décision : STOP déclenché.** Aucune partition figée n'a été générée à ce stade ; la règle de groupement de partition (`d ≤ 6` intra-classe seul) laisse passer de vraies paires de la même feuille physique à `d = 10` dans `Tomato___healthy` (et potentiellement au-delà).

## 5. Vérification de `leaf_grouping/leaf-map.json` et couverture par classe (Option B1 — **STOP DÉCLENCHÉ**)

- **Source vérifiée** : `data/raw/plantvillage/leaf_grouping/leaf-map.json` (dépôt `spMohanty/PlantVillage-Dataset`, commit SHA `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`, taille `2 429 879` octets, `40 328` entrées indexées par le suffixe en minuscules après `___`).
- **Structure du fichier officiel** : chaque entrée mappe une photo vers un identifiant de feuille physique (`<Classe>:::<id>`), regroupant systématiquement des séries de **4 photos par feuille physique** (230 à 250 feuilles officielles par classe).

### Tableau de couverture par classe (`N = 6 271` images PlantVillage)

| Classe | Total images | Couvertes par `leaf-map.json` officiel | Groupes officiels (taille max) | Couvertes uniquement par radical `GH_HL Leaf <N>` | **Non couvertes / singletons** | **Part de singletons** | Préfixes absents de `leaf-map.json` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `healthy` | 1 591 | 999 (62,79 %) | 250 (max 4) | 432 (27,15 %, 203 feuilles) | **160** | **10,06 %** (> 5 %) | `gh_hl` (158 feuilles 1-vue), `cg1` (1), `2700323949...` (1) |
| `early_blight` | 1 000 | 999 (99,90 %) | 250 (max 4) | 0 (0,00 %) | **1** | **0,10 %** (≤ 5 %) | `rs_erly.b` (1) |
| `late_blight` | 1 909 | 920 (48,19 %) | 230 (max 4) | 0 (0,00 %) | **989** | **51,81 %** (> 5 %) | `ghlb2` (744), `ghlb_ps` (150), `ghlb` (66), `ghlb2es` (27), `gh_hl` (2) |
| `septoria_leaf_spot` | 1 771 | 1 000 (56,47 %) | 250 (max 4) | 0 (0,00 %) | **771** | **43,53 %** (> 5 %) | `jr_sept.l.s` (497), `keller.st_cg` (274) |

- **Résultat : STOP déclenché (étape 2)** — **3 classes sur 4 dépassent le seuil de 5 % de singletons** (`healthy` `10,06 %`, `late_blight` `51,81 %`, `septoria_leaf_spot` `43,53 %`).
- **Constat clé pour la suite** : le sous-ensemble officiellement couvert par `leaf-map.json` seul compte déjà **920 à 1 000 images par classe** (`230` à `250` groupes officiels de 4 vues par feuille physique), soit largement de quoi constituer `150` test + `50` val + `720–800` train_pool (dont `100` `train_reduced`) **avec 100 % de couverture officielle et 0 % de singletons non tracés**. De plus, **100 % des `148` images à fond noir pur** de `Tomato___Late_blight` appartiennent aux séries hors `leaf-map.json` (`0` fond noir sur les `920` images couvertes, contre `148 / 989` hors `leaf-map.json`) : se restreindre à `leaf-map.json` élimine donc simultanément le biais de fond noir spécifique à `Late_blight`.

## 6. Contrôle post-partition sur le périmètre P1 (`3 918` images) — **STOP DÉCLENCHÉ (1 vrai doublon à `d = 8`)**

- **Date** : 2026-12-01 (graine `42`, déduplication `d ≤ 4` : `0` doublon supprimé sur P1 ; groupes de partition = `leaf-map.json` + `pHash d ≤ 6` intra-classe : `2` fusions ajoutées par `pHash`, soit `250` groupes `healthy`, `250` `early_blight`, `229` `late_blight`, `249` `septoria_leaf_spot`).
- **Partition testée (dry-run, aucune liste CSV écrite)** :
  - `healthy` : test `152` (38 gr), val `48` (12 gr), train_pool `799` (200 gr)
  - `early_blight` : test `152` (38 gr), val `48` (12 gr), train_pool `799` (200 gr)
  - `late_blight` : test `156` (38 gr), val `48` (12 gr), train_pool `716` (179 gr)
  - `septoria_leaf_spot` : test `152` (38 gr), val `48` (12 gr), train_pool `800` (199 gr)
- **Contrôle BLOQUANT** :
  - Paires intra-classe `d ≤ 6` à cheval : **`0`**
  - Groupes officiels `leaf-map.json` à cheval : **`0`**
- **Contrôle INFORMATIF (`d = 7–10` intra-classe à cheval)** : **`85` paires** (`8` paires à `d = 8`, `77` paires à `d = 10`, `0` à `d = 7` ou `9`), toutes inspectées visuellement sur 8 grilles :
  - `phash_threshold/post_partition_d7_10_page1.png` à `post_partition_d7_10_page8.png`.
- **Verdict visuel exhaustif (85 / 85 paires inspectées)** :
  - **84 / 85 paires** (`7 / 8` à `d = 8` et `77 / 77` à `d = 10`) sont des **feuilles physiques distinctes** (coïncidences de silhouette sur fond gris uniforme).
  - **1 / 85 paire — Paire #4 (`d = 8`, page 1/8) — est un VRAI DOUBLON de la même feuille physique à cheval entre `test` et `train_pool`** :
    - `test` : `Tomato___Septoria_leaf_spot:::87.0` — `17e3282e-f327-4245-95b1-a4fee7b33838___Matt.S_CG 2619.JPG`
    - `train_pool` : `Tomato___Septoria_leaf_spot:::88.0` — `a11dad0c-2ed0-4d57-bd0b-0b19a0d7f17c___Matt.S_CG 2622.JPG`
    - *Cause* : erreur de frontière d'indexation dans `leaf-map.json` lui-même (séparant deux vues de la même feuille entre les groupes `87.0` et `88.0`, à distance `d = 8`).

### Détail des 8 paires à `d = 8` à cheval (page 1/8)

| # | `d` | Classe | Splits | Groupe A (`fichier`) ↔ Groupe B (`fichier`) | Verdict visuel |
| :---: | :---: | :--- | :--- | :--- | :--- |
| 1 | 8 | `early_blight` | `train_pool` ↔ `test` | `99.0` (`RS_Erly.B 7633`) ↔ `33.0` (`RS_Erly.B 7353`) | Feuilles différentes |
| 2 | 8 | `healthy` | `test` ↔ `train_pool` | `180.0` (`RS_HL 9706`) ↔ `182.0` (`RS_HL 9714`) | Feuilles différentes |
| 3 | 8 | `septoria_leaf_spot` | `train_pool` ↔ `test` | `80.0` (`Matt.S_CG 2527`) ↔ `219.0` (`Matt.S_CG 7653`) | Feuilles différentes |
| **4** | **8** | **`septoria_leaf_spot`** | **`test` ↔ `train_pool`** | **`87.0` (`Matt.S_CG 2619`) ↔ `88.0` (`Matt.S_CG 2622`)** | **VRAI DOUBLON (même feuille physique) → STOP** |
| 5 | 8 | `septoria_leaf_spot` | `train_pool` ↔ `val` | `157.0` (`Matt.S_CG 6737`) ↔ `211.0` (`Matt.S_CG 7604`) | Feuilles différentes |
| 6 | 8 | `septoria_leaf_spot` | `val` ↔ `train_pool` | `167.0` (`Matt.S_CG 6840`) ↔ `229.0` (`Matt.S_CG 7720`) | Feuilles différentes |
| 7 | 8 | `septoria_leaf_spot` | `train_pool` ↔ `test` | `174.0` (`Matt.S_CG 7372`) ↔ `202.0` (`Matt.S_CG 7546`) | Feuilles différentes |
| 8 | 8 | `septoria_leaf_spot` | `test` ↔ `train_pool` | `195.0` (`Matt.S_CG 7508`) ↔ `149.0` (`Matt.S_CG 6633`) | Feuilles différentes |

*(Les 77 paires restantes à `d = 10`, #9 à #85 sur les pages 1 à 8, ont toutes été vérifiées visuellement : 77/77 sont des feuilles physiques distinctes.)*

### Prochaine étape (STOP)

Attente de ta validation avant d'écrire `data/splits/*.csv` :
- **Option D1 (recommandée)** : passer le seuil *Union-Find* intra-classe des groupes de partition de `d ≤ 6` à **`d ≤ 8`** (+ `leaf-map.json`) — règle générale, sans exception manuelle, qui fusionne automatiquement `87.0`/`88.0` et garantit `0` vrai doublon à cheval sur `d ≤ 10`.
- **Option D2** : garder `d ≤ 6` intra-classe + fusion manuelle documentée de `Tomato___Septoria_leaf_spot:::87.0` et `88.0` dans D08.

---

## 7. Audit post-partition sur la partition FINALE P1 (Option D2 — VALIDÉE)

- **Date** : 2026-12-01
- **Règle appliquée** : `leaf-map.json` + surcharge déclarative `configs/groupings_overrides.yaml` (`PV-SEPTORIA-87-88` : fusion de `87.0` et `88.0`) + `pHash d ≤ 6` intra-classe (`2` fusions `pHash` + `1` surcharge).
- **Groupes par classe** :
  - `healthy` : `250` groupes (`999` images ; tailles `{3: 1, 4: 249}`, `250` officiels)
  - `early_blight` : `250` groupes (`999` images ; tailles `{3: 1, 4: 249}`, `250` officiels)
  - `late_blight` : `229` groupes (`920` images ; tailles `{4: 228, 8: 1}`, `228` officiels + `1` `pHash`)
  - `septoria_leaf_spot` : `248` groupes (`1 000` images ; tailles `{4: 246, 8: 2}`, `246` officiels + `1` `pHash` + `1` `surcharge`)
- **Partition finale figée** (`test = 38` groupes, `val = 12` groupes, `train_pool = reste`) :
  - `healthy` : `test = 152` (38 gr), `val = 48` (12 gr), `train_pool = 799` (200 gr)
  - `early_blight` : `test = 152` (38 gr), `val = 48` (12 gr), `train_pool = 799` (200 gr)
  - `late_blight` : `test = 156` (38 gr), `val = 48` (12 gr), `train_pool = 716` (179 gr)
  - `septoria_leaf_spot` : `test = 156` (38 gr), `val = 48` (12 gr), `train_pool = 796` (198 gr)
- **Contrôle BLOQUANT** :
  - Paires intra-classe `d ≤ 6` à cheval : **`0`**
  - Groupes officiels `leaf-map.json` à cheval : **`0`**
  - Groupes surchargés (`PV-SEPTORIA-87-88`) à cheval : **`0`** (`87.0` et `88.0` réunis dans le même split et le même `group_id`)
- **Contrôle INFORMATIF (`d = 7–10` intra-classe à cheval)** : **`88` paires** (`9` paires à `d = 8`, `79` paires à `d = 10`, `0` à `d = 7` ou `9`), toutes inspectées visuellement sur 8 grilles (`phash_threshold/final_d2_d7_10_page1.png` à `page8.png`) :
  - **Verdict visuel exhaustif : `88 / 88` feuilles physiques distinctes (`0` vrai doublon à cheval)**.

### Détail des 9 paires à `d = 8` à cheval sur la partition finale (page 1/8)

| # | `d` | Classe | Splits | Groupe A (`fichier`) ↔ Groupe B (`fichier`) | Verdict visuel |
| :---: | :---: | :--- | :--- | :--- | :--- |
| 1 | 8 | `early_blight` | `test` ↔ `train_pool` | `249.0` (`RS_Erly.B 9614`) ↔ `53.0` (`RS_Erly.B 7438`) | Feuilles différentes |
| 2 | 8 | `healthy` | `train_pool` ↔ `val` | `110.0` (`RS_HL 0441`) ↔ `189.0` (`RS_HL 9744`) | Feuilles différentes |
| 3 | 8 | `septoria_leaf_spot` | `train_pool` ↔ `test` | `110.0` (`Matt.S_CG 6049`) ↔ `191.0` (`Matt.S_CG 7486`) | Feuilles différentes |
| 4 | 8 | `septoria_leaf_spot` | `train_pool` ↔ `test` | `144.0` (`Matt.S_CG 6575`) ↔ `152.0` (`Matt.S_CG 6680`) | Feuilles différentes |
| 5 | 8 | `septoria_leaf_spot` | `test` ↔ `train_pool` | `157.0` (`Matt.S_CG 6737`) ↔ `211.0` (`Matt.S_CG 7604`) | Feuilles différentes |
| 6 | 8 | `septoria_leaf_spot` | `val` ↔ `train_pool` | `114.0` (`Matt.S_CG 6098`) ↔ `118.0` (`Matt.S_CG 6166`) | Feuilles différentes |
| 7 | 8 | `septoria_leaf_spot` | `test` ↔ `val` | `173.0` (`Matt.S_CG 6923`) ↔ `63.0` (`Matt.S_CG 1590`) | Feuilles différentes |
| 8 | 8 | `septoria_leaf_spot` | `train_pool` ↔ `test` | `59.0` (`Matt.S_CG 1531`) ↔ `192.0` (`Matt.S_CG 7492`) | Feuilles différentes |
| 9 | 8 | `septoria_leaf_spot` | `train_pool` ↔ `test` | `186.0` (`Matt.S_CG 7461`) ↔ `157.0` (`Matt.S_CG 6732`) | Feuilles différentes |

*(Les 79 paires restantes à `d = 10`, #10 à #88 sur `final_d2_d7_10_page1.png` à `page8.png`, ont toutes été inspectées visuellement : `79 / 79` sont des feuilles physiques distinctes.)*

---

## 8. Audit post-partition sur la partition FINALE P1 v2 (5 classes, ajout TYLCV — D09)

- **Date** : 2026-12-02
- **Règle appliquée** : identique à la v1 (D08 / Option D2) étendue aux **5 classes** : périmètre P1 (`leaf-map.json` uniquement, `6 656` images retenues, `4 972` exclues dont `2 619` `UF.GRC_YLCV_Lab` pour TYLCV) ; déduplication `pHash d ≤ 4` intra-classe (`0` image supprimée dans P1) ; groupes de partition = `leaf-map.json` + surcharge déclarative `configs/groupings_overrides.yaml` (`PV-SEPTORIA-87-88`) + `pHash d ≤ 6` intra-classe (`9` fusions `pHash` au total dont `7` dans `tylcv`, plus `1` surcharge).
- **Groupes par classe (avant partition)** :
  - `healthy` : `250` groupes (`999` images ; tailles `{3: 1, 4: 249}`, `250` officiels)
  - `early_blight` : `250` groupes (`999` images ; tailles `{3: 1, 4: 249}`, `250` officiels)
  - `late_blight` : `229` groupes (`920` images ; tailles `{4: 228, 8: 1}`, `228` officiels + `1` `pHash`)
  - `septoria_leaf_spot` : `248` groupes (`1 000` images ; tailles `{4: 246, 8: 2}`, `246` officiels + `1` `pHash` + `1` `surcharge`)
  - `tylcv` : **`678` groupes** (`2 738` images ; `685` groupes officiels `leaf-map.json` ramenés à `678` après `7` fusions intra-classe `pHash d ≤ 6` ; tailles `{3: 2, 4: 669, 8: 7}`, `671` officiels + `7` `pHash`)
- **Partition finale figée v2** (`test = 38` groupes, `val = 12` groupes, `train_pool = reste`, `train_reduced = 100`/classe = `500` images) :
  - `healthy` : `test = 152` (38 gr), `val = 48` (12 gr), `train_pool = 799` (200 gr)
  - `early_blight` : `test = 152` (38 gr), `val = 48` (12 gr), `train_pool = 799` (200 gr)
  - `late_blight` : `test = 156` (38 gr), `val = 48` (12 gr), `train_pool = 716` (179 gr)
  - `septoria_leaf_spot` : `test = 156` (38 gr), `val = 48` (12 gr), `train_pool = 796` (198 gr)
  - `tylcv` : `test = 156` (38 gr), `val = 48` (12 gr), `train_pool = 2 534` (628 gr)
- **Contrôle BLOQUANT** :
  - Paires intra-classe `d ≤ 6` à cheval : **`0`**
  - Groupes officiels `leaf-map.json` à cheval : **`0`**
  - Groupes surchargés (`PV-SEPTORIA-87-88`) à cheval : **`0`**
  - Images `UF.GRC_YLCV_Lab` hors P1 glissées dans les splits v2 : **`0`** (toutes les images `tylcv` retenues appartiennent aux séries officielles `YLCV_GCREC` et `YLCV_NREC`)
- **Contrôle INFORMATIF (`d = 7–10` intra-classe à cheval)** : **`143` paires** au total (`16` à `d = 8`, `127` à `d = 10`, `0` à `d = 7` ou `9`), soit :
  - **`88` paires** sur les 4 classes v1 (`early_blight` 16, `healthy` 23, `late_blight` 15, `septoria_leaf_spot` 34), strictement identiques à la section 7 (`88 / 88` feuilles physiques distinctes).
  - **`55` nouvelles paires `tylcv`** (`7` à `d = 8` et `48` à `d = 10`), toutes inspectées visuellement sur les 5 grilles dédiées (`phash_threshold/final_v2_tylcv_d7_10_page1.png` à `page5.png`, également incluses dans `final_v2_d7_10_page1.png` à `page12.png`).
  - **Verdict visuel exhaustif : `143 / 143` (`55 / 55` pour TYLCV) feuilles physiques distinctes — `0` vrai doublon à cheval, aucune surcharge supplémentaire nécessaire.**

### Détail des 7 paires TYLCV à `d = 8` à cheval (page 1/5 de `final_v2_tylcv_d7_10`)

| # (TYLCV) | `d` | Splits | Groupe A (`fichier`) ↔ Groupe B (`fichier`) | Verdict visuel |
| :---: | :---: | :--- | :--- | :--- |
| 1 | 8 | `train_pool` ↔ `test` | `499.0` (`YLCV_NREC 2244`) ↔ `220.0` (`YLCV_GCREC 2774`) | Feuilles différentes (sites et silhouettes distincts) |
| 2 | 8 | `test` ↔ `train_pool` | `296.0` (`YLCV_GCREC 5244`) ↔ `664.0` (`YLCV_NREC 2908`) | Feuilles différentes (sites et lobes distincts) |
| 3 | 8 | `train_pool` ↔ `test` | `176.0` (`YLCV_GCREC 2599`) ↔ `220.0` (`YLCV_GCREC 2775`) | Feuilles différentes (cloquage et pointe distincts) |
| 4 | 8 | `val` ↔ `train_pool` | `321.0` (`YLCV_GCREC 5351`) ↔ `260.0` (`YLCV_GCREC 2934`) | Feuilles différentes (folioles basales distinctes) |
| 5 | 8 | `test` ↔ `train_pool` | `125.0` (`YLCV_GCREC 2395`) ↔ `664.0` (`YLCV_NREC 2906`) | Feuilles différentes (sites et nervation distincts) |
| 6 | 8 | `train_pool` ↔ `test` | `80.0` (`YLCV_GCREC 2214`) ↔ `666.0` (`YLCV_NREC 2914`) | Feuilles différentes (sites et lobes distincts) |
| 7 | 8 | `test` ↔ `train_pool` | `516.0` (`YLCV_NREC 2315`) ↔ `278.0` (`YLCV_GCREC 5174`) | Feuilles différentes (sites et base foliaire distincts) |

*(Les `48` paires TYLCV restantes à `d = 10`, #8 à #55 sur `final_v2_tylcv_d7_10_page1.png` à `page5.png`, ont toutes été inspectées visuellement, y compris la paire proche en numérotation #51 `113.0` `YLCV_GCREC 2346` ↔ `111.0` `YLCV_GCREC 2338` : `48 / 48` sont des feuilles physiques distinctes.)*

