# Data Card v2 — AgroSynth Gen (5 classes)

- **Version** : `v2.0` (Phase 2 v2 — Partitions figées 5 classes avant toute génération, remplace v1 — voir `D09`)
- **Date** : 2026-12-02
- **Espèce** : Tomate (*Solanum lycopersicum*)
- **Classes (5)** : `healthy`, `early_blight`, `late_blight`, `septoria_leaf_spot`, `tylcv` (*Tomato Yellow Leaf Curl Virus*)
- **Résolution cible du projet** : `64 × 64 px` (RGB)
- **Statut de gouvernance** : la validation experte sur la planche PlantVillage (`reports/tylcv_expert_review.png`) ainsi que les exclusions PlantDoc de `tylcv-seminar-1-638.jpg` et `glyphosate.jpg` sont des **décisions prises sans validation formelle de l'encadrante dans les délais, à confirmer a posteriori**.

---

## 1. Sources, versions et licences

| Jeu de données | Rôle dans le projet | Dépôt officiel | Commit SHA | Licence |
| :--- | :--- | :--- | :---: | :--- |
| **PlantVillage** (`raw/color`) | Source interne (`train_pool`, `train_reduced`, `val`, `test`) | `https://github.com/spMohanty/PlantVillage-Dataset` | `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` | Accès ouvert recherche (Mohanty et al., *Frontiers in Plant Science*, 2016) |
| **PlantDoc** (Object Detection) | **Test externe uniquement** (hors domaine terrain) | `https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset` | `4730a23` | **CC BY 4.0** (Singh et al., *CoDS-COMAD*, 2020) |

- Données brutes : `data/raw/` (non versionnées via `.gitignore`).
- Recadrages PlantDoc v2 : `data/processed/plantdoc_c1_64_v2/` (non versionnés via `.gitignore`).
- Archive v1 (4 classes, intacte) : `data/splits/v1/` (identique au tag Git `phase2-v1-4classes`).
- Listes figées v2 (5 classes, versionnées dans `data/splits/v2/`) :

| Fichier (`data/splits/v2/`) | Nb lignes | Empreinte `sha256` |
| :--- | :---: | :--- |
| `train_pool.csv` | 5 644 | `009c3ee84615c43a0e15fc46bf134b087bba996914488a3522447b14ec424b08` |
| `train_reduced.csv` | 500 | `d6516d16115c5a153cbc3b77538e4aeaf0087ebd7be38561682699e3ba75a6f2` |
| `val.csv` | 240 | `200b76cf9b1a10a7334d7d0a3e4bff192c9f39e2c1e0f8074bf9b783910f5025` |
| `test.csv` | 772 | `c096bbea12fb25bafdaf1a2b0de79b8e694e8238f6f4012eade7e5f890aaeec5` |
| `plantdoc_external.csv` | 1 861 | `10c72e543d91ad0f90b0b94626641c3008ac6a2d93179cf217b20492a01be200` |
| `plantvillage_excluded.csv` | 4 972 | `77e56cd407880f2ceb2c200d721dce2177648b3605a582a2042c44de4f9e20eb` |

---

## 2. Périmètre PlantVillage retenu (Option P1 — 5 classes) et tailles réelles

Le périmètre interne PlantVillage est restreint aux **`6 656` images officiellement couvertes par `leaf_grouping/leaf-map.json`** (sur `11 628` images brutes pour les 5 classes). Pour **TYLCV**, **`2 738` images sur `5 357` (`51,11 %`)** sont retenues (`685` groupes officiels ramenés à `678` après `7` fusions intra-classe `pHash d ≤ 6`) ; les **`2 619` images hors JSON** (100 % série `UF.GRC_YLCV_Lab`) sont exclues et tracées dans `data/splits/v2/plantvillage_excluded.csv` (`reason = hors_leaf_map_json`).

| Classe canonique | Classe PlantVillage | Total brut | Retenues P1 (`leaf-map.json`) | Groupes partition (tailles) | `train_pool` (groupes) | **`train_reduced`** | `val` (12 gr) | `test` (38 gr) | Exclues hors JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `healthy` | `Tomato___healthy` | 1 591 | 999 (`62,8 %`) | 250 (`{3: 1, 4: 249}`) | 799 (200) | **100** | **48** | **152** | 592 |
| `early_blight` | `Tomato___Early_blight` | 1 000 | 999 (`99,9 %`) | 250 (`{3: 1, 4: 249}`) | 799 (200) | **100** | **48** | **152** | 1 |
| `late_blight` | `Tomato___Late_blight` | 1 909 | 920 (`48,2 %`) | 229 (`{4: 228, 8: 1}`) | 716 (179) | **100** | **48** | **156** | 989 |
| `septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | 1 771 | 1 000 (`56,5 %`) | 248 (`{4: 246, 8: 2}`) | 796 (198) | **100** | **48** | **156** | 771 |
| `tylcv` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5 357 | **2 738 (`51,1 %`)** | **678** (`{3: 2, 4: 669, 8: 7}`) | 2 534 (628) | **100** | **48** | **156** | 2 619 |
| **Total (5 classes)** | — | **11 628** | **6 656 (`57,2 %`)** | **1 655** | **5 644** (1 405) | **500** | **240** (60) | **772** (190) | **4 972** |

- **Écarts de taille par rapport aux cibles nominales (150 test / 50 val)** : imposés par les groupes entiers de 4 vues (et groupes fusionnés de taille 8). `test` compte `152` images pour `healthy` et `early_blight`, et `156` (+6, accepté dans D08/D09) pour `late_blight`, `septoria_leaf_spot` et `tylcv` ; `val` compte `48` images (-2) par classe.
- **Régime réduit équitable** : `train_reduced.csv` (**`500` images** = `100` par classe, tirées dans `train_pool` avec `subsample_seed = 42` de `configs/seeds.yaml`) constitue l'unique entrée réelle du générateur et du classifieur.
- **Validation experte PlantVillage (TYLCV)** : acceptée sur la planche de 20 images aléatoires couvertes par `leaf-map.json` (`reports/tylcv_expert_review.png`, `seed = 42`) — les 20 feuilles présentent des symptômes cohérents de TYLCV (chlorose internervaire, cloquage, enroulement) sur fond studio gris uniforme (`0` fond noir). *Statut : décision prise sans retour de l'encadrante dans les délais, à soumettre à sa relecture a posteriori.*
- **Test sanctuarisé** : `test.csv` et `plantdoc_external.csv` ne servent jamais à l'entraînement, au réglage d'hyperparamètres ni au choix de seuils.

---

## 3. Règles de déduplication, de regroupement et de partition (PlantVillage)

1. **Déduplication (`imagehash.phash`, 64 bits)** : *Union-Find* intra-classe à **`d ≤ 4`**, un représentant déterministe par groupe (`0` image supprimée dans P1).
2. **Groupes de partition (intra-classe strict, aucune fusion entre classes)** : *Union-Find* combinant :
   - les groupes officiels de feuilles physiques de `leaf_grouping/leaf-map.json` ;
   - les surcharges déclaratives de `configs/groupings_overrides.yaml` (`PV-SEPTORIA-87-88` : fusion de `Tomato___Septoria_leaf_spot:::87.0` et `88.0`) ;
   - les paires intra-classe à **`pHash d ≤ 6`** (`9` fusions inter-groupes officiels : `1` en `late_blight`, `1` en `septoria_leaf_spot`, `7` en `tylcv`).
3. **Partition sans fuite** : tirage stratifié par classe par groupes entiers (`split_seed = 42` dans `configs/seeds.yaml`).
4. **Contrôle post-partition vérifié sur la partition finale v2** :
   - **Bloquant** : `0` paire intra-classe `d ≤ 6` à cheval, `0` groupe officiel à cheval, `0` surcharge à cheval, `0` image `UF.GRC_YLCV_Lab` hors P1 dans les splits (reproduit dans `tests/test_splits.py`).
   - **Informatif** : audit visuel exhaustif des **`143` paires intra-classe `d = 7–10` à cheval** (`16` à `d = 8`, `127` à `d = 10` ; `88` paires des 4 classes v1 + `55` paires `tylcv` sur `reports/phash_threshold/final_v2_tylcv_d7_10_page1.png` à `page5.png`) → **`143 / 143` feuilles physiques distinctes** (`0` vrai doublon à cheval).

---

## 4. Test externe PlantDoc : exclusions déclaratives, recadrage C1 et tailles réelles

PlantDoc est utilisé **exclusivement comme jeu de test externe**. Les splits `TRAIN` et `TEST` officiels sont combinés après déduplication des fichiers partagés, la colonne `pd_split` étant conservée afin de rapporter séparément le score sur `TEST` officiel seul.

| Classe canonique | Classe PlantDoc | Images uniques retenues | Recadrages C1 retenus (`TRAIN+TEST`) | Groupes (`group_id`) | Sous-ensemble `TEST` officiel seul (images / crops) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `healthy` | `Tomato leaf` (images pures H1) | 58 | **348** | 58 | 8 img / 27 crops |
| `early_blight` | `Tomato Early blight leaf` | 86 | **199** | 82 | 9 img / 18 crops |
| `late_blight` | `Tomato leaf late blight` | 110 | **210** | 106 | 10 img / 13 crops |
| `septoria_leaf_spot` | `Tomato Septoria leaf spot` | 146 | **415** | 141 | 11 img / 23 crops |
| `tylcv` | `Tomato leaf yellow virus` | **72** | **689** | **71** | **4 img / 29 crops** |
| **Total PlantDoc v2** | — | **468*** | **1 861** | **458** | **42 img / 110 crops** |

*\*4 images apparaissent dans deux classes maladies distinctes, d'où `468` images uniques globales pour une somme par classe de `472`.*

### Règles appliquées à PlantDoc
- **Exclusions déclaratives (`configs/plantdoc_exclusions.yaml` — aucune exclusion nominative codée en dur)** :
  1. **`tylcv-seminar-1-638.jpg`** (`TRAIN` et `TEST`, `10` boîtes) : *motif* — diapositive de présentation, fond noir, source non comparable aux photos de terrain ; *statut* — **décision prise sans validation formelle de l'encadrante, à confirmer**. Son exclusion élimine également l'unique fichier partagé `TRAIN`/`TEST` de la classe `tylcv`.
  2. **`glyphosate.jpg`** (`TEST`, `6` boîtes) : *motif* — étiquette incertaine, confusion possible avec dégâts d'herbicide ; *statut* — **décision prise sans validation formelle de l'encadrante, à confirmer**.
  3. **`Basil%2Binfected%2Bby%2BTomato%2BSpotted%2BWilt%2BVirus.jpg`** (`TRAIN`, `2` boîtes) : espèce non tomate (basilic TSWV, validée D08).
- **Règle H1 (`Tomato leaf`)** : seules les images pures sont retenues (`12` images mixtes / `34` boîtes exclues). Pour **`tylcv`**, `0` image mixte n'a été détectée (règle H1 non nécessaire).
- **Déduplication `TRAIN`/`TEST` & labels contradictoires** :
  - `early-blight-septoria-ls-fig-3.jpg` : copie `TRAIN` exclue (`2` boîtes), copie `TEST` conservée.
  - `3` paires de doublons exacts (`d = 0`) à labels contradictoires, **toutes copies exclues** (`6` images, `23` boîtes — inchangé par rapport à D08 ; `0` nouvelle paire contradictoire avec `tylcv`).
- **Proximité PlantVillage (`d ≤ 10`, vérifiée sur l'ensemble des 5 classes PV brutes et P1)** : `4` images entières (`5008922249_880e15c21f.jpg`, `Septoria_leaf_spot_tomato.jpg`, `TomatoLateBlightTop.jpg`, `early-blight-or-target-spot-alternaria-solani-lesions-on-a-tomato-BY9J8R.jpg`) + `10` crops individuels post-recadrage exclus (`0` paire PV ↔ PD à `d ≤ 10` vérifié automatiquement).
- **Recadrage C1** : *clamping* aux bornes image, `min(w, h) ≥ 32 px` (`130` boîtes exclues dont `121` en `tylcv`), `max/min ≤ 3,0` (`13` boîtes exclues), `1` boîte invalide exclue ; carré centré étendu dans l'image sinon réflexion, redimensionnement **Lanczos `64 × 64 px`** dans `data/processed/plantdoc_c1_64_v2/`.
- **Métriques et bootstrap** : les doublons intra-PlantDoc de même label (`d ≤ 4`) partagent un même `group_id` (`group_source = pHash`), et toutes les boîtes d'une même image partagent le même `group_id`. **Les métriques sur PlantDoc sont rapportées en F1 macro avec intervalle de confiance bootstrap à 95 % rééchantillonné strictement par `group_id` (`458` groupes au total, dont `71` pour `tylcv` — jamais par boîte)**, car les effectifs par classe sont fortement inégaux (`199` à `689` recadrages) et les boîtes d'une même image sont corrélées.

---

## 5. Limites connues et biais documentés

> **Avertissement méthodologique (restriction P1)** : Le sous-ensemble PlantVillage n'est pas un échantillon aléatoire : il se limite aux séries présentes dans `leaf-map.json` (commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`). Pour **TYLCV**, seules **`2 738` images sur `5 357` (`51,1 %`)** sont retenues (`2 619` images `UF.GRC_YLCV_Lab` exclues). Les résultats ne se généralisent pas au dataset complet.

1. **Décisions en attente de validation formelle de l'encadrante** : la validation experte de la planche PlantVillage TYLCV (`reports/tylcv_expert_review.png`) ainsi que l'exclusion PlantDoc de `tylcv-seminar-1-638.jpg` et `glyphosate.jpg` (`configs/plantdoc_exclusions.yaml`) ont été décidées par prudence méthodologique faute de retour dans les délais ; elles devront être confirmées par l'encadrante a posteriori.
2. **Faible `TEST` officiel résiduel pour TYLCV dans PlantDoc** : après exclusion de `tylcv-seminar-1-638.jpg` et `glyphosate.jpg`, le split `TEST` officiel de PlantDoc ne compte plus que **`4` images uniques (`29` recadrages C1)** pour `tylcv` (contre `8` à `11` images pour les 4 autres classes). L'évaluation externe de `tylcv` repose donc presque entièrement sur les `68` images (`660` recadrages) issues de PlantDoc `TRAIN`, avec bootstrap à 95 % par `group_id` (`71` groupes).
3. **Forte densité de boîtes par image sur PlantDoc TYLCV** : `tylcv` concentre **`689` recadrages C1 sur `72` images** (moyenne `9,6` boîtes/image, médiane brute `65 px` contre `156–251 px` sur les autres classes), ce qui accentue le déséquilibre en nombre de boîtes (`37 %` des `1 861` recadrages PlantDoc) et rend indispensable l'usage du **F1 macro** et du **bootstrap par `group_id`** (jamais par boîte).
4. **Échantillon PlantVillage P1 non aléatoire** : l'exclusion des séries hors `leaf-map.json` (`UF.GRC_YLCV_Lab`, `GH_HL`, `GHLB2`, `JR_Sept.L.S`, `Keller.St_CG`) garantit `0 %` de singletons non tracés et élimine les `148` fonds noirs purs de `late_blight`, au prix d'une diversité intra-classe de laboratoire réduite (les `2 738` images TYLCV retenues proviennent uniquement de `YLCV_GCREC` et `YLCV_NREC`, `0` fond noir).
5. **Décalage de domaine PlantVillage → PlantDoc** : feuilles isolées sur fond gris uniforme (`256 × 256`) vs plants complets en champ/serre avec occlusions, éclairages variables et arrière-plans complexes ; environ un quart des images `Tomato leaf` restent sur fond blanc uniforme (biais de fond connu).
6. **Résolution `64 × 64 px`** : lissage partiel des fines ponctuations de `Septoria leaf spot` et des détails fins d'enroulement sur les petites boîtes PlantDoc TYLCV (`32–64 px`).
