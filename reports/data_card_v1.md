# Data Card v1 — AgroSynth Gen

> **Statut : Remplacée par v2 (D09)** — Voir [data_card_v2.md](data_card_v2.md) pour les partitions actives à 5 classes (`data/splits/v2/`). Les listes v1 à 4 classes restent archivées dans `data/splits/v1/` (tag `phase2-v1-4classes`).

- **Version** : `v1.0` (Phase 2 — Partitions figées avant toute génération)
- **Date** : 2026-12-01
- **Espèce** : Tomate (*Solanum lycopersicum*)
- **Classes (4)** : `healthy`, `early_blight`, `late_blight`, `septoria_leaf_spot`
- **Résolution cible du projet** : `64 × 64 px` (RGB)

---

## 1. Sources, versions et licences

| Jeu de données | Rôle dans le projet | Dépôt officiel | Commit SHA | Licence |
| :--- | :--- | :--- | :---: | :--- |
| **PlantVillage** (`raw/color`) | Source interne (`train_pool`, `train_reduced`, `val`, `test`) | `https://github.com/spMohanty/PlantVillage-Dataset` | `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` | Accès ouvert recherche (Mohanty et al., *Frontiers in Plant Science*, 2016) |
| **PlantDoc** (Object Detection) | **Test externe uniquement** (hors domaine terrain) | `https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset` | `4730a23` | **CC BY 4.0** (Singh et al., *CoDS-COMAD*, 2020) |

- Les données brutes résident dans `data/raw/` et les recadrages générés dans `data/processed/plantdoc_c1_64/` (non versionnés via `.gitignore`).
- Les listes figées avec empreintes `sha256` et `group_id` sont versionnées dans `data/splits/` :
  - `train_pool.csv`, `train_reduced.csv`, `val.csv`, `test.csv`, `plantdoc_external.csv`, `plantvillage_excluded.csv`.

---

## 2. Périmètre PlantVillage retenu (Option P1) et tailles réelles

Afin de garantir une traçabilité à 100 % des feuilles physiques (`0 %` de singletons non tracés), le périmètre interne PlantVillage est restreint aux **`3 918` images officiellement couvertes par `leaf_grouping/leaf-map.json`** (`2 353` images hors JSON sont exclues et listées avec motif `hors_leaf_map_json` dans `data/splits/plantvillage_excluded.csv`).

| Classe canonique | Classe PlantVillage | Total P1 | Groupes (tailles) | `train_pool` (groupes) | **`train_reduced`** | `val` (12 gr) | `test` (38 gr) | Exclues hors JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `healthy` | `Tomato___healthy` | 999 | 250 (`{3: 1, 4: 249}`) | 799 (200) | **100** | **48** | **152** | 592 |
| `early_blight` | `Tomato___Early_blight` | 999 | 250 (`{3: 1, 4: 249}`) | 799 (200) | **100** | **48** | **152** | 1 |
| `late_blight` | `Tomato___Late_blight` | 920 | 229 (`{4: 228, 8: 1}`) | 716 (179) | **100** | **48** | **156** | 989 |
| `septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | 1 000 | 248 (`{4: 246, 8: 2}`) | 796 (198) | **100** | **48** | **156** | 771 |
| **Total** | — | **3 918** | **977** | **3 110** (777) | **400** | **192** (48) | **616** (152) | **2 353** |

- **Écart par rapport aux cibles nominales (150 test / 50 val)** : les groupes officiels comportant 4 vues par feuille (et 3 groupes de taille 8 suite à 2 fusions `pHash` + 1 surcharge), la sélection de `38` groupes pour le test et `12` groupes pour la validation donne `152` à `156` images en test et `48` images en validation par classe, en respectant strictement la partition par groupes entiers.
- **Équité du régime réduit** : `train_reduced.csv` (`100` images/classe, tirées dans `train_pool` avec `subsample_seed = 42` de `configs/seeds.yaml`) constitue l'**unique entrée réelle** à la fois du générateur StyleGAN2-ADA et du classifieur d'évaluation.
- **Test sanctuarisé** : `test.csv` et `plantdoc_external.csv` ne servent jamais à l'entraînement, au réglage d'hyperparamètres ni au choix de seuils.

---

## 3. Règles de déduplication, de regroupement et de partition (PlantVillage)

1. **Déduplication (`imagehash.phash`, 64 bits)** : *Union-Find* à distance de Hamming **`d ≤ 4`**, un représentant déterministe par groupe. Sur le périmètre P1 (`3 918` images), **`0` doublon** n'est supprimé à `d ≤ 4`.
2. **Groupes de partition (intra-classe strict)** : *Union-Find* combinant :
   - les groupes officiels de feuilles physiques de `leaf_grouping/leaf-map.json` ;
   - les surcharges déclaratives de `configs/groupings_overrides.yaml` (**`PV-SEPTORIA-87-88`** : fusion des groupes officiels `Tomato___Septoria_leaf_spot:::87.0` et `88.0`, identifiés lors de l'audit visuel comme deux vues de la même feuille physique à `d = 8` séparées par une erreur de frontière dans `leaf-map.json`) ;
   - les paires intra-classe à distance de Hamming **`pHash d ≤ 6`** (`2` fusions inter-groupes officiels : 1 en `late_blight`, 1 en `septoria_leaf_spot`).
   - **Aucune fusion inter-classes** ; aucune fusion manuelle codée en dur.
3. **Partition sans fuite** : tirage stratifié par classe par groupes entiers (`split_seed = 42` dans `configs/seeds.yaml`).
4. **Contrôle post-partition vérifié sur la partition finale** :
   - **Bloquant** : `0` paire intra-classe `d ≤ 6` à cheval, `0` groupe officiel à cheval, `0` groupe surchargé à cheval.
   - **Informatif** : les `88` paires intra-classe à `d = 7–10` à cheval (`9` à `d = 8`, `79` à `d = 10`) ont toutes été inspectées visuellement (`reports/phash_threshold/final_d2_d7_10_page1.png` à `page8.png`) → **`88 / 88` feuilles physiques distinctes** (`0` vrai doublon).

---

## 4. Test externe PlantDoc : règles de filtrage, recadrage C1 et tailles réelles

PlantDoc est utilisé **exclusivement comme jeu de test externe** (jamais en entraînement ni en validation). Les splits `TRAIN` et `TEST` officiels de PlantDoc sont combinés après déduplication du fichier partagé, la colonne `pd_split` étant conservée afin de rapporter à la fois le score global et le score sur `TEST` officiel seul.

| Classe canonique | Classe PlantDoc | Recadrages C1 retenus (`TRAIN+TEST`) | Groupes (`group_id`) | Sous-ensemble `TEST` seul (crops) |
| :--- | :--- | :---: | :---: | :---: |
| `healthy` | `Tomato leaf` (images pures H1) | **350** | 58 | 27 |
| `early_blight` | `Tomato Early blight leaf` | **199** | 82 | 18 |
| `late_blight` | `Tomato leaf late blight` | **210** | 106 | 13 |
| `septoria_leaf_spot` | `Tomato Septoria leaf spot` | **419** | 142 | 23 |
| **Total PlantDoc** | — | **1 178** | **388** | **81** |

### Règles appliquées à PlantDoc
- **Règle H1 (`Tomato leaf`)** : seules les boîtes issues d'images « pures » (sans aucune boîte de maladie sur la même photo) sont retenues (`12` images mixtes / `34` boîtes exclues).
- **Exclusions explicites documentées** :
  - `Basil%2Binfected%2Bby%2BTomato%2BSpotted%2BWilt%2BVirus.jpg` (`2` boîtes) : espèce non tomate (basilic infecté par TSWV).
  - `mortgage-lifter-yellow-leaves-2.jpg` : **conservée** après contrôle visuel (tomate *Mortgage Lifter*, folioles vertes saines dans les 7 boîtes).
  - Fichier partagé `TRAIN`/`TEST` (`early-blight-septoria-ls-fig-3.jpg`) : copie `TRAIN` exclue (`2` boîtes), copie `TEST` conservée.
  - **3 paires de doublons exacts (`d = 0`) à labels contradictoires** (**toutes copies exclues** = `6` images, `23` boîtes) :
    1. `MPC105550.jpg.rendition.largest.550.jpg` (`septoria`) ↔ `MPC105550.jpg.rendition.largest.ss.jpg` (`early_blight`)
    2. `b54d0e40027ff5e90e8ba7e1e9abf9bd--garden-guide-garden-ideas.jpg` (`early_blight`) ↔ `b54d0e40027ff5e90e8ba7e1e9abf9bd.jpg` (`septoria`)
    3. `p1020084s.jpg` (`early_blight`) ↔ `tomato_late-blight_04_zoom.jpg` (`late_blight`)
  - **Proximité PlantVillage (`d ≤ 10`)** : `3` images entières (`5008922249_880e15c21f.jpg`, `TomatoLateBlightTop.jpg`, `early-blight-or-target-spot-alternaria-solani-lesions-on-a-tomato-BY9J8R.jpg`) + `5` crops individuels post-recadrage exclus, garantissant `0` paire PlantDoc ↔ PlantVillage à `d ≤ 10`.
- **Recadrage C1** : *clamping* des coordonnées aux bornes `[0, W] × [0, H]`, filtres `min(w, h) ≥ 32 px` (`9` boîtes exclues), `max(w, h) / min(w, h) ≤ 3,0` (`10` boîtes exclues) et boîtes invalides (`1` boîte exclue) ; découpe carrée centrée étendue dans l'image lorsque possible (sinon *padding* par réflexion), puis redimensionnement **Lanczos** à `64 × 64 px` (sauvegardé en PNG dans `data/processed/plantdoc_c1_64/`).
- **Règle de regroupement et bootstrap** : les doublons intra-PlantDoc de même label (`d ≤ 4`) partagent un même `group_id` (`group_source = pHash`), et toutes les boîtes issues d'une même image partagent le même `group_id`. **Les métriques sur PlantDoc sont rapportées en F1 macro avec intervalle de confiance bootstrap à 95 % rééchantillonné par `group_id` (`388` groupes, jamais par boîte)**, car les effectifs par classe sont inégaux (`199` à `419` recadrages) et les boîtes d'une même image sont corrélées.

---

## 5. Limites connues et biais documentés

> **Avertissement méthodologique** : Le sous-ensemble PlantVillage n'est pas un échantillon aléatoire : il se limite aux séries présentes dans `leaf-map.json` (commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`). Les résultats ne se généralisent pas au dataset complet.

1. **Échantillon PlantVillage P1 non aléatoire** : la restriction aux images présentes dans `leaf-map.json` (séries `RS_*` et `Matt.S_CG`) exclut les séries `GH_HL`, `GHLB2`, `JR_Sept.L.S` et `Keller.St_CG`. Elle garantit `0 %` de singletons non tracés et **supprime intégralement le biais des `148` fonds noirs purs** concentrés sur `Tomato___Late_blight` hors JSON, au prix d'une réduction de la diversité intra-classe de laboratoire.
2. **Fonds uniformes de PlantVillage vs domaine naturel de PlantDoc** : PlantVillage consiste presque exclusivement en feuilles isolées posées sur fond gris studio uniforme (`256 × 256`), tandis que PlantDoc présente des feuilles en champ/serre avec occlusions, éclairages variables et arrière-plans complexes. Une chute forte de performance lors du transfert **PlantVillage → PlantDoc** est attendue et fait partie intégrante des hypothèses évaluées.
3. **Biais de fonds blancs sur la classe saine PlantDoc (`Tomato leaf`)** : environ un quart des images `Tomato leaf` (`19 / 72` à l'inventaire initial) proviennent de photos détourées sur fond blanc uniforme (contre `0 %` en `early_blight` et `< 5 %` en `late_blight`/`septoria`), ce qui peut favoriser artificiellement le rappel sur `healthy` dans PlantDoc.
4. **Labels bruités dans PlantDoc** : issu d'un *scraping* web annoté manuellement, PlantDoc contient un bruit d'étiquetage documenté (illustrés par l'erreur d'espèce sur le basilic et les 3 doublons exacts à labels contradictoires). Aucun filtrage manuel subjectif supplémentaire n'a été pratiqué afin d'éviter un biais de sélection.
5. **Faible taille du split `TEST` officiel de PlantDoc** : `TEST` seul ne compte que `81` recadrages (`13` à `27` par classe), d'où des intervalles de confiance bootstrap larges ; l'usage conjoint `TRAIN + TEST` (`1 178` recadrages sur `388` groupes) améliore la puissance statistique tout en conservant le rapport séparé sur `TEST` seul.
6. **Résolution `64 × 64 px`** : à cette résolution, les petites ponctuations nécrotiques caractéristiques de `Septoria leaf spot` sont partiellement lissées, ce qui peut accroître la confusion avec `Early blight` sur les images de terrain PlantDoc.

---

## 6. Archivage (v1 — 4 classes)

- **Date d'archivage** : 2026-12-02
- **Tag Git figé** : `phase2-v1-4classes` (posé sur le commit `b27b392`, avant déplacement des listes)
- **Emplacement archivé** : `data/splits/v1/` (fichiers déplacés sans aucune modification)

| Fichier archivé (`data/splits/v1/`) | Nb lignes | Empreinte `sha256` |
| :--- | :---: | :--- |
| `train_pool.csv` | 3 110 | `a1e1e9ab4fe715316f4201542a452f9ba6d7257398f067db275b8dbb5e0c1c05` |
| `train_reduced.csv` | 400 | `58bda6454c17a246c0eee02110340fb549fbca0ddb5c7e289e7a7625c62effbb` |
| `val.csv` | 192 | `047c37cb2dd698de301043d209d38d852248d00abc7430a2ee491fb1056b721a` |
| `test.csv` | 616 | `d751b7993092c14fdd4702306fe5d8d210d0855fd0808fa1006b33e687fd60ff` |
| `plantdoc_external.csv` | 1 178 | `969bddfdb12bd91c7ebaaa0655a8237478ce101c837728b0a67470c32e8721a9` |
| `plantvillage_excluded.csv` | 2 353 | `40259ebafff2f8e108870091892a6ae0dc2649b830bca487bd9ae8b427e2614c` |
