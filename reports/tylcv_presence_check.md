# Vérification de présence — Tomato Yellow Leaf Curl Virus (TYLCV)

- **Date** : 2026-12-02
- **Portée** : contrôle en lecture seule dans `data/raw/` (aucune modification de `data/splits/`, `configs/`, `src/`, aucun commit).

---

## 1. PlantVillage (`data/raw/plantvillage/raw/color/`)

- **Dépôt** : `spMohanty/PlantVillage-Dataset` (commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`).
- **Dossiers de classes tomate présents dans le dépôt (`raw/color/`, 10 classes)** :
  - `Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___Leaf_Mold`, `Tomato___Septoria_leaf_spot`, `Tomato___Spider_mites Two-spotted_spider_mite`, `Tomato___Target_Spot`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, `Tomato___healthy`
- **Dossiers tomate extraits sur disque** : `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___Septoria_leaf_spot`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___healthy`
- **Nom exact du dossier TYLCV** : **`Tomato___Tomato_Yellow_Leaf_Curl_Virus`**
- **Nombre d'images** : **`5357`** (extensions : `{'.JPG': 5357}`)
- **Vérification d'ouverture** : **`5357 / 5357`** ouvertes sans erreur (`0` erreur), résolutions `{(256, 256): 5357}`, modes `{'RGB': 5357}`.
- **Note utile pour la Phase 2 v2 (couverture `leaf-map.json`)** : **`2738`** images couvertes dans `leaf_grouping/leaf-map.json` (`51.11 %`, **`685` groupes officiels**).

---

## 2. PlantDoc (`data/raw/plantdoc/`, dépôt `pratikkayal/PlantDoc-Object-Detection-Dataset`)

- **Annotations inspectées** : `train_labels.csv` et `test_labels.csv` (dérivés des `2593` fichiers XML Pascal VOC du dépôt, commit `4730a23`).
- **Recherche sensible à la casse (`yellow`, `curl`, `TYLCV`)** : `['Tomato leaf yellow virus']` (identique en recherche insensible à la casse : `['Tomato leaf yellow virus']`).
- **Nom exact de la catégorie** : **`Tomato leaf yellow virus`**

| Split PlantDoc | Images uniques | Boîtes annotées |
| :--- | :---: | :---: |
| `TRAIN` | **70** | **787** |
| `TEST` | **6** | **42** |
| **Total (`TRAIN + TEST`)** | **76** | **829** |

- **Chevauchement de noms de fichiers entre `TRAIN` et `TEST`** : `1` (`tylcv-seminar-1-638.jpg`, soit `75` noms de fichiers distincts sur `76` entrées split×fichier).
- **Images mixtes (portant `Tomato leaf yellow virus` avec au moins une autre catégorie sur la même image)** : **`0`**.
  - Aucune image mixte détectée.
- **Note géométrique (compatibilité filtre C1)** : sur `829` boîtes, `708` ont `min(w, h) ≥ 32 px` et **`705`** passent les deux critères C1 (`min(w, h) ≥ 32 px` et `max/min ≤ 3,0`).

---

## 3. Vérification croisée & inspection visuelle

- **Correspondance documentaire et visuelle** : le dépôt `PlantDoc` (`README.md`) ne fournit pas de table de correspondance explicite avec PlantVillage, mais l'article PlantDoc (Singh et al., CoDS-COMAD 2020) mappe directement ses classes sur PlantVillage (`Tomato_Yellow_Leaf_Curl_Virus` → `Tomato leaf yellow virus`). De plus, plusieurs fichiers PlantDoc de cette catégorie nomment explicitement le virus (`TYLCV2.jpg`, `TYLCV-tomate-DB-441-170.jp`, `tylcv-seminar-1-638.jpg`) et l'inspection de la planche `reports/tylcv_presence_check.png` montre les mêmes symptômes caractéristiques (chlorose marginale/internervaire et enroulement foliaire en cuillère) ; la validation finale reste à ta discrétion sur la planche.
- **Planche visuelle (5 images PlantVillage + 5 images PlantDoc, `seed = 42`)** : `reports/tylcv_presence_check.png`
  - Échantillon PlantVillage : `f9fe9399-5c63-4a75-b9c4-83e4e79e25fb___YLCV_GCREC 2134.JPG`, `2ba77bb3-aec1-4fff-bc95-99e28c7b85f7___UF.GRC_YLCV_Lab 08483.JPG`, `0a1e2ed0-619c-43da-8c47-f8000a252954___UF.GRC_YLCV_Lab 03060.JPG`, `6b4787d4-f431-43f7-91d6-016e4ee5169f___YLCV_GCREC 2025.JPG`, `5ecb534e-cd8d-4e0d-b86f-96ee587acb3c___YLCV_NREC 2157.JPG`
  - Échantillon PlantDoc : `TRAIN/5146.jpg (5 boîtes)`, `TEST/fwa2013313115151.jpg (11 boîtes)`, `TRAIN/TYLCV2.jpg (14 boîtes)`, `TRAIN/TYLCV-tomate-DB-441-170.jpg (9 boîtes)`, `TRAIN/IMG_2687.JPG.jpg (4 boîtes)`
