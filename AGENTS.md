# AGENTS.md

> Lire aussi [NOTES.md](NOTES.md) avant de toucher au dataset ou à l'entraînement : problèmes rencontrés, mesures et
> pièges déjà identifiés.

## But du projet

Générer des datasets synthétiques pour **fine-tuner PaddleOCR (détection + reconnaissance) sur des sous-titres
français d'anime**, afin d'OCRiser :
- les **hardsubs** de vidéos, via [VideOCR](https://github.com/timminator/VideOCR) ;
- les **sous-titres DVD/VobSub** (images transparentes), via [Subtitle Edit](https://github.com/SubtitleEdit/subtitleedit).

Le livrable final n'est pas ce code mais des **modèles exportés que l'on dépose à la place des modèles officiels** dans
ces deux logiciels. Toute décision doit donc être jugée par rapport à ce que ces logiciels font à l'inférence.

## Contraintes imposées par les logiciels cibles

- Les deux logiciels lancent le PaddleOCR-Standalone de timminator (PaddleOCR 3.7, Paddle 3.2.2 CPU / 3.3.1 GPU) en
  sous-processus. Pour le français, ils chargent **`PP-OCRv6_small_det` / `PP-OCRv6_small_rec`** (`medium` en mode
  serveur).
- Aucun paramètre de détection n'est réglable : le pipeline OCR impose **`thresh 0.3`, `box_thresh 0.6`,
  `unclip_ratio 1.5`, `limit_side_len 64` / `limit_type min`** (`paddlex/configs/pipelines/OCR.yaml`). Ne pas proposer
  de « monter l'unclip » : tout doit être compensé à l'entraînement.
- Un modèle perso se dépose en remplaçant le dossier du modèle officiel (`inference.json`, `inference.pdiparams`,
  `inference.yml`). `Global.model_name` dans `inference.yml` doit être exactement le nom du dossier, sinon PaddleX
  refuse le modèle.
- VideOCR réduit les crops vidéo à 720 px de large max. Subtitle Edit entoure chaque image VobSub d'un cadre noir de
  10 px puis d'un cadre transparent de 10 px (reproduit par `simulate_CreateDoubleBorder` dans `disturb.py`). Sa
  conversion par lot ne garde d'abord qu'une couleur, en noir sur blanc (option « Isolate VobSub colors for OCR », cochée
  par défaut, reproduite par `color_isolation.py`). Sa fenêtre d'OCR ne le fait pas.

## Architecture

Le paquet `PaddleOCRAnimation/` produit des données ; l'entraînement se fait dans un clone séparé de PaddleOCR.

1. **Rendu** (`video/`) : `Video` extrait frames, pistes et polices des MKV (ffmpeg/ffprobe). `sub/RendererClean.py`
   est un binding ctypes de **libass, embarquée** dans `libs/linux` et `libs/Windows`. `DocumentPlus` étend la lib
   `ass`.
2. **Boîtes GT** (`video/Video.py: get_subtitle_boxes`, `video/utilis.py`) : une boîte par ligne. Elle est déduite du
   canal alpha du rendu libass (`detect_text_line_xyxy`), puis paddée (`padded_box_from_xyxy`). Les
   marges sont en proportion de la hauteur du texte sur les quatre côtés (`padding_to_pixels` dans `sub/box.py`). Une
   variante « baseline » (bord bas incliné) sert uniquement au dataset rec.
3. **Génération** (`dataset/create_dataset.py: create_ocr_dataset` → `utilis/create_dataset_utilis.py`) : pour chaque
   instant tiré au hasard, l'outil produit :
   - la frame avec sous-titres ;
   - une frame sans texte (exemple négatif) ;
   - des petites images transparentes façon VobSub (`events_to_dataset.py`), dont une sur quatre en noir sur blanc comme
     dans la conversion par lot de Subtitle Edit (`utilis/color_isolation.py`, nom en `_iso.png`).

   L'augmentation est dans `utilis/disturb.py` : style, texte (ponctuation, mots seuls…) et image (crop, flou, JPEG…).
   Toute transformation géométrique d'image doit mettre à jour les `Box` associées.

   La langue est tirée à chaque instant (`utilis/languages.py`) : `preferd_sub_language`, plus les parts demandées dans
   `secondary_languages`. Elle est écrite dans le nom des images (`_s<piste>_<langue>_t<instant>`), donc aussi dans
   celui des crops rec. Les mots et la ponctuation propres au français ne sont ajoutés qu'aux pistes `fre`.

   La police est remplacée dans 60 % des styles modifiés (`utilis/fonts.py`) : tirage d'un groupe, puis d'une famille parmi
   celles du dépôt (`libs/fonts/standard`, `stylized`, `monospace`, `decorative`). La chance de chaque groupe se règle avec
   `font_group_weights`. N'y mettre que des polices libres, car le dépôt est public (licences dans `libs/fonts/README.md`).
   Les polices très déformées sont rares dans les images det, pour ne pas y ajouter de fausses boîtes. Le rec en reçoit à part :
   `dataset/font_crops.py: create_font_crops` (étapes dans `utilis/font_lines.py`) dessine des dialogues des pistes extraites
   sur les images sans texte du même split. Le nom du crop contient sa police (`_font<n°>_<famille>_0.png`).
4. **Formats PaddleOCR** (`dataset/detDataset.py`, `recDataset.py`) :
   - det : `chemin\t[{"transcription": ..., "points": [[x,y]×4]}]` ; la transcription `###` marque une zone à
     ignorer ;
   - champs en plus du det, ignorés par PaddleOCR et réservés à nos outils : `baseline_points`, `font` (famille dessinée),
     `italic` et `bold` (écrits seulement s'ils sont vrais) ;
   - rec : `chemin\ttexte`, sans autre colonne. `detDataset.to_rec_dataset` découpe les crops rec à partir des boîtes GT.
     Le nom du crop, `<image det>_<i>`, donne la ligne `i` de l'image det, donc sa police.

   Police, italique et gras viennent de `Video.get_subtitle_boxes`. `sub/line_style.py` applique les balises au style de la
   ligne, puis `sub/drawn_fonts.py` donne la police choisie par libass, lue dans ses messages (`Context.get_drawn_font`).
5. **Éval / usage** (`use_paddle/`) : `eval/utilis.py` compare le pipeline `PaddleOCR` (det + rec) au GT :
   - appariement IoU ;
   - CER et WER ;
   - une métrique dédiée aux « ... ».

   `eval/rec_errors.py` classe les erreurs du rec seul (points, espaces, majuscules). `inspection.py` charge des
   modèles exportés, dessine les boîtes et capture les crops envoyés par le det au rec.

   `vobsub.py` OCRise un `.idx`/`.sub` via `vobsub2png` (binaire embarqué).
6. **Configs d'entraînement** (`fine_tunning_paddleOCR/`) : les configs v6 sont la référence, les v5 sont historiques.
   `ppocr_ext/` contient du code **à copier dans le clone PaddleOCR**.
7. **Notebooks** (`notebooks/`) : `01_create_dataset.ipynb` (dataset complet, avec contrôles) et
   `02_evaluate_models.ipynb` (comparaison de modèles). Ils ne font qu'appeler le paquet : toute fonction va dans
   `PaddleOCRAnimation/`, et ils se committent sans leurs sorties.

## Décisions volontaires (ne pas « corriger » sans en discuter)

- **Kernels DB calibrés** : `MakeShrinkMapUnclip` / `MakeBorderMapUnclip` (`ppocr_ext/make_unclip_calibrated_map.py`)
  remplacent `MakeShrinkMap` / `MakeBorderMap`. Le kernel est calculé pour que l'unclip 1.5 de l'inférence restitue
  exactement la boîte GT. Avec un `shrink_ratio` fixe de 0.4, une ligne longue revient environ 25 % de sa hauteur trop
  courte à chaque bout. Conséquence : **la boîte GT est la boîte que le modèle sortira**, donc la convention de padding
  des boîtes compte directement. Elle est plus large à droite (0,3 fois la hauteur contre 0,1) pour toutes les lignes, car le
  rec a besoin de cette place pour lire les « ... » finaux (mesures dans `NOTES.md`).
  - Installation : copier le fichier dans `<PaddleOCR>/ppocr/data/imaug/`, puis ajouter
    `from .make_unclip_calibrated_map import MakeShrinkMapUnclip, MakeBorderMapUnclip` dans son `__init__.py`.
  - `unclip_ratio` est défini une seule fois (ancre YAML dans `PostProcess`).
- **Recadrage serré d'un lot sur deux** (det) : `TightCropCollator` (`ppocr_ext/tight_crop_collator.py`), activé par
  `Train.loader.collate_fn`. Sans lui, les petites images façon VobSub ne sont vues qu'entourées de noir (cadre de
  640 × 640 de `RandomCrop`), et le modèle perd leur détection (mesures dans `NOTES.md`).
  - Installation : copier le fichier dans `<PaddleOCR>/ppocr/data/`, puis ajouter
    `from .tight_crop_collator import TightCropCollator` dans `collate_fn.py`, au même endroit.
- **W&B sans les poids** (`wandb.upload_model: false`) : PaddleOCR n'a pas cette option, elle vient de
  `ppocr_ext/wandb_upload_model.patch`.
  - Installation : `git apply <ce dépôt>/fine_tunning_paddleOCR/ppocr_ext/wandb_upload_model.patch` depuis `<PaddleOCR>`.
- **`PostProcess` et `Eval/DetResizeForTest` du det = valeurs du pipeline** (0.3 / 0.6 / 1.5, 64 / min) et non celles
  de la config officielle v6 (0.2 / 0.45 / 1.4), pour que le hmean de l'éval reflète l'usage réel.
- **Rec : `max_text_length: 25` gardé** pour le premier fine-tune v6.
  - Le paramètre ne sert pas à l'inférence : la tête MultiHead ne renvoie que la sortie CTC en éval.
  - Il est couplé à la largeur d'entraînement de 320 px.
  - Les lignes de plus de 23 caractères sont ignorées en silence à l'entraînement (l'encodeur NRTR réserve 2 places).
  - Le monter implique de doubler la largeur (`RecConAug.image_shape`, `scales`), mais **jamais** le `RecResizeImg`
    de l'`Eval`, dont la valeur est exportée et fixe la largeur minimale à l'inférence.
- **Rec : dictionnaire `ppocr/utils/dict/ppocrv6_dict.txt`** (celui du modèle v6) et `use_space_char: true`. Un autre
  dictionnaire change la taille de la dernière couche, qui est alors initialisée au hasard sans erreur. Vérifier
  l'absence de `not in model` ou `shape mismatch` dans le log.
- **Dataset : ne jamais retirer une étiquette en laissant le texte visible**, sinon le det apprend à l'ignorer. Mieux
  vaut sauter l'image entière, comme pour le karaoké découpé (`is_split_karaoke`).
- **Crops à polices rares dans un fichier à part** : `recTrain_polices.txt`, toujours **en dernier** dans `label_file_list`, et dosé
  par `ratio_list` (raisons dans `NOTES.md`). `recTest_polices.txt` s'évalue à part, pas dans le bloc `Eval`.
- **Méthode** : partir des configs officielles, ne changer qu'un paramètre à la fois et le mesurer.
  - Candidat suivant si les mots sont collés : `RecConAug` (`prob: 0`). Il concatène deux crops sans insérer d'espace
    dans le label.
  - Candidat suivant côté det : l'augmentation officielle (rotation ±45°, `Resize` 0.1–2), qui est hors domaine pour
    des sous-titres.

## Commandes

```bash
pip install -e .                 # paquet en mode éditable (ffmpeg et ffprobe doivent être dans le PATH)
pip install pytest
python -m pytest tests           # les fichiers de test sont nommés *_test.py
python -m pytest tests/sub_test.py::test_sort_event
```

- Les tests utilisent `examples/data/` (MKV, `.ass`, `.idx`) et écrivent dans `tests/tmp/`.
- `requirements.txt` et `pyproject.toml` sont incomplets : `dataset/detDataset.py` importe `paddlex` dès l'import, et
  `use_paddle/` a besoin de `paddleocr`, `shapely`, `pyclipper` et `jiwer`.

**Créer un dataset** avec `notebooks/01_create_dataset.ipynb`, ou en Python :
```python
create_ocr_dataset(main_mkv_path=..., dataset_path=..., p_timing=0.01, secondary_languages={'eng': 0.15})
```
Un appel pour le train et un pour le test, avec des séries différentes (voir `NOTES.md`). Dans un script, placer l'appel
sous `if __name__ == '__main__':`, car chaque épisode est traité dans un nouveau processus. Sans `dataset_path`,
le dossier `dataset/` (ignoré par git) est créé dans le répertoire courant, avec `det_images/`, `extracted_subs/` et
`attachements/`.

**Entraîner** depuis la racine du clone PaddleOCR (v3.7 minimum, nécessaire pour PP-OCRv6) :
```bash
PYTHONPATH="$PWD" ../PaddleOCRAnimation/.venv/bin/python tools/train.py -c ../PaddleOCRAnimation/fine_tunning_paddleOCR/PP-OCRv6_small_det.yml -o wandb.name=<nom du run>
```
- `wandb.name` : même nom que le dossier de `Global.save_model_dir`, à changer dans la config **avant chaque run**, sinon
  les poids du précédent sont écrasés.
- Un seul `-o`, avec toutes les options à la suite (`-o a=1 b=2`) : un second `-o` efface le premier.
- `fine_tunning_paddleOCR/commandeTrainingDetection.sh` contient les commandes historiques (v5, éval, VideOCR).
- Exporter avec Paddle 3.2.x de préférence, pour rester compatible avec le Standalone.

## Environnement

- PC fixe sous Ubuntu (RTX 4070 Ti Super 16 Go). Les MKV sont dans `/mnt/disque_video/Téléchargement/Dataser`.
- Les chemins absolus codés en dur (`/home/maxim/...`, `C:\...`, `D:\...`) datent de l'ancienne installation Windows +
  WSL et ne sont plus valables.
- Ce dépôt est maintenant cloné sous le nom `PaddleOCRAnimation`, à côté du clone PaddleOCR. Les configs v5 et les
  commandes historiques utilisent encore `../PaddleOCRAnime` : adapter les chemins avant de s'en servir.
- Le code et les commentaires mélangent français et anglais. Les docstrings récentes sont en anglais (style Google).
