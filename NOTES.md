# NOTES

## Problèmes

*Rédigé le 23 décembre 2026, à la reprise du projet.* Ces problèmes ont été rencontrés **avant la pause, il y a
quelques mois** (dernier commit : 18 avril 2026). Ils concernent le **fine-tune de PP-OCRv5**, pas la v6. Ils sont
décrits de mémoire et n'ont pas été re-testés depuis.

### Contexte du fine-tune v5

- **Modèles :** je pensais fine-tuner le det **mobile** (`PP-OCRv5_mobile_det`). Le dépôt contient aussi une config
  `PP-OCRv5_server_det`, et c'est elle que `use_paddle/vobsub.py` charge, avec `latin_PP-OCRv5_mobile_rec`.
- **Contrainte :** garder les paramètres d'inférence par défaut, notamment ne pas augmenter `unclip_ratio`.
- **Valeurs des configs au moment de la pause :**
  - det mobile : `shrink_ratio 0.6` ;
  - det server : `shrink_ratio 0.55` ;
  - les deux : `unclip_ratio 1.5`.

  `shrink_ratio` était à 0.4 auparavant, et `unclip_ratio` a été à 2.5 à une époque.

### Détection

1. **Boîtes trop courtes à gauche et à droite**, de façon presque systématique après le fine-tune.
   - C'est surtout le cas quand une ligne commence ou finit par de la ponctuation, en particulier « ... ».
   - Le modèle de base n'avait pas ce problème sur les « ... ».
   - Déjà essayé, sans succès :
     - agrandir les boîtes quand il y a de la ponctuation ;
     - agrandir toutes les boîtes ;
     - au contraire, réduire les boîtes au minimum ;
     - changer les paramètres d'entraînement.
   - Contournement partiel : remplacer « ... » par « … » dans les textes, pour que le rec rattrape une coupure du det.
     Ça a un peu aidé, sans plus.
2. **Petits mots isolés non détectés** (par exemple « Oui. »), alors qu'ils sont au milieu de l'image et assez gros.
   Ajouter au dataset des petits mots seuls tirés au hasard a un peu amélioré les choses.
3. **Le modèle de base coupe souvent une ligne de sous-titre en plusieurs boîtes.** C'était la motivation principale
   du fine-tune. Le modèle fine-tuné est globalement meilleur, mais il fait apparaître les problèmes 1 et 2.

### Compatibilité det / rec

4. **Mots collés sans espaces** (par exemple « Jeleconnais ») selon la combinaison de modèles. Ce n'est pas
   systématique : de mémoire, ça arrive surtout sur les longues lignes. Les détails exacts ont été oubliés.

   | det | rec | résultat |
   |---|---|---|
   | base | base | plus ou moins correct |
   | base | fine-tuné | correct |
   | fine-tuné | fine-tuné | mots collés |
   | fine-tuné | base | mots collés |

   J'en avais conclu que le fine-tune du det posait problème. La cause n'a pas été trouvée : le rec aplatit l'image
   qu'il reçoit.

   Comparaison faite sur un exemple, de mémoire :
   - les boîtes du det de base et du det fine-tuné étaient visuellement très proches, et pourtant le rec ne donnait
     pas le même texte ;
   - seule différence visible : le det de base sortait un rectangle, alors que la boîte du det fine-tuné avait quelques
     pixels de décalage.

   J'avais donc ajouté de l'aléatoire sur les bords des crops du dataset rec, pour l'habituer à ce genre de boîte
   (`randomize__each_point`, `randomize_padding_each_side` et `simulate_tilt` dans `detDataset.to_rec_dataset`). De
   mémoire, ça n'avait rien changé.

   Piste `max_text_length` (rec), envisagée puis abandonnée :
   - je l'avais soupçonnée à cause des longues lignes ;
   - mais le modèle de base a lui aussi `max_text_length: 25`, et il fonctionne très bien sur les longues phrases ;
   - `max_text_length: 50` rendait l'entraînement beaucoup trop long sur ma carte graphique.
5. **Côté rec**, aucun autre problème particulier.

### Environnement (Windows + WSL)

Machine : RTX 4070 Ti Super 16 Go, 32 Go de DDR5.

6. **La RAM augmente pendant l'entraînement sans jamais redescendre** (forte hausse pendant l'éval) et atteint
   rapidement 32 Go.
7. **La VRAM démarre à environ 70 % et monte au fil de l'entraînement** sans redescendre.
8. **L'espace disque de WSL est pénible à gérer** : après une suppression de fichiers, la place n'est pas rendue à
   Windows sans commandes de compactage.

### Pistes identifiées le 23 décembre 2026 (hypothèses, non vérifiées par un entraînement)

- **Problème 1, géométrie DB :**
  - Avec un `shrink_ratio` fixe et un unclip de 1.5, un modèle qui prédirait le kernel parfaitement sortirait des
    lignes longues trop courtes à chaque bout. Calcul fait avec le vrai `DBPostProcess` de paddlex : −10 px par bout
    pour une ligne de 40 px de haut avec `shrink_ratio 0.4`, et environ −6 à −8 % de la hauteur avec 0.55.
  - Les modèles de base compenseraient grâce à une carte de probabilité plus « floue ».
  - Mesure prise : les kernels calibrés de `fine_tunning_paddleOCR/ppocr_ext/`.
  - Issues similaires chez PaddleOCR : [#16557](https://github.com/PaddlePaddle/PaddleOCR/issues/16557),
    [#16210](https://github.com/PaddlePaddle/PaddleOCR/issues/16210),
    [#14691](https://github.com/PaddlePaddle/PaddleOCR/issues/14691).
- **Problème 1, cas des « ... » :** le kernel est une bande fine au milieu de la hauteur de la ligne. Au-dessus des
  points de suspension, cette bande ne contient pas d'encre, puisque les points sont sur la ligne de base.
- **Problème 1, convention des boîtes GT :**
  - Le padding horizontal par défaut valait 0,5 % de la *largeur* de la boîte, soit 0 px pour un mot court (corrigé).
  - L'étendue horizontale est calculée sur l'alpha `> 0`, entre 18 et 95 % de la hauteur de la ligne.
- **Problème 1, échelle :** `EastRandomCropData` ramène toute ligne à 640 px de large maximum à l'entraînement, alors
  que l'éval se faisait en 1080p natif.
- **Problème 4 :**
  - `RecConAug` (`prob 0.5`) concatène deux crops sans insérer d'espace dans le label.
  - Les crops rec étaient découpés depuis les boîtes GT, et non depuis les sorties du det.
  - Une boîte qui n'est pas un rectangle parfait passe par `minAreaRect` puis par une transformation de perspective au
    moment du crop. Elle peut donc donner un crop légèrement tourné, et l'écart grandit avec la longueur de la ligne,
    ce qui collerait avec « surtout sur les longues lignes ». Non vérifié : à tester en sauvegardant les crops réels
    des deux det sur le même exemple.
- **Rec :** avec `max_text_length: 25`, les lignes de plus de 23 caractères sont écartées en silence de l'entraînement.
  Ce n'est probablement pas la cause des mots collés : le paramètre n'est pas utilisé à l'inférence, puisque la tête
  MultiHead ne renvoie que la sortie CTC, et le modèle de base lit bien les longues lignes. L'effet est surtout une
  perte de données.
- **Problèmes 6 et 7 :** la RAM et la VRAM qui ne redescendent pas sont en partie normales, y compris sous Linux
  (allocateurs de Python et de Paddle). Le cache disque gardé par la VM est en revanche propre à WSL.

## Constats du 23 décembre 2026 (passage à Ubuntu, préparation du premier dataset v6)

### Pièges PaddleOCR (rec), vérifiés dans son code

- `max_text_length: 25` accepte en réalité **23 caractères** : l'encodeur NRTR réserve 2 places.
- `Global.max_text_length` **écrase** la valeur mise dans `MultiLabelEncode`. Pour séparer train et éval, il faut le
  retirer de `Global`.
- À l'éval, une ligne trop longue est remplacée par la suivante, sans avertissement : le score ne porte que sur les
  lignes courtes.
- Sans `eval_mode: True`, `RecResizeImg` écrase les lignes longues à 320 px, contrairement à l'inférence. Avec, il faut
  un batch d'éval de 1.
- **À faire :** `PP-OCRv6_small_rec.yml` n'a pas encore ces réglages. `french_PP-OCRv5_mobile_rec.yml` les a déjà.

### Pièges PaddleOCR (det), mesurés le 24 décembre 2026

- **Images sans texte ignorées en silence :** une liste de boîtes vide (`[]`) fait charger une autre image à la place.
  Mesuré avec son chargeur : 0 image sans texte chargée sur 69 tirées au train. À l'éval, les 814 du test seraient
  toutes remplacées par la même image.
- **Solution :** `detDataset.save_no_text_for_paddle` (notebook 01) écrit `paddle_det_labels/*_noText.txt`, avec une zone
  `###` de 2 px par image. À utiliser dans les configs à la place de `detImages_noText.txt`, qui garde `[]`.
- Les configs du det v5 mobile listaient aussi les images sans texte : elles n'ont probablement jamais servi.

### Premier fine-tune du det v6 (`01_leger`, 24 décembre 2026)

3 epochs, lr 1e-4, 44 min. Meilleur : epoch 2, hmean 0,925 à l'éval (officiel : 0,667). Mesuré sur le test avec les
réglages du pipeline, images à 720 px de large max sauf mention contraire :

| | officiel | epoch 2 |
|---|---|---|
| précision / rappel | 62,0 / 98,4 % | 97,8 / 96,6 % |
| images sans texte avec au moins une boîte | 30,0 % | 2,5 % |
| mots courts (6 caractères max) trouvés | 91,8 % | 88,0 % |
| petites images façon VobSub trouvées, taille d'origine | 99,7 % | 90,7 % |

- **Régression sur les petites images**, qui s'aggrave à chaque epoch (93,8 puis 90,7 puis 89,3 %). Les lignes perdues
  sont toutes retrouvées si on ajoute une marge noire autour de l'image.
- **Cause :** `RandomCrop` pose tout dans un cadre de 640 × 640, soit 93 % de noir en médiane autour de ces images. La
  config officielle fait pareil ; pourquoi le modèle officiel y résiste n'est pas établi.
- **Solution :** `TightCropCollator`. Deux essais de 250 itérations depuis l'epoch 2, identiques à part ce recadrage :

  | | sans | avec |
  |---|---|---|
  | petites images trouvées, taille d'origine | 91,0 % | 98,6 % |
  | mots courts trouvés | 88,0 % | 95,6 % |
  | précision / rappel | 97,2 / 97,1 % | 96,3 / 99,3 % |
  | images sans texte avec au moins une boîte | 3,3 % | 5,0 % |
  | idem, taille d'origine | 12,3 % | 18,6 % |

  Confirmé sur un run complet (`02_recadrage_serre`, ci-dessous).

### Deuxième fine-tune du det v6 (`02_recadrage_serre`, 24 décembre 2026)

Même config que `01_leger`, plus `TightCropCollator`.

- **Le recadrage serré est validé.** Sur 3 967 vrais VobSub recadrés comme dans Subtitle Edit, images sans aucune boîte :
  0 % (officiel : 0,15 % ; `01_leger` epoch 2 : 5,9 %). Pas plus de fausses boîtes : 2,8 % des images sans texte à
  720 px. `prob` reste à 0.5.
- **Le meilleur hmean n'est pas le meilleur modèle.** L'éval se fait en taille d'origine, loin de l'usage réel.
  `best_accuracy` (0,951) lit un peu moins bien que l'epoch 3 (0,916) : 2,7 % d'erreurs contre 2,4 % (CER) sur le bas de
  l'image à 720 px, avec le rec officiel. Partir plutôt de la dernière epoch.

### Mosaïques de VideOCR (24 décembre 2026)

- **Ce que fait VideOCR :** il réduit la zone de sous-titres à 720 px de large, colle une vingtaine d'images dans une
  grille (1500 px max), et cherche le texte sur cette grille. Une image sans boîte est jetée. Le texte est ensuite relu
  image par image.
- **Piège :** pour cette passe, il ne donne aucun réglage de taille et PaddleX réduit la grille à **960 px** (sauf si
  `resize_long` est présent dans `inference.yml`, `limit_side_len` étant ignoré). Le `limit_side_len 64` du pipeline ne
  vaut que pour la relecture.
- **Conséquence :** le fine-tune rate des sous-titres que l'officiel trouve. Ni la petite taille seule, ni la grille seule
  ne posent problème sur l'extrait testé, seulement les deux ensemble. Au moins 4 petites lignes dans une image
  n'arrivaient que dans 0,1 % des exemples d'entraînement.
- **Solution :** `detDataset.to_mosaic_dataset` (notebook 01), 3 000 mosaïques pour le train et 300 pour le test. Deux
  essais de 250 itérations depuis l'epoch 3, identiques à part 15 % de mosaïques (faites avec un prototype de la
  fonction) :

  | | officiel | epoch 3 | sans | avec |
  |---|---|---|---|---|
  | sous-titres ratés, vrai VideOCR (3 extraits, 113) | 0 | 13 | 8 | 0 |
  | rappel sur les mosaïques de test, à 960 px | 95,2 % | 80,5 % | 84,2 % | 96,2 % |
  | images sans texte avec au moins une boîte, 720 px | 30,0 % | 2,8 % | 3,0 % | 6,0 % |

  Confirmé sur un run complet (`03_mosaiques`, ci-dessous).
- **Autre solution, non retenue :** `resize_long: 1500` et `limit_type: max` dans l'`inference.yml` exporté donne aussi 0
  raté, mais il faut y penser à chaque export.
- **À évaluer à part**, à 960 px, en regardant surtout le rappel. Le bloc `Eval` n'a qu'un réglage de taille, et il est
  exporté dans `inference.yml` : ne pas le changer. Passer plutôt à `tools/eval.py`, avec `-o`,
  `Eval.dataset.label_file_list=[<.../test/det_images/mosaics.txt>]` et la liste `Eval.dataset.transforms` **entière**,
  avec `DetResizeForTest: {limit_side_len: 960, limit_type: max}` (un seul élément d'une liste ne peut pas être modifié).
- `mosaics.txt` ne doit pas s'appeler `detImages_*.txt` : les notebooks en tireraient des crops rec en double.

### Troisième fine-tune du det v6 (`03_mosaiques`, 24 décembre 2026) : modèle retenu

Même config que `02_recadrage_serre`, plus les 3 000 mosaïques. **Performances très satisfaisantes : on arrête là pour la
détection**, sauf nouveau problème trouvé à l'usage. La suite est la reconnaissance.

- **Modèle à utiliser :** `03_mosaiques/export_epoch_3/PP-OCRv6_small_det` (epoch 3, déjà exporté).
- **Vrai VideOCR**, 9 extraits de 9 séries (8 absentes du train), 374 sous-titres, avec le rec officiel :

  | | officiel | run 2, epoch 3 | run 3, epoch 3 |
  |---|---|---|---|
  | sous-titres ratés | 8 | 43 | 8 |
  | CER des sous-titres trouvés | 1,8 % | 0,9 % | 0,9 % |
  | lignes en trop | 23 | 28 | 6 |

- **Les 8 ratés ne viennent pas du modèle.** Un est un panneau compté à tort. Les 7 autres sont des textes courts que
  VideOCR saute, car il juge l'image trop semblable à la précédente : `--ssim_threshold 98` (94 par défaut) les
  récupère tous.
- **Encore une fois, le meilleur hmean n'est pas le meilleur modèle :**

  | | best_accuracy | epoch 1 | epoch 2 | epoch 3 |
  |---|---|---|---|---|
  | hmean de l'éval | 0,957 | 0,926 | 0,941 | 0,952 |
  | rappel sur les mosaïques de test, à 960 px | 95,5 % | 96,7 % | 97,5 % | 97,2 % |
  | CER, bas de l'image à 720 px | 2,7 % | 2,6 % | 2,4 % | 2,4 % |
  | images sans texte avec au moins une boîte, 720 px | 3,1 % | 4,1 % | 2,9 % | 1,7 % |

- **Vrais VobSub :** aucune image sans boîte sur 3 967 (officiel : 6).
- **Ce qui reste à gagner est dans la reconnaissance :** avec les boîtes GT, le rec officiel fait déjà 2,3 % d'erreurs
  (CER) sur le bas de l'image, contre 2,4 % avec ce det. Exemples dans `examples/data/images` : « déclarez-moi comme » lu
  « déclarez-moilcomme » (6), « Et ? » lu « Et? » (21), « ... » lu « .. » (2).

### Création du dataset

- Réglages de départ : `padding=0.1` (10 % de la hauteur de ligne ; la droite est passée à 0,3 depuis, voir plus bas) et
  `p_timing=0.02` pour le train, `0.01` pour le test. Mesuré sur un essai réduit des 98 MKV (`p_timing=0.001`) :
  - Lignes exactes du rec v6 small officiel selon le padding (874 lignes, images à 720 px de large) : 58,6 % à 0,
    61,9 % à 0.05, 64,3 % à 0.1, 67,2 % à 0.15, 65,0 % à 0.2. L'écart entre 0.1 et 0.15 n'est plus significatif avec
    des boîtes bruitées (65,7 % contre 64,5 %). Si les « ... » restent coupés, essayer 0.15 en premier.
  - 60 % des lignes dépassent 23 caractères. Lignes utiles au train du rec, extrapolées : environ 5 200 à 0.01 et
    10 400 à 0.02.
  - Marge médiane du det v6 small officiel, en % de la hauteur (272 lignes, images réduites à 720 px de large) :
    gauche 13, haut 13, droite 3, bas 1.
- Séparer train et test **par séries entières**. `train_test_split` tire image par image et `traintestsplit` crop par
  crop : un même épisode se retrouve des deux côtés.
- Rec : deux appels à `to_rec_dataset`, `max_text_length=23` pour le train et 150 pour le test, avec des chemins
  **absolus** (un chemin relatif plante). Le `.txt` est complété, pas remplacé.
- **Scores rec v5 probablement trop optimistes :** l'ancien notebook fusionnait `recTrain` et `recTest`, puis
  `save_dataset(train_prop=0.93)` remélangeait tout. Des lignes de test se retrouvaient dans le train.
- **Corrigé :** sur les petites images façon VobSub, `baseline_points` ne suivait ni la double bordure (20 px) ni le
  redimensionnement, d'où des crops rec décalés. Mesuré sur un essai Monogatari : 21 lignes sur 291. Les datasets
  générés avant sont touchés.
- **Corrigé :** `to_rec_dataset` enregistrait les crops rec avec le rouge et le bleu inversés (image BGR sauvegardée par
  PIL). PaddleOCR convertit lui-même en BGR à la lecture : les fichiers doivent garder leurs vraies couleurs. Les crops
  générés avant sont à refaire.
- **Durée du découpage rec :** `to_rec_dataset` prenait une dizaine de minutes pour 32 370 images, car il les décodait toutes,
  une par une, alors que 9 476 ont une ligne utile. Il saute maintenant les autres et utilise des threads : 13 s, avec des crops
  identiques. Le `.txt` n'est écrit qu'à la fin : un découpage interrompu n'est plus pris pour un dataset complet.
- S'il y a plusieurs pistes françaises, le choix est **aléatoire** : deux essais du même MKV peuvent différer.
- **Temps de génération :** surtout du décodage vidéo (environ 80 % du CPU en HEVC et H.264), car chaque image oblige à
  repartir de l'image clé précédente. `FrameReader` décode une seule fois le passage commun à des instants proches, avec
  un thread par vidéo ouverte. Le reste est limité par le GIL de Python, d'où un processus par épisode
  (`parallel_videos`). Mesuré avec `p_timing=0.02` sur 4 épisodes : 132 s au départ, 103 s avec `FrameReader`, 85 s avec 4
  épisodes à la fois (4,7 Go de RAM au pic). Sur 8 épisodes, 6 à la fois ne va pas plus vite que 4.
- Chaque épisode a son propre processus : si libass plante, seul cet épisode est perdu. Il est signalé à la fin, et ses
  images déjà écrites restent sur le disque sans étiquette.
- **Corrigé :** OpenCV se positionne en comptant les images, ce qui est faux quand la cadence varie (jusqu'à 0,86 s
  d'écart sur Sayonara Zetsubou Sensei). `FrameReader` suit l'horodatage. Seul le décor était décalé, pas les étiquettes.
- Ne pas créer de sous-classe de `cv2.VideoCapture`, même dans un test : Python plante au hasard plus tard. Utiliser
  `tests/video_capture_proxy.py`.
- L'OpenCV installé (4.10) ne lit pas l'AV1 (10 MKV sur 98) : `FrameReader` passe alors par ffmpeg. School Days
  reste ignoré, ses pistes françaises étant des images. Les couleurs diffèrent un peu entre les deux : OpenCV utilise la
  matrice BT.601 même pour une vidéo BT.709.
- Étiquettes nettoyées à l'écriture (`clean_label_text`) : `\h` et les espaces spéciaux deviennent un espace normal, et
  les bords sont coupés. L'espace insécable n'est pas dans le dictionnaire v6 : PaddleOCR l'ignorait en silence.
- Petites images façon VobSub : elles viennent maintenant du rendu dont les couches sont fusionnées, recadré autour des
  boîtes. Avant, une ombre ou un flou pouvait être enregistré seul avec l'étiquette du texte. Les textes illisibles une
  fois la transparence retirée (contraste < 40 sur 255) sont écartés.
- **Corrigé :** `eventWithPil.get_bounding_box` calculait le bas de la boîte avec la coordonnée x, ce qui faussait la
  fusion des couches.

### Polices

- libass remplace une police absente ou incomplète sans erreur, souvent par Noto Sans. Pour le voir : lignes
  `fontselect` du log, avec `ass_log_level='INFO'`.
- Le champ `font` des étiquettes det donne la police dessinée, pas celle du style : « Myriad Pro Light SemiExt »,
  « Jesaya Free » ou « Amaranth » deviennent `Noto Sans`. Vérifié sur 43 553 lignes de 160 pistes : aucune sans police.
- L'italique d'une ligne diffère de celui de son style dans 6 % des cas, à cause des balises, et le gras dans 3 %. Une balise
  vaut aussi pour les lignes suivantes : `split_dialogue` la recopie.
- Les datasets générés avant ce champ (26 décembre 2026) ne l'ont pas, et il ne peut pas être retrouvé après coup.
- Les polices d'un MKV ne servent qu'à cet épisode. Celles du tirage aléatoire viennent du dépôt
  (`PaddleOCRAnimation/libs/fonts`), et non plus du système.
- Une police sans « € » est acceptée (libass le dessine avec une autre police). Une police qui dessine le même faux glyphe
  pour tous les accents est refusée, comme « Expletive Deleted » : l'image ne correspondrait pas à l'étiquette.

## Premiers tests de PP-OCRv6 non fine-tuné (23 décembre 2026)

Testé sur les images de test du dépôt (`examples/data/`), **pas sur un vrai dataset généré** : un seul anime (Banner of
the Stars, hardsub) et quelques VobSub. À confirmer sur d'autres animes.

- **Globalement presque parfait**, en dehors des points ci-dessous.
- **Mieux qu'en v5 :** une ligne est beaucoup moins souvent coupée en plusieurs boîtes.
- **Toujours présent :** des boîtes sont détectées sur des éléments de l'animation qui ne sont même pas du texte.
- **Rare :** de la ponctuation sort de la boîte, surtout quand le fond la sépare par hasard totalement de la phrase.
- **Moins bien qu'en v5 :** tout le japonais est détecté et lu. En v5, il était éliminé par son score bas.
- **Vu une fois :** « Et? » lu à la place de « Et ? », alors que l'espace est clairement visible à l'image.

## Langue secondaire dans le dataset (26 décembre 2026)

- **Problème :** le rec `02_polices`, utilisé dans Subtitle Edit sur un DVD anglais (Yugo, 3 626 images), lit `l` à la
  place de `I` 151 fois, contre 7 pour le rec officiel. Il écrit aussi « ? ! » pour « ?! » et oublie des espaces après
  la ponctuation.
  - Le train contenait 149 fois « l' » et jamais « I' ». `01_leger` fait la même erreur (148) : les polices aléatoires
    n'en sont pas la cause.
  - Le test ne contenait aucun « I' », donc le score ne montrait rien.
- **Solution :** `secondary_languages={'eng': 0.15}`. La part de 15 % est un point de départ. Elle corrige bien les « I »
  (`03_anglais_isolation`, ci-dessous).
  - La langue est tirée à chaque instant. Les vidéos avec une piste anglaise complète compensent les autres : ici 43 MKV
    sur 89 au train et 4 sur 12 au test (Nichijou), avec 31 % et 40 % d'anglais.
  - Une vidéo sans piste dans la langue principale est toujours ignorée, même si elle a une piste anglaise.
  - Le nombre total d'images ne change pas : pour garder autant de français, augmenter `p_timing` (diviser par 0,85).
- **Corrigé :** le filtre des pistes incomplètes cherchait « sings » au lieu de « signs ». Les pistes « Signs & Songs »
  pouvaient donc être choisies.
- **À lire à l'éval :** le tableau par langue du notebook 02. Une baisse sur le français seul doit faire réduire la part
  d'anglais.

## Isolation des couleurs des VobSub (26 décembre 2026)

- **Vérifié dans Subtitle Edit** (branche principale, commit 68f7a00, même algorithme qu'en 5.5.0) : la conversion par lot
  garde la couleur qui touche le moins le fond transparent, et non la plus fréquente comme le dit l'infobulle. Le reste
  devient blanc.
- **Reproduit dans le dataset** pour une petite image sur quatre (`p_isolated_colors=0.25`), et pour les vrais VobSub. Part
  choisie sans mesure. Premier résultat : `03_anglais_isolation`, ci-dessous.
  - Sur les 3 626 images du DVD de Yugo, les pixels gardés sont les mêmes que ceux d'une autre réécriture de
    l'algorithme. Le code C# lui-même n'a pas été exécuté.
  - Le rendu libass a des dizaines de nuances : il est d'abord mis à la taille d'un DVD, puis réduit à 3 couleurs visibles.
  - Les lignes gardent au moins 20 px de haut. Sans cela, les petits panneaux devenaient illisibles.
- **Une image dont une partie du texte disparaîtrait n'est pas isolée** (29 sur 3 626 pour Yugo, un panneau blanc avec un
  dialogue jaune) : l'étiquette serait fausse. L'entraînement ne peut donc pas corriger ces pertes dans Subtitle Edit : il
  faut y décocher l'option.
- Rec seul sur 97 lignes isolées, tirées de séries du train : 23 % de lignes fausses pour l'officiel, 12 % pour `02_polices`.

## Deux épisodes de Yugo comme vrais VobSub (26 décembre 2026)

- **Ajoutés au train** dans `01_create_dataset.ipynb` (`VOBSUBS`) : épisodes 1 et 11 du DVD anglais, un par histoire et parmi
  les plus riches en « I ». Fichiers dans `examples/data/subs/`.
- Les SRT viennent de l'OCR de Subtitle Edit, puis ont été **comparés à chacune des 617 images** : 42 sous-titres corrigés
  (`l` à la place de `I`, espaces, points de suspension, lignes perdues par l'isolation). Les fautes du DVD sont gardées.
- Résultat : 617 images et 864 lignes pour le det, mais seulement 257 lignes d'au plus 23 caractères pour le rec. Sur les
  134 lignes avec un « I » isolé, 18 seulement passent cette limite (13 dans le reste du train).
- Yugo ne peut plus servir de test indépendant : les autres épisodes ont la même police.
- **Bug corrigé :** `adjust_box_to_baseline` rend parfois la boîte reçue, et `vobsubpng_to_eventWithPilList` la décalait alors
  deux fois. La génération depuis les MKV en fait déjà une copie : les datasets existants ne sont pas touchés.

## Troisième fine-tune du rec v6 (`03_anglais_isolation`, 26 décembre 2026)

Même config que `02_polices`, sur le dataset régénéré : 15 % d'anglais, crops isolés et deux épisodes de Yugo. Epoch 15.

- **Ne pas comparer les courbes W&B des deux runs :** le test a changé, et il est plus dur. Mesuré sur le nouveau test :

  | lignes exactes | officiel | `02_polices`, epoch 9 | `03`, epoch 15 |
  |---|---|---|---|
  | total (1 368) | 68,7 % | 90,1 % | 91,0 % |
  | français (1 154) | 66,7 % | 91,2 % | 91,9 % |
  | anglais (214) | 79,4 % | 83,6 % | 86,0 % |
  | isolées (83) | 71,1 % | 77,1 % | 81,9 % |

  L'écart total entre `02` et `03` (39 lignes gagnées, 26 perdues) peut être du hasard.
- **Vrais VobSub**, lignes découpées par le det `04_polices_endings` :

  | | officiel | `02_polices`, epoch 9 | `03`, epoch 15 |
  |---|---|---|---|
  | Yugo, épisodes 2, 6 et 10 : `l` à la place de `I`, en couleur (950 lignes) | 2 | 31 | 1 |
  | idem, isolé (946 lignes) | 5 | 27 | 3 |
  | Excel Saga et A1, en français : lignes fausses (1 136) | 41 | 12 | 21 |

  - Yugo a la même police qu'au train : à confirmer sur un autre DVD anglais.
  - Pour le français, seules les lignes où les modèles divergent ont été vérifiées. Une erreur commune à tous n'est donc
    pas comptée. Chaque ligne y est deux fois, en couleur et isolée.
- **À utiliser en attendant :** `03`, epoch 15 pour un DVD anglais, `02_polices`, epoch 9 pour un DVD français.

### Même config, autre graine (`04_graine_2`, `Global.seed=2`) : la baisse en français se reproduit

- Lignes fausses sur les 1 136 lignes de DVD français, par epoch :

  | | 3 | 6 | 9 | 12 | 15 |
  |---|---|---|---|---|---|
  | `01_leger` | | | 38 | 16 | 22 |
  | `02_polices` | 21 | 20 | 12 | 13 | 19 |
  | `03_anglais_isolation` | | 35 | 23 | 34 | 21 |
  | `04_graine_2` | | 24 | 31 | 23 | 28 |

  Une seule epoch ne suffit pas pour comparer deux runs. Le nouveau dataset est le premier suspect, sans certitude : il n'y a
  qu'un run avec l'ancien, qui n'existe plus.
- Les « I » restent corrigés (Yugo : 0 erreur en couleur, 1 en isolé). Test : 89,8 % à l'epoch 15, moins bien que `03`.
- Les lettres doubles avalées (« letres ») touchaient surtout le `03` (3 à 10 lignes par epoch, contre 0 à 2 ailleurs).
  Les « ... » lus « .. » touchent **tous** les runs.
- **Les points se perdent surtout sur les lignes de plus de 23 caractères**, absentes du train du rec. Lignes avec « ... »
  des DVD où des points sont perdus, epochs 9 (`02`) et 15 (`03`, `04`) :

  | | officiel | `02` | `03` | `04` |
  |---|---|---|---|---|
  | 23 caractères au plus (88) | 1 | 1 | 1 | 2 |
  | plus de 23 (65) | 6 | 5 | 8 | 18 |

- Cette piste de la longueur est trompeuse : la cause est la marge à droite (ci-dessous).

### « ... » lus « .. » : il manque de la marge à droite (26 décembre 2026)

- **Mécanisme :** le rec découpe l'image en pas de 8 px (à 48 px de haut) et ne lit qu'un caractère par pas. Deux caractères
  identiques demandent un pas vide entre eux, donc « ... » demande 5 pas, soit 40 px. Dans les VobSub, les points sont à 9 px
  l'un de l'autre et la boîte s'arrête 12 px après le dernier : la place manque.
- **Pourquoi surtout les lignes longues :** une ligne courte est complétée par du noir jusqu'à 320 px, ce qui donne la place.
- **Mesuré** sur les lignes de plus de 23 caractères qui finissent par « ... » (fins mal comptées) :

  | | officiel | `02`, epoch 9 | `03`, epoch 15 | `04`, epoch 15 |
  |---|---|---|---|---|
  | DVD français (61), telles quelles | 5 | 5 | 7 | 14 |
  | idem, 16 px de noir ajoutés à droite | 1 | 0 | 0 | 0 |
  | idem, 64 px de fond ajoutés à gauche | 8 | 7 | 8 | 13 |
  | test (83), telles quelles | 27 | 16 | 13 | 20 |
  | idem, 16 px de noir ajoutés à droite | 5 | 0 | 1 | 1 |

  Le modèle officiel a donc le même défaut. Étirer l'image de 25 % le corrige aussi, la serrer de 15 % l'aggrave.
- **4 à 8 px suffisent** (8 à 17 % de la hauteur du crop) : sur les 1 136 lignes de DVD, `03` passe de 22 à 15 lignes fausses et
  `04` de 24 à 10, sans dégrader nettement les autres lignes. Avec 320 px de noir, les erreurs reviennent.
- **Ce n'est la faute ni du det ni du rec fine-tunés :** la limite est dans l'architecture du rec, et le det décide de la
  place. Fins en « ... » mal lues sur 141, DVD français, selon le couple :

  | rec | det officiel | det `03_mosaiques` | det `04_polices_endings` |
  |---|---|---|---|
  | officiel | 26 | 10 | 8 |
  | `02`, epoch 9 | 26 | 9 | 6 |
  | `03`, epoch 15 | 32 | 16 | 10 |
  | `04`, epoch 15 | 39 | 25 | 20 |

  Marge droite médiane, pour un crop de 48 px de haut : 3,6 px, 7,3 px et 8,0 px. Les deux det rendent à peu près la marge
  apprise.
- **Choix : marge à droite de 0,3 fois la hauteur du texte** (`padding=(0.1, 0.1, 0.3, 0.1)`), pas encore validé par un
  entraînement. Fixe (une cible aléatoire serait apprise de façon floue) et sur toutes les lignes, pas seulement celles en
  « ... ». L'essai fait en v5 (« agrandir toutes les boîtes ») datait d'avant les kernels calibrés. Mesuré sur 754 lignes de
  test (images vidéo à 720 px de large, boîtes GT), seule la marge à droite change :

  | marge à droite | 0,1 | 0,2 | 0,25 | 0,3 | 0,4 | 0,6 |
  |---|---|---|---|---|---|---|
  | « ... » finaux mal lus sur 76, rec officiel | 18 | 9 | 6 | 3 | 3 | 1 |
  | rec `02`, epoch 9 | 14 | 3 | 2 | 1 | 1 | 1 |
  | rec `03`, epoch 15 | 14 | 2 | 2 | 1 | 2 | 2 |
  | autres lignes fausses sur 678, rec `02` | 38 | 38 | 36 | 36 | 39 | 36 |
  | rec `03` | 37 | 37 | 36 | 40 | 39 | 39 |
- **Corrigé, VobSub recadrés :** la boîte était coupée au bord de l'image recadrée, avant l'ajout du cadre de Subtitle Edit
  qui redonne la place. Environ 60 % des lignes recadrées auraient eu une marge trop courte (moins de 0,25). Les boîtes sont
  maintenant calculées sur l'image entière, puis déplacées une seule fois (`crop_and_add_border`). Vérifié sur 5 DVD (Master
  Keaton, Lupin, Gokusen, Dears, Excel Saga), 1 703 lignes : plus aucune trop courte avec le cadre ou en noir sur blanc. Sans
  cadre, la boîte s'arrête au bord de l'image, car la place n'existe pas.
- **Corrigé :** recadrer une image par le bas aplatissait le bord incliné de `baseline_points` (`Box.add_padding`).

### Fonctions de marge

- Marge des boîtes : un seul calcul, `padding_to_pixels` (`video/sub/box.py`). Les ratios sont toujours en proportion de la
  **hauteur**, même à gauche et à droite.

Encore à revoir, dans les crops rec (`detDataset.to_rec_dataset`) :
- `randomize_padding_each_side` (crops rec) : pixels fixes (-3 à +11), donc bien plus fort sur un petit texte. À passer en
  proportion de la hauteur.
- `randomize__each_point` : presque inutile, car PaddleX reprend le plus petit rectangle qui contient les 4 points.
- `simulate_tilt` : n'agit que sur 2 % des crops (deux tirages à la suite).

### `RecConAug`, mesuré sur ce train

Augmentation de PaddleOCR, présente dans la config officielle : elle colle un ou deux autres crops à droite, en mémoire.

- Elle renonce au-delà de 25 caractères ou de 320 px de large (à 48 px de haut) : elle ne colle vraiment que dans 12 % des
  exemples (simulation).
- 42 % de ces collages soudent deux mots sans espace dans l'étiquette, soit environ 5 % des exemples. Elle reste donc
  suspecte pour les **mots collés**, mais peu pour les caractères répétés avalés.
- Le texte est surtout tassé par le redimensionnement normal à 320 px, avec ou sans elle : 22 % des crops seuls à 48 px de
  haut, 43 % à 64 px.

## Polices fantaisie et fausses boîtes du det (26 décembre 2026)

- **Le meilleur det reste `03_mosaiques`, epoch 3.** `04_polices_endings` prend plus souvent le décor pour du texte : sur 500
  images de test sans texte, réduites à 720 px de large, 31 ont une fausse boîte, contre 17. Une partie de ces boîtes est du
  vrai texte du décor (génériques, titres).
- Les polices fantaisie sont le premier suspect, sans preuve : le dataset du `04` avait aussi d'autres changements.
- Avant, `style_transform` tirait une police parmi les 87 familles installées sur le PC, toutes avec la même chance.
- **Critère automatique écarté :** noter les polices par les erreurs du rec officiel repère Uncial Antiqua ou Pirata One, mais
  pas MedievalSharp ni Knewave, et accuse Montserrat Alternates à tort.
- **Fait :** 51 familles libres dans le dépôt (30,1 Mo), en quatre groupes. On tire le groupe (`font_group_weights`), puis une
  famille de ce groupe. Par défaut : `standard` 76 %, `stylized` 17 %, `monospace` 4 %, `decorative` 3 %. Ces valeurs sont un
  choix de départ, **pas encore validé par un entraînement**. Le det et le rec gardent les mêmes images.
- **Polices Microsoft :** Trebuchet, Arial et Verdana sont la police principale de 57 % des 141 pistes `.ass`. Non libres, elles
  ne sont pas dans le dépôt, mais les MKV les fournissent souvent. Équivalents : Liberation Sans (Arial) et DejaVu Sans
  (Verdana). Trebuchet n'en a pas de très proche.
- La police ne change que si le sous-titre est seul à l'écran et dans le style dominant de la piste : 79 % des instants. Jamais
  dans certains épisodes, où le style des panneaux est dominant (Monogatari, Houseki no Kuni).

## Cinquième fine-tune du rec v6 (`05_marge_droite`, 27 décembre 2026)

Même config que `03`, sur le dataset à marge droite de 0,3 et polices du dépôt (46 familles, avant l'ajout ci-dessous). Une seule
graine. Meilleure epoch : 15.

- **Le bond de l'accuracy (91,0 à 95,9 %) vient surtout du nouveau test** : `03` y fait 94,4 %. À marge égale, lignes fausses sur
  1 331 : 313 pour l'officiel, 57 pour `02`, 50 pour `03`, 46 pour `05`.
- **Vrais VobSub** (7 titres français, 3 épisodes de Yugo ; lignes en couleur et isolées, seules les divergences entre modèles
  sont vérifiées). « Élargie » : la boîte du det `03_mosaiques`, agrandie à droite pour simuler un det réentraîné.

  | lignes fausses | officiel | `02`, epoch 9 | `03`, epoch 15 | `05`, epoch 15 |
  |---|---|---|---|---|
  | français (2 207), marge du det | 166 | 32 | 36 | 40 |
  | français, marge élargie | 217 | 16 | 15 | 19 |
  | Yugo (836), marge du det | 10 | 32 | 11 | 13 |
  | Yugo, marge élargie | 6 | 28 | 5 | 6 |

  En français, les écarts entre `02`, `03` et `05` peuvent être du hasard. Les « ... » dépendent de la marge donnée par le det :
  sur 269, `05` en rate 27, contre 2 avec la marge élargie.
- **Régression sur les polices à chasse fixe :** 43 % de lignes fausses (`03` : 3 %), surtout des espaces perdus après la
  ponctuation. Le dépôt n'en avait pas, alors que les anciens datasets tiraient parmi celles du PC. D'où le groupe `monospace`
  (Liberation Mono, DejaVu Sans Mono). Effet à vérifier au prochain entraînement.
- **Libre Franklin ajoutée** pour l'usage réel (12 titres sur environ 150 dans les `.ass` des disques), pas pour une erreur mesurée.
- **Ne pas avoir de police non libre dans le dépôt n'est pas un problème mesurable :** sur les lignes de test dont la police vient
  du MKV et n'a jamais été vue au train, `05` fait 14 erreurs sur 605, contre 16 pour `03`
  et 80 pour l'officiel. À nuancer : 478 de ces lignes sont en Clockmaker (3 erreurs). Sur les 127 autres, il y en a 11, presque
  toutes sur des polices fantaisie. De plus, les MKV en apportent déjà : 39 % des lignes
  du train sont dans une police Microsoft, Adobe ou Linotype courante.

## Sixième fine-tune du rec v6 (`06_polices_mono`, 27 décembre 2026)

Config de `05`, sur le dataset régénéré avec les 49 familles. Une seule graine. Meilleure epoch : 12 (94,2 % sur un test
régénéré, donc à ne pas comparer aux 95,9 % de `05`). Lignes fausses, sur les mêmes images :

| | officiel | `03`, epoch 15 | `04`, epoch 15 | `05`, epoch 15 | `06`, epoch 12 |
|---|---|---|---|---|---|
| test de `05`, 720 px (1 331) | 313 | 50 | 61 | 46 | 48 |
| test de `06`, 720 px (1 385) | 356 | 62 | 63 | 72 | 74 |
| test de `06`, marge droite réduite | 369 | 81 | 95 | 90 | 103 |
| DVD (3 043), marge du det | 176 | 47 | 55 | 53 | 61 |
| DVD, marge élargie | 223 | 20 | 18 | 25 | 20 |
| chasse fixe ajoutée au dépôt | 16 % | 1 % | 2 % | 39 % | 4 % |
| chasse fixe absente du dépôt | 25 % | 5 % | 3 % | 45 % | 17 % |

- **Les polices à chasse fixe corrigent une bonne part de la régression, pas toute.** Courier New et Nimbus Mono restent mal lues.
  `03` et `04` sont avantagés ici : leurs polices étaient tirées parmi celles du PC, dont celles du banc.
- **Ailleurs, aucun gain :** les écarts entre `05` et `06` peuvent être du hasard.
- **Avec la marge du det actuel, `03` est devant** (47 contre 61 sur DVD, p = 0,04), mais `04`, même recette avec une autre graine,
  en fait 55. Avec la marge élargie, tous se valent.
- La marge donnée par le det compte plus que le choix entre ces modèles rec : 61 erreurs contre 20 pour `06`.

## Cinquième run du det v6 (`05_marge_droite`, det, 27 décembre 2026) : modèle retenu

Config de `03_mosaiques`, dataset à marge droite de 0,3 et 49 familles. Les trois epochs sont proches, l'epoch 3 est retenue.

| | officiel | `03`, epoch 3 | `05`, epoch 3 |
|---|---|---|---|
| lignes trouvées à 720 px (1 209) | 98,3 % | 96,9 % | 97,4 % |
| rappel sur les mosaïques, à 960 px | 95,4 % | 97,4 % | 97,2 % |
| boîtes sur du décor, 720 px | non classées | 6 | 6 |
| boîtes sur du décor, taille d'origine | non classées | 33 | 51 |
| marge droite médiane, 720 px (visée : 0,3) | 0,03 | 0,14 | 0,27 |
| marge gauche médiane, 720 px (visée : 0,1) | 0,11 | 0,20 | 0,30 |
| « ... » finaux mal lus, vidéo à 720 px (132), rec `03` | 37 | 25 | 7 |
| « ... » finaux mal lus, DVD (269), rec `03` | 64 | 25 | 3 |
| lignes fausses, vidéo à 720 px (1 209), rec `03` | 126 | 135 | 106 |
| lignes fausses, DVD (3 043), rec `03` | 165 | 47 | 34 |

- **Rec à utiliser avec :** `03`, epoch 15. Le `06`, epoch 12, fait 108 et 43 lignes fausses : l'écart peut être du hasard.
- Fausses boîtes classées à l'œil. Le test ne contient que trois séries (Utena, Nichijou, Kaiji). Le décor pris pour du texte est
  surtout fait de petits détails : pupilles, boutons, traits de joue.
- **La marge gauche a grandi aussi, sans l'avoir demandé.** Cause probable : `Fliplr` retourne une image sur deux avec ses
  étiquettes, donc la grande marge passe à gauche. Pas d'effet néfaste mesuré. Candidat pour un prochain run : retirer `Fliplr`,
  car du texte en miroir n'existe pas à l'usage.
- **« ... » en début de ligne :** aucune coupure sur 96 phrases dessinées avec et sans, à 720 px (l'officiel en tronque 7).
- **Défaut déjà présent dans `03` :** sur les DVD isolés (noir sur blanc), une première ligne courte au-dessus d'une longue est
  parfois ratée : 12 lignes sur 4 782 (`03` : 13, officiel : 0). Aucune sur les images en couleur.
- L'échantillon de 3 043 lignes de DVD vient des boîtes de `03` : il ne contient pas les lignes que `03` rate.

## Police calligraphique de Yugo, et ajout de Radley et Rosarivo (27 décembre 2026)

Mesuré sur les hardsubs VOSTFR de Yugo (épisodes 1 et 2, 747 lignes de dialogue), lus par VideOCR. La référence est cet OCR,
corrigé en le comparant aux images : quelques erreurs ont pu y rester.

- **Lignes fausses, det + rec :** 96 pour les modèles officiels, 22 pour det `05` + rec `06`. Le fine-tuning corrige donc la plupart
  des erreurs. Celles qui restent (`I` lu `l`, « rn » lu « m », `1` lu `I`, « 70 » lu « 7o ») existent aussi dans le rec officiel.
- **La police est Calligraphic 421 BT** (Bitstream, non libre), confirmée en la superposant à la vidéo. Le train n'en a que 114 boîtes,
  toutes de Sayonara Zetsubou Sensei. Ne pas en ajouter : Yugo reste ainsi un test de ce style de police.
- **Choix des polices libres :** 1 021 phrases dessinées avec chacune, sur des fonds de la vidéo. Le flou et le contour sont réglés
  pour retrouver le taux d'erreur de la vraie vidéo. Rec `06`, caractères ratés :

  | | lignes fausses | `I` (139) | « rn » (43) | chiffres (71) |
  |---|---|---|---|---|
  | Calligraphic 421 | 6,9 % | 16 | 10 | 30 |
  | Rosarivo | 17,6 % | 20 | 16 | 19 |
  | Radley | 1,6 % | 0 | 0 | 33 |
  | Philosopher (déjà au dépôt) | 8,3 % | 10 | 3 | 0 |
  | Della Respira | 8,8 % | 0 | 0 | 6 |
  | Liberation Sans | 2,1 % | 0 | 4 | 0 |

- **Ajoutées à `stylized` :** Rosarivo et Radley. **Écartée :** Della Respira, la plus proche à l'œil, mais elle n'a ni `…`, ni `’`,
  ni `”`, et ne reproduit pas ces erreurs. Une police qui ressemble n'est pas forcément une police qui piège le modèle.
- **Effet pas encore validé par un entraînement.** Chacune n'a qu'environ 0,8 % des tirages : c'est peut-être trop peu.

## Crops à polices rares, pour le rec seulement (27 décembre 2026)

- **Constat :** avec les groupes de polices, `decorative` ne fait que 131 des 10 811 crops du train, soit 8 à 23 par police.
- **Effet mesuré** avec les 40 mêmes phrases sur les mêmes fonds de test, à 720 px. `02` avait été entraîné avec les polices du PC, dont
  beaucoup de polices déformées. Les taux sont gonflés par quelques phrases aux majuscules aléatoires :

  | lignes fausses | officiel | `02`, epoch 9 | `06`, epoch 12 |
  |---|---|---|---|
  | `standard` (760) | 26,6 % | 3,4 % | 3,9 % |
  | `stylized` (880) | 39,3 % | 6,9 % | 6,7 % |
  | `decorative` (320) | 49,7 % | 19,7 % | 24,4 % |
  | Uncial Antiqua (40), absente du dépôt, vue par `02` | 92,5 % | 40 % | 90 % |

  Seules les polices très déformées gagnent à être vues plus souvent. Le gain attendu à l'usage est donc faible.
- **Fait :** `create_font_crops` (notebook 01), 3 000 crops pour le train et 300 pour le test, environ 50 s. 80 % `decorative`, 20 %
  `stylized`. Rien ne change pour le det.
  - Textes : dialogues du style principal des pistes extraites. 83 % des étiquettes du train ne sont pas dans `recTrain.txt`.
  - Fonds : images sans texte d'au moins 600 × 480 px, chaque vidéo ayant la même chance. Le texte est dégradé après avoir été
    posé, sinon il serait trop net par rapport au fond.
- **Piège de `ratio_list`, vérifié en exécutant `MultiScaleDataSet` :** le tirage à chaque epoch est calculé puis ignoré. PaddleOCR
  prend les N premières lignes de tous les fichiers mis bout à bout. Avec `[1.0, 0.33]`, ce sont toujours les 990 premiers crops de
  `recTrain_polices.txt`. Si ce fichier n'était pas le dernier, la coupe tomberait sur `recTrain.txt`.
- **À battre** sur le `recTest_polices.txt` du 27 décembre (300 crops) : officiel 178 lignes fausses, `02` 85, `06` 83. L'écart entre
  `02` et `06` du tableau ci-dessus ne s'y retrouve donc pas. Sur un premier tirage, c'était 168, 65 et 82 : le résultat varie d'un
  tirage à l'autre, il faut comparer les modèles sur le même fichier. Les polices y sont celles du train : il ne dit rien des polices
  jamais vues.
- **Pas encore validé par un entraînement.** À comparer à un run identique sans ces crops (`ratio_list: [1.0, 0.0]`), en vérifiant aussi
  les vrais DVD.
- **Corrigé :** les épisodes 9 et 10 de Banner of the Stars II écrivent `*Default` pour le style `Default`. libass ignore l'étoile, mais
  notre code ne trouvait pas le style : ces épisodes ne donnaient aucune image avec texte. `parse_file_plus` la retire. Les datasets
  générés avant sont touchés. Sur 160 pistes, aucun autre nom de style ne pose problème.
- **Pas corrigé :** les commentaires des `.ass` (`Comment:`) sont comptés comme des sous-titres actifs, puis l'image est sautée car rien
  n'est dessiné. Pas de mauvaise étiquette, seulement des images perdues : 193 à 263 s par épisode de Sousou no Frieren.
