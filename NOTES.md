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
  - Le padding horizontal par défaut vaut 0,5 % de la *largeur* de la boîte, soit 0 px pour un mot court.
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
  essais de 250 itérations depuis l'epoch 3, identiques à part 15 % de mosaïques (faites avec un prototype de la fonction) :

  | | officiel | epoch 3 | sans | avec |
  |---|---|---|---|---|
  | sous-titres ratés, vrai VideOCR (3 extraits, 113) | 0 | 13 | 8 | 0 |
  | rappel sur les mosaïques de test, à 960 px | 95,2 % | 80,5 % | 84,2 % | 96,2 % |
  | images sans texte avec au moins une boîte, 720 px | 30,0 % | 2,8 % | 3,0 % | 6,0 % |

  À confirmer sur un run complet (`03_mosaiques`). S'il y a trop de fausses boîtes, baisser la part de `mosaics.txt` dans
  `ratio_list`.
- **Autre solution, non retenue :** `resize_long: 1500` et `limit_type: max` dans l'`inference.yml` exporté donne aussi 0
  raté, mais il faut y penser à chaque export.
- **À évaluer à part**, à 960 px, en regardant surtout le rappel. Le bloc `Eval` n'a qu'un réglage de taille, et il est
  exporté dans `inference.yml` : ne pas le changer. Passer plutôt à `tools/eval.py`, avec `-o`,
  `Eval.dataset.label_file_list=[<.../test/det_images/mosaics.txt>]` et la liste `Eval.dataset.transforms` **entière**,
  avec `DetResizeForTest: {limit_side_len: 960, limit_type: max}` (un seul élément d'une liste ne peut pas être modifié).
- `mosaics.txt` ne doit pas s'appeler `detImages_*.txt` : les notebooks en tireraient des crops rec en double.

### Création du dataset

- Réglages de départ, pas encore validés par un entraînement : `padding=0.1` (10 % de la hauteur de ligne) et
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
- S'il y a plusieurs pistes françaises, le choix est **aléatoire** : deux essais du même MKV peuvent différer.
- L'OpenCV installé (4.10) ne lit pas l'AV1 (10 MKV sur 98) : `extract_frame_as_pil` passe alors par ffmpeg. School Days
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
- Les polices d'un MKV ne servent qu'à cet épisode. Les copier dans `~/.local/share/fonts` les rend disponibles au
  tirage aléatoire.

## Premiers tests de PP-OCRv6 non fine-tuné (23 décembre 2026)

Testé sur les images de test du dépôt (`examples/data/`), **pas sur un vrai dataset généré** : un seul anime (Banner of
the Stars, hardsub) et quelques VobSub. À confirmer sur d'autres animes.

- **Globalement presque parfait**, en dehors des points ci-dessous.
- **Mieux qu'en v5 :** une ligne est beaucoup moins souvent coupée en plusieurs boîtes.
- **Toujours présent :** des boîtes sont détectées sur des éléments de l'animation qui ne sont même pas du texte.
- **Rare :** de la ponctuation sort de la boîte, surtout quand le fond la sépare par hasard totalement de la phrase.
- **Moins bien qu'en v5 :** tout le japonais est détecté et lu. En v5, il était éliminé par son score bas.
- **Vu une fois :** « Et? » lu à la place de « Et ? », alors que l'espace est clairement visible à l'image.
