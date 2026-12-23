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

Machine : RTX 4080 Super 16 Go, 32 Go de DDR5.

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
- **Rec :** avec `max_text_length: 25`, les lignes de plus de 25 caractères sont écartées en silence de l'entraînement.
  Ce n'est probablement pas la cause des mots collés : le paramètre n'est pas utilisé à l'inférence, puisque la tête
  MultiHead ne renvoie que la sortie CTC, et le modèle de base lit bien les longues lignes. L'effet est surtout une
  perte de données.
- **Problèmes 6 et 7 :** la RAM et la VRAM qui ne redescendent pas sont en partie normales, y compris sous Linux
  (allocateurs de Python et de Paddle). Le cache disque gardé par la VM est en revanche propre à WSL.
