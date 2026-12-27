import json
from os.path import exists, join, abspath, dirname, basename, splitext
from random import shuffle
from PIL import Image as PILImage
from ..video.sub.RendererClean import Box
from os import makedirs, environ
from tqdm.auto import tqdm
import re
from pathlib import Path
import warnings
import random
from concurrent.futures import ThreadPoolExecutor
from numpy.random import normal
from collections import Counter
environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
from paddlex.inference.pipelines.components.common import CropByPolys
from paddlex.inference.common.reader.image_reader import ReadImage
import numpy as np
from typing import Iterable, Mapping, Optional
from .utilis.mosaic import save_mosaics

def calculate_padding(
                    p: float = 0.35, 
                    padding_values: list[int]=[11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, -1, -2, -3], 
                    weights: list[int] =      [ 1,  1,  3, 4, 5, 7, 8, 8, 6, 4, 2,  2,  3,  1], 
                    negative: bool = False,
                    rng: random.Random | None = None
            ):
                rng = random if rng is None else rng
                if rng.random() > p:
                    return 0
                padding = rng.choices(padding_values, weights=weights, k=1)[0]
                return padding if not negative else - padding
                
class paddleDataset:
    def __init__(self, path: str, images: list[dict]):
        """
        Initialise le dataset.

        Args:
            path (str): Chemin du fichier source listant les images et annotations.
            images (list[dict]): Liste de dicts {'image_path': ..., 'annotations': ...}.
        """
        self.path:str = path
        self.images:list[dict] = images
        self.length:int = len(images)

        
        self.name_dict: dict[str, int] = {}
        for i, image in enumerate(images):
            if image.get('image_path', None) is None:
                raise ValueError(f'The {i} image of the dataset does not have a image_path')
            if image['image_path'] in self.name_dict.keys():
                raise ValueError(f"The image {image['image_path']} appears multiple times, this should not be possible")
            self.name_dict[image['image_path']] = i

    def __len__(self):
        """Retourne le nombre total d'entrées dans le dataset."""
        return len(self.images)

    def __getitem__(self, index: int | str):
        """
        Accède à une entrée par index.

        Args:
            index (int): Position de l'image à récupérer ou son nom.

        Returns:
            dict: Entrée correspondante avec 'image_path' et 'annotations'.

        Raises:
            IndexError: Si l'index est hors bornes.
        """
        if isinstance(index, str):
            if index not in self.name_dict.keys():
                raise ValueError(f'The image {index} is not in the dataset')
            index = self.name_dict[index]
        if index < 0 or index >= len(self):
            raise IndexError(f'Out of bound (len {len(self)})')
        return self.images[index]

    def verify_images(self) -> list[str]:
        """
        Vérifie l'existence des fichiers image référencés.

        Returns:
            list[str]: Liste des chemins d'images manquantes.
        """
        missing = []
        for image in self.images:
            if not exists(join(dirname(self.path), image['image_path'])):
                missing.append(image['image_path'])

        return missing
    
    def display_image(self, index: int | str) -> PILImage.Image:
        if isinstance(index, str):
            if not index in self.name_dict.keys():
                raise ValueError(f'The image name {index} is not in the dataset')
            index = self.name_dict[index]
        if index <0 or index > self.length-1:
            raise IndexError(f"Out of range (dataset is length {self.length})")
        image_path = self[index]['image_path']
        text_file_path = join(dirname(self.path), image_path)
        if not exists(text_file_path):
            raise FileNotFoundError(f"The image {text_file_path} was not found")

        return PILImage.open(text_file_path) 
    def save_dataframe(self, path: str, data):
        ... # should be defined by subclass
    def makeTrainTest(
        self, trainProp: float = 0.8,
        trainName: str = 'detTrain.txt',
        testName: str = 'detTest.txt',
        
    ):
        """
        Sépare le dataset en train et test et écrit deux fichiers.

        Args:
            trainProp (float, optional): Proportion d'exemples pour l'entraînement. Par défaut 0.8.
            trainName (str, optional): Nom du fichier d'entraînement généré. Par défaut 'train.txt'.
            testName (str, optional): Nom du fichier de test généré. Par défaut 'test.txt'.
        """
        missing = self.verify_images()

        real_images = [image for image in self.images if image['image_path'] not in missing]

        shuffle(real_images)

        split_index = int(len(real_images) * trainProp)
        train_data = real_images[:split_index]
        test_data = real_images[split_index:]

        base_dir = dirname(self.path)
        self.save_dataframe(join(base_dir, trainName), train_data)
        self.save_dataframe(join(base_dir, testName), test_data)

class detDataset(paddleDataset):
    """Gestion simple d'un dataset d'images pour détéction de texte avec paddle OCR."""

    @classmethod
    def make_dataset(cls, path: str | list, val_path: str | None = None):
        def load_file(path) -> list[dict]:
            images_temp=[]
            name_dict = {}
            with open(path, 'r', encoding='utf-8') as f:
                i=0
                for line in f:
                    
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        img_path, ann_json = line.split('\t', 1)
                    except ValueError:
                        # ligne mal formée (pas de tab)
                        continue
                    try:
                        annotations = json.loads(ann_json)
                    except json.JSONDecodeError:
                        annotations = []
                    
                    if img_path in name_dict.keys():
                        warnings.warn(f'The image path {img_path} appears multiple times')
                        continue

                    images_temp.append({
                        'image_path': img_path,
                        'annotations': annotations
                    })
                    i+=1
                print(i)
            return images_temp
        
        def create_counters(images: list[dict], path_to_dataset: str):
            percentage_counter = Counter()
            w_counter = Counter()
            for image in images:
                if not exists(join(path_to_dataset,image['image_path'])):
                    continue
                with PILImage.open(join(path_to_dataset,image['image_path'])) as img:
                    w, h = img.size
                for transcription in image['annotations']:
                    tran_w = transcription['points'][1][0]-transcription['points'][0][0]
                    percentage_counter.update([int(tran_w*100/w)])
                    w_counter.update([tran_w])
            return percentage_counter, w_counter
        images = []
        if not isinstance(path, list):
            path = [path]
        
        for file in path:
            dirnam = dirname(file)
            if not exists(file):
                raise FileNotFoundError(f"Le fichier {abspath(file)} n'existe pas")
            images += load_file(file)

        if val_path is not None:
            if not exists(val_path):
                raise FileNotFoundError(f"Le fichier de validation {abspath(val_path)} n'existe pas")
            
            images += load_file(val_path)
        dataset = cls(file, images)
        dataset.per_counter, dataset.w_counter = create_counters(images=images, path_to_dataset=dirname(file))
        return dataset
    
    def renderImageWithBox(self, item: int | str, use_baseline_box:bool = False):
        item_dict = self[item]

        item_image = join(dirname(self.path), item_dict.get('image_path', None))
        if item_image is None:
            raise ValueError('The format is invalid, the item should have a \'image_path\' attribute')
        if not exists(item_image):
            raise FileNotFoundError(f'The image {item_image} does not exist')
        base = PILImage.open(item_image).convert('RGBA')
        SIZE = base.size

        item_annotations = item_dict.get('annotations', None)
        if item_annotations is None: 
            raise ValueError("item should have a 'annotations' item")
        if not isinstance(item_annotations, list):
            raise ValueError(f"annotations should be a list, here {type(item_annotations)}")
        
        for annotation in item_annotations:
            box = annotation.get('points', None) if not use_baseline_box else annotation.get('baseline_points', None)
            if box is None: 
                raise ValueError("every annotation should have a 'points' item")
            if not isinstance(box, list) or len(box) != 4 or not all(isinstance(el, list) and len(el)==2 for el in box):
                raise ValueError('The format of a box should be a list of for list, each containing 2 int')
            
            box = Box(box[0], box[1], box[2], box[3])
            base = PILImage.alpha_composite(base, box.to_pil(SIZE))

        return base
    
    def verify_dataset(self):
        def is_valid_box_structure(x: list[list]) -> bool:
            return (
                isinstance(x, list)
                and len(x) == 4
                and all(
                    isinstance(sub, list)
                    and len(sub) == 2
                    and all(isinstance(i, int) for i in sub)
                    for sub in x
                )
            )
        
        def is_valid_box_content(x: list[list], size: tuple[int, int]) -> bool:
            width, height = size
            for (px, py) in x:
                if not (0 <= px <= width and 0 <= py <= height):
                    return False
            return True

        missing_images = self.verify_images()
        if len(missing_images)>0 :
            #some images are missing
            raise FileNotFoundError(f"{len(missing_images)} images are missing")
        
        for i, line in enumerate(self):
            if 'annotations' not in line.keys() or 'image_path' not in line.keys():
                raise ValueError(f'each line should have the keys annotations, image_path. the {i} line doesnt')
            image = PILImage.open(join(dirname(self.path), line['image_path']))

            for y, annotation in enumerate(line['annotations']):
                if 'transcription' not in annotation.keys() or 'points' not in annotation.keys():
                    raise ValueError('Each annotation should have the keys transcription, points. '
                                     f'The {y} annotation of the {i} line doesnt')
                
                if not is_valid_box_structure(annotation['points']):
                    raise ValueError('Each box sould be a list of 4 list each with 2 int. '
                                     f'The {y} box of the {i} line is not')
                
                if not is_valid_box_content(annotation['points'], image.size):
                    raise ValueError(f'the box {line["image_path"]} is not standard format : {annotation["points"]}; img size : {image.size}')
    def replace(self, text_dict: dict[str, str]):
        for image in self:
            for annotation in image['annotations']:
                for replace in text_dict.keys():
                    annotation['transcription'] = annotation['transcription'].replace(replace, text_dict[replace])

    def to_rec_dataset(
            self, 
            images_folder_path: str | None = None,
            test_images_folder_path: str | None = None,
            txt_name: str | None = None, 
            test_txt_name: str | None = None,
            traintestsplit: float | None = None,
            # p_random_tilt: float = 0.08,
            # p_random_padding: float = 0.07,
            val_txt_name: str = 'recTest.txt',
            max_text_length: int = 150,
            min_text_length: int = 1,
            baseline_p: float = 0.4,
            split_train_test_folder: bool = True,
            split_train_test_txt: bool = True,
            dataset_root_path: str | None = None,
        )-> None:
        """
        Génère un dataset pour la reconnaissance de texte à partir des annotations existantes.

        Les zones de texte annotées sont recadrées et sauvegardées en images, et un fichier
        texte d'indexation est créé (format : `chemin_image<TAB>transcription`).
        Peut également séparer en ensembles d'entraînement et de validation.

        Args:
            foldername (str | None, optional): Nom du dossier où sauvegarder les crops.
                                            Si None, ils sont créés à la racine du dataset.
            txt_name (str | None, optional): Nom du fichier texte principal. Par défaut "rec.txt" 
                                            ou "rec_train.txt" si `traintestsplit` est défini.
            traintestsplit (float | None, optional): Proportion (0-1) des données pour l'entraînement.
                                                    Si None, aucun split n'est effectué.
            val_txt_name (str, optional): Nom du fichier texte de validation. Par défaut `recTrain.txt`.
            max_text_length (int, optional): TODO
            min_text_length (int, optional): TODO
            split_train_test_folder (bool, optional): TODO

        Raises:
            ValueError: Si `traintestsplit` est hors de [0, 1].
            ValueError: Si une annotation ne contient pas la clé 'points'.
    """
        def resolve_output_paths(
                images_folder_path: str | Path | None,
                test_images_folder_path: str | Path | None,
                split_train_test_folder: bool,
                traintestsplit: float | None,
                txt_name: str | None,
                test_txt_name: str | None,
                split_train_test_txt: bool,
                dataset_root_path: str | Path | None,
                self_txt_path: str
        )-> tuple[str, str, str, str]:
            if traintestsplit is not None and (not isinstance(traintestsplit, float) or traintestsplit > 1 or traintestsplit <0):
                raise ValueError(f'traintestsplit should be a float between 0 and 1')
            
            dataset_root_path = join(dirname(self_txt_path), 'rec_images') if dataset_root_path is None else dataset_root_path
            if exists(dataset_root_path) and not Path(dataset_root_path).is_dir():
                raise ValueError('dataset_root_path should point to a directory, not a file')
            
            if not split_train_test_folder or traintestsplit is None:
                images_folder_path = images_folder_path if images_folder_path is not None else dataset_root_path
                test_images_folder_path = images_folder_path
            else: 
                images_folder_path = join(dataset_root_path, 'train') if images_folder_path is None else images_folder_path
                test_images_folder_path = join(dataset_root_path, 'test') if test_images_folder_path is None else test_images_folder_path

            # TODO : test if txt name is a file name
            if not split_train_test_txt or traintestsplit is None:
                txt_name= join(dirname(images_folder_path), 'rec_images.txt') if txt_name is None else join(dirname(images_folder_path), txt_name)
                test_txt_name = txt_name
            else: 
                txt_name= join(dirname(images_folder_path), 'recTrain.txt') if txt_name is None else join(dirname(images_folder_path), txt_name)
                test_txt_name = join(dirname(test_images_folder_path), 'recTest.txt') if test_txt_name is None else join(dirname(test_images_folder_path), test_txt_name)
            
            for dir in [images_folder_path, test_images_folder_path]:
                p = Path(dir)
                if p.exists() and not p.is_dir():
                    raise ValueError(f'{p.absolute()} is not a directory')
                p.mkdir(parents=True, exist_ok=True)
            
            return str(images_folder_path), str(test_images_folder_path), str(txt_name), str(test_txt_name)



            

        def randomize__each_point(
                box: list[list[int]],
                rng: random.Random,
                img_shape: tuple[int, int, int] | None = None,
                p_random_padding: float = 0.25
            )-> list[list[int]]:
                    
            new_box = [pt[:] for pt in box]

            top_left, top_right, bottom_right, bottom_left = new_box[0], new_box[1], new_box[2], new_box[3]

            padding_values = [5, 4, 3, 2, 1, -1, -2, -3, -4]
            weights =        [1, 3, 4, 3, 2,  2,  3,  2,  1]

            top_left[0] += calculate_padding(negative=True, p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)
            top_left[1] += calculate_padding(negative=True, p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)

            top_right[0] += calculate_padding(p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)
            top_right[1] += calculate_padding(negative=True, p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)

            bottom_right[0] += calculate_padding(p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)
            bottom_right[1] += calculate_padding(p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)

            bottom_left[0] += calculate_padding(negative=True, p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)
            bottom_left[1] += calculate_padding(p=p_random_padding, padding_values=padding_values, weights=weights, rng=rng)

            if img_shape is not None: 
                h, w, _ = img_shape
                new_box = [
                    [
                        max(0, top_left[0]),
                        max(0, top_left[1])
                    ],
                    [
                        min(w, top_right[0]),
                        max(0, top_right[1])
                    ],
                    [
                        min(w, bottom_right[0]),
                        min(h, bottom_right[1])
                    ],
                    [
                        max(0, bottom_left[0]),
                        min(h, bottom_left[1])
                    ]
                ]
            else: 
                new_box = [top_left, top_right, bottom_right, bottom_left]
            return new_box

        def randomize_padding_each_side(
            box: list[list[int]],
            rng: random.Random,
            img_shape: tuple[int, int, int] | None = None,
            p_side: float = 0.8
        ) -> list[list[int]]:
            new_box = [pt[:] for pt in box]

            # left, top, right, bottom
            for (i1, j1), (i2, j2), negative in [
                ((0, 0), (3, 0), True),
                ((0, 1), (1, 1), True),
                ((1, 0), (2, 0), False),
                ((2, 1), (3, 1), False),
            ]:
                padding = calculate_padding(p=p_side, negative=negative, rng=rng)
                new_box[i1][j1] += padding
                new_box[i2][j2] += padding
            if img_shape is not None: 
                h, w= img_shape[:2]
                new_box = [
                    [
                        max(0, new_box[0][0]),
                        max(0, new_box[0][1])
                    ],
                    [
                        min(w, new_box[1][0]),
                        max(0, new_box[1][1])
                    ],
                    [
                        min(w, new_box[2][0]),
                        min(h, new_box[2][1])
                    ],
                    [
                        max(0, new_box[3][0]),
                        min(h, new_box[3][1])
                    ]
                ]
            return new_box
        
        def simulate_tilt(
                box:list[list[int]], rng: random.Random, p_tilt: float=0.1,
                img_shape: tuple[int, int, int] = (99999, 99999, 0),
            )-> list[list[int]]:
            if rng.random() > 0.2:
                return box
            h, w= img_shape[:2]
            new_box = [pt[:] for pt in box]
            negative = rng.random() >0.5
            padding_values = [1, 2, 3, 4]
            weights =        [3, 4, 3, 1]

            padding = calculate_padding(p=p_tilt, padding_values=padding_values, weights=weights, negative=negative, rng=rng)

            new_box[0][1] = max(0, new_box[0][1]+padding)
            new_box[3][1] = min(h, new_box[3][1]+ padding)

            new_box[1][1]= max(0, new_box[1][1]-padding)
            new_box[2][1] = min(h, new_box[2][1]- padding)
            

            return new_box
        
        images_folder_path, test_images_folder_path, txt_name, test_txt_name = resolve_output_paths(images_folder_path=images_folder_path,
                             test_images_folder_path=test_images_folder_path,
                             txt_name=txt_name, test_txt_name=test_txt_name,
                             split_train_test_folder=split_train_test_folder,
                             traintestsplit=traintestsplit,dataset_root_path=dataset_root_path,
                             self_txt_path=self.path, split_train_test_txt=split_train_test_txt)
        if traintestsplit is not None:
            assert isinstance(traintestsplit, float)
            assert 0<=traintestsplit<=1
        
        images_not_exist = self.verify_images()

        crop_maker = CropByPolys(det_box_type="quad")
        im_reader= ReadImage(format="BGR")

        existing_images = [image for image in self.images if image.get('image_path', None) not in images_not_exist]

        def is_usable(annotation: dict) -> bool:
            text = annotation['transcription']
            return text != '###' and min_text_length <= len(text) <= max_text_length

        def save_crops(image: dict, rng: random.Random) -> list[tuple[str, str]]:
            """Save the crops of one image. Returns the label file and the label line of each crop."""
            labels = []
            img = im_reader([join(dirname(self.path), image['image_path'])])[0]
            name, extension = splitext(basename(image['image_path']))

            for i, annotation in enumerate(image['annotations']):
                if not is_usable(annotation):
                    continue

                if 'points' not in annotation:
                    raise ValueError("'points' not present in dict")

                if 'baseline_points' in annotation and rng.random() < baseline_p:
                    box = randomize_padding_each_side(annotation['baseline_points'], rng, img_shape=img.shape)
                    points = [randomize__each_point(box, rng, img_shape=img.shape)]
                else:
                    box = randomize_padding_each_side(annotation['points'], rng, img_shape=img.shape)
                    box = simulate_tilt(box, rng, img_shape=img.shape)
                    points = [randomize__each_point(box, rng)]
                try:
                    crop = crop_maker(img, points)
                    crop = PILImage.fromarray(np.ascontiguousarray(crop[0][..., ::-1])) # BGR -> RGB
                except ValueError as e:
                    print(f'error for {basename(image["image_path"])}: {e}')
                    continue

                test = rng.random() > traintestsplit if traintestsplit is not None else False
                temp_foldername = test_images_folder_path if test else images_folder_path
                temp_txtname = test_txt_name if test else txt_name

                text = re.sub(r'\{.*?\}', '', annotation['transcription'])
                temp_image_path = join(dirname(self.path), temp_foldername, f'{name}_{i}{extension}')
                try:
                    crop.save(temp_image_path)
                except SystemError as e:
                    print(f'error for {basename(image["image_path"])}: {e}')
                    continue
                crop_path = Path(temp_image_path).resolve().relative_to(Path(temp_txtname).resolve().parent)
                labels.append((temp_txtname, f'{crop_path.as_posix()}\t{text}\n'))
            return labels

        # Opening an image takes much longer than cutting its crops: skip the images without any usable line
        usable_images = [image for image in existing_images if any(map(is_usable, image.get('annotations', [])))]
        # One generator per image, so the draws do not depend on the order in which the threads run
        generators = [random.Random(random.getrandbits(64)) for _ in usable_images]

        # Threads are enough: OpenCV and Pillow release the GIL while they decode and encode the images
        with ThreadPoolExecutor() as executor:
            crops = list(tqdm(
                executor.map(save_crops, usable_images, generators), total=len(usable_images), desc="Images creation"
            ))

        # Written at the end, so an interrupted run does not leave a label file that looks complete
        for path in dict.fromkeys((txt_name, test_txt_name)):
            labels = [label for image_labels in crops for label_path, label in image_labels if label_path == path]
            if labels:
                with open(join(dirname(self.path), path), 'a', encoding="utf-8") as f:
                    f.writelines(labels)

    def save_no_text_for_paddle(self, path: str | Path) -> int:
        """Write the images without text in a label file that PaddleOCR really uses for training.

        Why this file is needed: in our labels an image without text has an empty list (`[]`),
        which is correct, but PaddleOCR considers it as an invalid sample. `DetLabelEncode`
        returns `None` when there is no box, then `SimpleDataSet` silently loads another image:
        - during training, a random one: the model never sees an image where the right answer is
          "no text", although these images are there to avoid boxes on the drawings;
        - during eval, the next image with text, which is then counted several times: the score is
          wrong and the eval very slow.

        How it is avoided: each image gets one box of 2x2 px in the top left corner, with the
        transcription `###`. For the detection, `###` means "area to ignore": these few pixels do
        not count in the loss nor in the metric. The list is no longer empty, so the image is
        loaded, and everything else in the image is learned as background.

        This file is only for the PaddleOCR detection configs (`label_file_list`, together with
        the usual file of images with text). The original labels must keep `[]`: our own eval does
        not know `###` and would count each of these boxes as a missed line. So do not save it as
        `det_images/detImages_*.txt`, which the notebooks read.

        Args:
            path (str | Path): File to write, replaced if it exists. The image paths are copied
                as they are: `data_dir` is still the folder of the original label file.

        Returns:
            int: Number of images written. Images with text are skipped.
        """
        if Path(path).resolve() == Path(self.path).resolve():
            raise ValueError(f'{path} is the original label file, it should not be replaced')

        ignored_box = {'transcription': '###', 'points': [[0, 0], [2, 0], [2, 2], [0, 2]]}
        no_text = [
            {'image_path': image['image_path'], 'annotations': [ignored_box]}
            for image in self.images if not image['annotations']
        ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.save_dataframe(str(path), no_text)
        return len(no_text)

    def to_mosaic_dataset(
            self,
            count: int,
            name: str = 'mosaics',
            cell_width: tuple[int, int] = (440, 960),
            zone_share: tuple[float, float] = (0.22, 0.42),
            seed: int = 0
        ) -> int:
        """Create mosaics like the ones VideOCR sends to the detection model, from the existing images.

        VideOCR does not detect the text frame by frame: it crops the subtitle zone of about 20
        frames, stitches them in one grid, and this grid is shrunk again before the detection. A
        model that never saw many small lines in one image misses some of them, and VideOCR then
        drops the frames.

        The images are saved in `<dataset folder>/<name>/` and the labels in
        `<dataset folder>/<name>.txt`, in the same format and with the same `data_dir` as the other
        label files. The existing images and labels are not modified. Each mosaic only uses frames
        of one episode, so the train and test sets stay separated.

        Args:
            count (int): Number of mosaics to create.
            name (str, optional): Name of the image folder and of the label file. Do not start it
                with `detImages_`: the notebooks also cut the recognition crops from these files.
                Defaults to `'mosaics'`.
            cell_width (tuple[int, int], optional): Minimum and maximum width of a cell, in pixels.
                VideOCR uses 720 by default. Defaults to `(440, 960)`.
            zone_share (tuple[float, float], optional): Minimum and maximum share of the frame
                height used by the subtitle zone, from the bottom. VideOCR uses 1/3 by default.
                Defaults to `(0.22, 0.42)`.
            seed (int, optional): Seed of the random draws. Defaults to `0`.

        Returns:
            int: Number of text lines in the mosaics.

        Raises:
            FileExistsError: If the label file already exists.
            ValueError: If no frame has text in the subtitle zone.
        """
        root = Path(self.path).parent
        labels = root / f'{name}.txt'
        if labels.exists():
            raise FileExistsError(f'{labels} already exists, delete it to create the mosaics again')

        mosaics = save_mosaics(
            images=self.images, root=root, folder=name, count=count,
            cell_width=cell_width, zone_share=zone_share, seed=seed
        )
        self.save_dataframe(str(labels), mosaics)
        return sum(len(mosaic['annotations']) for mosaic in mosaics)

    def save_dataframe(self, path: str, data):
        with open(path, 'w', encoding='utf-8') as f:
            for item in data:
                transcriptions = [json.dumps(event, ensure_ascii=False) for event in item['annotations']]
                line = f"{item['image_path']}\t[{', '.join(transcriptions)}]\n"
                f.write(line)


