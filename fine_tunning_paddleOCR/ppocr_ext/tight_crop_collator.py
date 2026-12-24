"""
Recadrage serré autour du texte pour une partie des lots d'entraînement du det.

Pourquoi : RandomCrop pose chaque image dans un cadre fixe de 640x640 et remplit le reste de
noir. Une petite image façon VobSub y est donc toujours entourée de beaucoup de vide (93 % de
noir en médiane), alors qu'à l'inférence elle arrive presque telle quelle, avec le texte près
des bords. Un fine-tune sans ce recadrage perd peu à peu la détection de ces images (mesures
dans NOTES.md). Toutes les images d'un lot devant avoir la même taille, la taille ne peut
varier que d'un lot à l'autre : c'est donc fait ici, au moment d'assembler le lot.

Installation : copier ce fichier dans `<PaddleOCR>/ppocr/data/`, puis ajouter dans
`<PaddleOCR>/ppocr/data/collate_fn.py` :

    from .tight_crop_collator import TightCropCollator

Utilisation, dans la config (section Train seulement) :

    loader:
      collate_fn: TightCropCollator

Seul l'entraînement change : le modèle exporté reste un DB standard.
"""

import random

import cv2
import numpy as np

__all__ = ["TightCropCollator"]


class TightCropCollator:
    """Assemble a DB training batch, cropped around the text with probability `prob`.

    PaddleOCR creates the collator without arguments: change the class attributes to tune it.
    Samples must follow the det `KeepKeys` order: image (CHW), threshold_map, threshold_mask,
    shrink_map, shrink_mask.

    Attributes:
        prob: Share of the batches that are cropped. The others keep the RandomCrop size.
        max_margin: Maximum total margin (px) added to the text size, on each axis.
        multiple: The crop size is rounded up to a multiple of this (network stride).
        min_size: Minimum crop side (px), same value as `limit_side_len` at inference.
    """

    prob = 0.5
    max_margin = 64
    multiple = 32
    min_size = 64

    def __call__(self, batch):
        if random.random() < self.prob:
            batch = self.crop_batch(batch)
        return [np.stack(values) for values in zip(*batch)]

    def crop_batch(self, batch):
        """Crop every sample to the size of one text of the batch, plus a random margin."""
        boxes = [self.random_text_box(sample[2]) for sample in batch]
        known = [box for box in boxes if box is not None]
        if not known:
            return batch
        _, _, text_w, text_h = random.choice(known)
        full_h, full_w = batch[0][0].shape[1:]
        h = self.crop_side(text_h, full_h)
        w = self.crop_side(text_w, full_w)
        return [self.crop_sample(sample, box, h, w) for sample, box in zip(batch, boxes)]

    def crop_side(self, length, full):
        side = length + random.randint(0, self.max_margin)
        side = int(np.ceil(side / self.multiple)) * self.multiple
        return min(full, max(self.min_size, side))

    @staticmethod
    def random_text_box(threshold_mask):
        """Return (x, y, w, h) of a random text area, or None without any readable text."""
        n, _, stats, _ = cv2.connectedComponentsWithStats((threshold_mask > 0).astype(np.uint8))
        if n < 2:
            return None
        return tuple(int(v) for v in stats[random.randint(1, n - 1)][:4])

    @staticmethod
    def random_start(pos, length, size, full):
        """Return a random window start, keeping the text entirely inside when it fits."""
        low, high = sorted((pos + length - size, pos))
        return random.randint(min(max(low, 0), full - size), max(0, min(high, full - size)))

    def crop_sample(self, sample, box, h, w):
        """Crop the image and its four maps at the same place."""
        full_h, full_w = sample[0].shape[1:]
        x, y, box_w, box_h = box or (0, 0, full_w, full_h)
        top = self.random_start(y, box_h, h, full_h)
        left = self.random_start(x, box_w, w, full_w)
        window = (..., slice(top, top + h), slice(left, left + w))
        image, threshold_map, threshold_mask, shrink_map, shrink_mask = (a[window] for a in sample)

        # A line cut in its height is no longer readable: ignore it instead of learning it
        n, labels, stats, _ = cv2.connectedComponentsWithStats((sample[3] > 0).astype(np.uint8))
        for i in range(1, n):
            line_top = stats[i][1]
            line_bottom = line_top + stats[i][3]
            if line_top < top < line_bottom or line_top < top + h < line_bottom:
                shrink_mask = np.where(labels[window] == i, 0, shrink_mask).astype(shrink_mask.dtype)
        return [image, threshold_map, threshold_mask, shrink_map, shrink_mask]
