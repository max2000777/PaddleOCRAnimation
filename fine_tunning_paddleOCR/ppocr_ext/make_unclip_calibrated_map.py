"""
Cartes DB (shrink map / threshold map) calibrées sur l'unclip appliqué à l'inférence.

Pourquoi : MakeShrinkMap rétrécit chaque polygone de D = A(1 - r²)/L, et DBPostProcess
ré-agrandit le kernel prédit de D' = unclip_ratio * A'/L'. Avec r constant, ces deux
opérations ne sont l'inverse l'une de l'autre que pour une seule forme de boîte : avec
r=0.4 et unclip 1.5, une ligne de sous-titre (W/H ≈ 20) revient ~25 % de H trop courte à
chaque bout. Ici le kernel est calculé pour que unclip(kernel, unclip_ratio) redonne
exactement la boîte GT, quelle que soit sa longueur.

Installation : copier ce fichier dans `<PaddleOCR>/ppocr/data/imaug/`, puis ajouter dans
`<PaddleOCR>/ppocr/data/imaug/__init__.py` :

    from .make_unclip_calibrated_map import MakeShrinkMapUnclip, MakeBorderMapUnclip

Seul l'entraînement change : le modèle exporté reste un DB standard.
"""

import numpy as np
import cv2
import pyclipper
from shapely.geometry import Polygon

from .make_shrink_map import MakeShrinkMap
from .make_border_map import MakeBorderMap

__all__ = ["MakeShrinkMapUnclip", "MakeBorderMapUnclip", "unclip_inverse_distance"]


def unclip_inverse_distance(polygon, unclip_ratio=1.5):
    """Inward offset d such that DBPostProcess restores `polygon` from its kernel.

    DBPostProcess expands the min-area rectangle (w, h) of the predicted kernel by
    D' = u * w * h / (2 * (w + h)). Requiring w + 2D' = W and h + 2D' = H, where (W, H)
    is the min-area rectangle of the target polygon, gives
        (8 + 4u) d² - (2 + 2u)(W + H) d + u W H = 0,
    whose smaller root is the kernel offset d (≈ 0.21 H for a square, ≈ 0.30 H for a
    long line when u = 1.5).

    Args:
        polygon: Target box as an (N, 2) array of points.
        unclip_ratio: The unclip ratio used at inference.

    Returns:
        float: The distance by which the polygon must be shrunk.
    """
    (_, _), (W, H), _ = cv2.minAreaRect(np.asarray(polygon, dtype=np.float32))
    u = unclip_ratio
    a = 8 + 4 * u
    b = (2 + 2 * u) * (W + H)
    c = u * W * H
    return (b - np.sqrt(max(b * b - 4 * a * c, 0.0))) / (2 * a)


class MakeShrinkMapUnclip(MakeShrinkMap):
    """MakeShrinkMap whose kernel is the exact inverse of the inference unclip.

    Same outputs and ignore rules as MakeShrinkMap (`###` tags and boxes smaller than
    `min_text_size` are masked out of the loss), but the shrink distance comes from
    `unclip_inverse_distance` instead of a fixed `shrink_ratio`.
    """

    def __init__(self, min_text_size=8, unclip_ratio=1.5, **kwargs):
        super().__init__(min_text_size=min_text_size)
        self.unclip_ratio = unclip_ratio

    def __call__(self, data):
        image = data["image"]
        h, w = image.shape[:2]
        text_polys, ignore_tags = self.validate_polygons(
            data["polys"], data["ignore_tags"], h, w
        )
        gt = np.zeros((h, w), dtype=np.float32)
        mask = np.ones((h, w), dtype=np.float32)
        for i, polygon in enumerate(text_polys):
            height = polygon[:, 1].max() - polygon[:, 1].min()
            width = polygon[:, 0].max() - polygon[:, 0].min()
            if (
                ignore_tags[i]
                or min(height, width) < self.min_text_size
                or np.isnan(polygon).any()
            ):
                cv2.fillPoly(mask, polygon.astype(np.int32)[np.newaxis, :, :], 0)
                ignore_tags[i] = True
                continue

            padding = pyclipper.PyclipperOffset()
            padding.AddPath(
                [tuple(p) for p in polygon], pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON
            )
            shrunk = padding.Execute(-unclip_inverse_distance(polygon, self.unclip_ratio))
            if len(shrunk) != 1:
                # empty or split kernel: better ignored than taught as background
                cv2.fillPoly(mask, polygon.astype(np.int32)[np.newaxis, :, :], 0)
                ignore_tags[i] = True
                continue
            cv2.fillPoly(gt, [np.array(shrunk[0]).reshape(-1, 2).astype(np.int32)], 1)

        data["shrink_map"] = gt
        data["shrink_mask"] = mask
        return data


class MakeBorderMapUnclip(MakeBorderMap):
    """MakeBorderMap using the same per-box distance as MakeShrinkMapUnclip.

    The threshold map is only supervised during training, but keeping its border width
    equal to the kernel offset keeps both DB branches consistent.
    """

    def __init__(self, unclip_ratio=1.5, thresh_min=0.3, thresh_max=0.7, **kwargs):
        super().__init__(thresh_min=thresh_min, thresh_max=thresh_max)
        self.unclip_ratio = unclip_ratio

    def __call__(self, data):
        img = data["image"]
        text_polys = data["polys"]
        ignore_tags = data["ignore_tags"]

        canvas = np.zeros(img.shape[:2], dtype=np.float32)
        mask = np.zeros(img.shape[:2], dtype=np.float32)
        for i in range(len(text_polys)):
            if ignore_tags[i]:
                continue
            polygon = np.array(text_polys[i])
            if np.isnan(polygon).any():
                continue
            shape = Polygon(polygon)
            if shape.area <= 0:
                continue
            d = unclip_inverse_distance(polygon, self.unclip_ratio)
            # draw_border_map derives its distance from a ratio: D = A(1 - r²)/L
            ratio = np.sqrt(max(1 - d * shape.length / shape.area, 0.0))
            self.draw_border_map(polygon, canvas, mask=mask, shrink_ratio=ratio)
        canvas = canvas * (self.thresh_max - self.thresh_min) + self.thresh_min

        data["threshold_map"] = canvas
        data["threshold_mask"] = mask
        return data
