"""Color isolation of the VobSub images, as done by the batch conversion of Subtitle Edit.

Subtitle Edit keeps one color of the image (the text), draws it in black on white, and drops the
others (outline, anti-aliasing). The OCR window of the same software does not do it. Source:
https://github.com/SubtitleEdit/subtitleedit/blob/68f7a00/src/libse/Common/VobSubColorIsolation.cs
"""

import cv2
import numpy as np
from PIL import Image

from ...video.classes import eventWithPil

ALPHA_THRESHOLD = 128
# A VobSub image has 4 colors, and one of them is the transparent background
VOBSUB_COLORS = 3
BORDER = 10
# Transparent pixels kept around the drawing (left, top, right, bottom)
CROP_MARGIN = (3, 3, 6, 6)

# An isolated part smaller than this is an artefact, not a dot
MIN_PART_AREA = 6
MIN_PART_SHARE = 0.25


def _opaque_colors(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Reduce an image to the colors of a VobSub.

    Returns:
        tuple[np.ndarray, np.ndarray]: The color index of each pixel, and the visible pixels.
    """
    pixels = np.asarray(image.convert('RGBA'))
    opaque = pixels[..., 3] >= ALPHA_THRESHOLD
    indexes = np.zeros(opaque.shape, dtype=np.uint8)
    if opaque.any():
        visible = Image.fromarray(pixels[opaque][None, :, :3].copy())
        indexes[opaque] = np.asarray(visible.quantize(VOBSUB_COLORS, kmeans=1, dither=Image.Dither.NONE))[0]
    return indexes, opaque


def isolate_text_color(image: Image.Image) -> np.ndarray:
    """Find the pixels of the text, with the rule of Subtitle Edit.

    The text is the color that touches the transparent background the least, compared to its number
    of pixels: the outline surrounds it.

    Args:
        image (Image.Image): Transparent subtitle image. More than 3 visible colors are first
            reduced to 3, as when a VobSub is created.

    Returns:
        np.ndarray: Boolean mask of the kept pixels, empty if nothing is visible.
    """
    indexes, opaque = _opaque_colors(image)
    if not opaque.any():
        return opaque

    background = ~np.pad(opaque, 1)
    sides = (
        background[1:-1, :-2].astype(np.uint8) + background[1:-1, 2:] + background[:-2, 1:-1] + background[2:, 1:-1]
    )
    counts = np.bincount(indexes[opaque])
    borders = np.bincount(indexes[opaque], weights=sides[opaque])

    candidates = np.flatnonzero(counts >= max(8, opaque.sum() // 20))
    if candidates.size:
        kept = candidates[np.argmin((borders[candidates] + 1) / (counts[candidates] + 1))]
    else:
        kept = counts.argmax()
    return opaque & (indexes == kept)


def _loses_text(image: Image.Image, kept: np.ndarray) -> bool:
    """Return True if a visible part of the image, such as a word of another color, is not kept."""
    opaque = np.asarray(image.getchannel('A')) >= ALPHA_THRESHOLD
    _, parts = cv2.connectedComponents(opaque.astype(np.uint8), connectivity=8)
    areas = np.bincount(parts.ravel())[1:]
    shares = np.bincount(parts.ravel(), weights=kept.ravel())[1:] / areas
    return bool((shares[areas >= MIN_PART_AREA] < MIN_PART_SHARE * kept.sum() / opaque.sum()).any())


def isolate_event(event: eventWithPil) -> eventWithPil | None:
    """Turn a small subtitle image into the one that Subtitle Edit gives to PaddleOCR.

    The text becomes black on a white area cropped around the drawing, surrounded by a black border
    then by a transparent one. The boxes follow, and can go over the black border.

    Args:
        event (eventWithPil): Small transparent image, modified in place.

    Returns:
        eventWithPil | None: The same event, or None, without any change, if a part of the text would
            disappear: its label would be wrong.
    """
    kept = isolate_text_color(event.image)
    if not kept.any() or _loses_text(event.image, kept):
        return None

    left, top, right, bottom = Image.fromarray(np.asarray(event.image.getchannel('A')) >= ALPHA_THRESHOLD).getbbox()
    margins = [margin + 2 * BORDER for margin in CROP_MARGIN]
    width, height = event.image.size
    x, y = margins[0] - left, margins[1] - top
    event.add_padding((x, y, right + margins[2] - width, bottom + margins[3] - height))

    width, height = event.image.size
    result = np.zeros((height, width, 4), dtype=np.uint8)
    result[BORDER:-BORDER, BORDER:-BORDER, 3] = 255
    result[2 * BORDER:-2 * BORDER, 2 * BORDER:-2 * BORDER] = 255
    rows, columns = np.nonzero(kept)
    result[rows + y, columns + x, :3] = 0
    event.image = Image.fromarray(result)
    return event
