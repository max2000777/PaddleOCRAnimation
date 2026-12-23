"""Helpers to load custom PaddleOCR models and look at what each pipeline stage does."""
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml
from PIL import Image, ImageDraw


def read_model_name(model_dir: str | Path) -> str:
    """Return the `Global.model_name` of an exported model.

    PaddleX refuses a model whose name does not match, whatever the folder is called.

    Args:
        model_dir (str | Path): Folder containing the exported `inference.yml`.
    """
    config_path = Path(model_dir) / 'inference.yml'
    if not config_path.exists():
        raise FileNotFoundError(f'{config_path} does not exist, is {model_dir} an exported model?')
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)['Global']['model_name']


def ocr_kwargs(det_dir: str | Path, rec_dir: str | Path) -> dict:
    """Build the `PaddleOCR(**kwargs)` arguments used to run a det + rec pair of exported models.

    Thresholds are left out on purpose: the pipeline defaults are the values used by
    VideOCR and Subtitle Edit.

    Args:
        det_dir (str | Path): Folder of the exported detection model.
        rec_dir (str | Path): Folder of the exported recognition model.
    """
    return {
        'text_detection_model_dir': str(det_dir),
        'text_detection_model_name': read_model_name(det_dir),
        'text_recognition_model_dir': str(rec_dir),
        'text_recognition_model_name': read_model_name(rec_dir),
        'use_doc_orientation_classify': False,
        'use_doc_unwarping': False,
        'use_textline_orientation': False,
    }


def draw_ocr_result(
        result: dict, image: Image.Image, detected: bool = False,
        color: tuple[int, int, int] = (255, 0, 80)
) -> Image.Image:
    """Draw the boxes of an OCR result on a copy of the image.

    Args:
        result (dict): One result of `PaddleOCR.predict` or `TextDetection.predict`.
        image (Image.Image): The image given to the model.
        detected (bool): If `True` draw every detected box (`dt_polys`), otherwise only those
            whose text was kept by the recognition (`rec_polys`).
        color (tuple[int, int, int]): RGB color of the boxes.
    """
    out = image.convert('RGB')
    draw = ImageDraw.Draw(out)
    width = max(1, round(out.height / 400))
    for poly in result['dt_polys' if detected else 'rec_polys']:
        points = [(int(x), int(y)) for x, y in poly]
        draw.line(points + points[:1], fill=color, width=width)
    return out


@contextmanager
def capture_rec_inputs(ocr) -> Iterator[list[tuple[Image.Image, str, float]]]:
    """Capture the crops sent by the detection to the recognition model.

    Useful to understand why two detection models with nearly identical boxes give
    different texts. The original recognition model is restored on exit.

    Note:
        Within one image, PaddleX sorts the crops by width/height ratio: the order is not
        the one of `dt_polys`.

    Args:
        ocr (PaddleOCR): The pipeline to observe.

    Yields:
        list: Filled during `ocr.predict` with one `(crop, text, score)` per crop.

    Example:
        >>> with capture_rec_inputs(ocr) as crops:
        ...     ocr.predict(image)
        >>> crops[0][0].save('crop.png')
    """
    pipeline = ocr.paddlex_pipeline._pipeline
    rec_model = pipeline.text_rec_model
    captured: list[tuple[Image.Image, str, float]] = []

    def wrapper(images, *args, **kwargs):
        for image, result in zip(images, rec_model(images, *args, **kwargs)):
            text = result['rec_text']
            text = text if isinstance(text, str) else text[0]  # tuple when return_word_box=True
            rgb = np.ascontiguousarray(image[..., ::-1])  # the pipeline works in BGR
            captured.append((Image.fromarray(rgb), text, float(result['rec_score'])))
            yield result

    pipeline.text_rec_model = wrapper
    try:
        yield captured
    finally:
        pipeline.text_rec_model = rec_model
