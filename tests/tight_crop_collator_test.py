import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).parents[1] / 'fine_tunning_paddleOCR/ppocr_ext/tight_crop_collator.py'
spec = importlib.util.spec_from_file_location('tight_crop_collator', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_sample(boxes):
    """640x640 sample whose image holds the kernels, to check that the maps stay aligned."""
    kernels, areas = np.zeros((2, 640, 640), np.float32)
    for x, y, w, h in boxes:
        areas[y:y + h, x:x + w] = 1
        kernels[y + h // 3:y + 2 * h // 3, x + h // 3:x + w - h // 3] = 1
    return [np.stack([kernels] * 3), areas * .5, areas, kernels, np.ones((640, 640), np.float32)]


@pytest.fixture
def always_crop():
    random.seed(0)
    collator = module.TightCropCollator()
    collator.prob = 1
    return collator


def test_crop_keeps_text_and_alignment(always_crop):
    batch = [make_sample([(200, 300, 210, 40)]), make_sample([(10, 580, 210, 40)])]
    for _ in range(50):
        image, _, areas, kernels, mask = always_crop(batch)
        h, w = image.shape[2:]
        assert image.shape == (2, 3, h, w) and kernels.shape == areas.shape == mask.shape == (2, h, w)
        assert h % 32 == w % 32 == 0 and 64 <= h <= 128 and 224 <= w <= 288
        assert (image == kernels[:, None]).all()
        assert (areas.sum((1, 2)) == 210 * 40).all()  # text entirely inside
        assert (mask == 1).all()


def test_line_cut_in_height_is_ignored(always_crop):
    batch = [make_sample([(50, 100, 300, 40)]), make_sample([(50, 200, 300, 300)])]
    cut = 0
    for _ in range(50):
        kernels, mask = always_crop(batch)[3:]
        if kernels.shape[1] < 300:  # size of the small line: the tall one cannot fit
            cut += 1
            assert (mask[0] == 1).all()
            rows = kernels[1].any(axis=1)
            if rows[0] or rows[-1]:
                assert not mask[1][kernels[1] > 0].any()
    assert cut


def test_batch_without_text_or_not_selected_is_unchanged(always_crop):
    empty, text = make_sample([]), make_sample([(200, 300, 210, 40)])
    assert always_crop([empty, empty])[0].shape == (2, 3, 640, 640)
    assert always_crop([empty, text])[0].shape[2] < 640
    always_crop.prob = 0
    assert always_crop([empty, text])[0].shape == (2, 3, 640, 640)
