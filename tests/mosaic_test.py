import json
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from PaddleOCRAnimation.dataset.detDataset import detDataset
from PaddleOCRAnimation.dataset.utilis.mosaic import (
    MAX_SIDE, Frame, Grid, group_frames_by_episode, split_by_visible_text,
)

SIZE = (960, 540)
SUBTITLE = (300, 470, 660, 510)
TITLE = (300, 20, 660, 60)
CUT_BY_ZONE = (300, 340, 660, 400)


def annotation(box, text='Oui'):
    left, top, right, bottom = box
    return {'transcription': text, 'points': [[left, top], [right, top], [right, bottom], [left, bottom]]}


@pytest.fixture
def dataset(tmp_path):
    """Two episodes whose text boxes are painted in the color of the episode, on a black background."""
    lines = []
    for episode, color in (('A', 'red'), ('B', 'lime')):
        for i, boxes in enumerate(([SUBTITLE], [TITLE, SUBTITLE], [TITLE], [CUT_BY_ZONE], [], [])):
            image = Image.new('RGB', SIZE)
            for box in boxes:
                image.paste(color, box)
            path = f'{episode}_s0_t{i}.5.png'
            image.save(tmp_path / path)
            lines.append(f'{path}\t{json.dumps([annotation(box) for box in boxes])}\n')
        Image.new('RGB', (200, 80), 'blue').save(tmp_path / f'{episode}_s0_t0.5_e0.png')
        lines.append(f'{episode}_s0_t0.5_e0.png\t{json.dumps([annotation((10, 10, 190, 70))])}\n')
    labels = tmp_path / 'detImages_text.txt'
    labels.write_text(''.join(lines), encoding='utf-8')
    return detDataset.make_dataset(str(labels))


def test_mosaics_match_their_labels(dataset, tmp_path):
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    lines = dataset.to_mosaic_dataset(count=30)
    assert {path: path.read_bytes() for path in before} == before

    mosaics = detDataset.make_dataset(str(tmp_path / 'mosaics.txt'))
    mosaics.verify_dataset()
    assert len(mosaics) == 30
    assert lines == sum(len(mosaic['annotations']) for mosaic in mosaics.images)

    for i, mosaic in enumerate(mosaics.images):
        pixels = np.asarray(mosaics.display_image(i).convert('RGB')).astype(int)
        assert max(pixels.shape[:2]) <= MAX_SIDE
        assert mosaic['annotations']

        painted = pixels.max(axis=2) > 128
        labelled = np.zeros_like(painted)
        colors = set()
        for box in mosaic['annotations']:
            (left, top), _, (right, bottom), _ = box['points']
            assert painted[top + 2:bottom - 2, left + 2:right - 2].all()
            colors.add(tuple(pixels[(top + bottom) // 2, (left + right) // 2] > 128))
            labelled[max(0, top - 2):bottom + 2, max(0, left - 2):right + 2] = True
        assert not (painted & ~labelled).any()
        assert colors in ({(True, False, False)}, {(False, True, False)})


def test_mosaics_keep_the_look_of_the_lines(dataset, tmp_path):
    for image in dataset.images:
        for line in image['annotations']:
            line |= {'font': 'Arial', 'italic': True, 'baseline_points': line['points']}
    dataset.to_mosaic_dataset(count=2)

    mosaics = detDataset.make_dataset(str(tmp_path / 'mosaics.txt'))
    for mosaic in mosaics.images:
        for line in mosaic['annotations']:
            assert line.keys() == {'transcription', 'points', 'font', 'italic'}
            assert (line['font'], line['italic']) == ('Arial', True)


def test_mosaics_are_reproducible_and_never_replaced(dataset, tmp_path):
    dataset.to_mosaic_dataset(count=3, name='first', seed=1)
    dataset.to_mosaic_dataset(count=3, name='second', seed=1)
    for i in range(3):
        name = f'mosaic_{i:05d}.jpg'
        assert (tmp_path / 'first' / name).read_bytes() == (tmp_path / 'second' / name).read_bytes()
    with pytest.raises(FileExistsError):
        dataset.to_mosaic_dataset(count=1, name='first')


def test_mosaics_need_text_in_the_zone(dataset):
    dataset.images = [image for image in dataset.images if not image['annotations']]
    with pytest.raises(ValueError):
        dataset.to_mosaic_dataset(count=1)


def test_group_frames_by_episode_keeps_the_common_size(dataset, tmp_path):
    Image.new('RGB', (960, 100)).save(tmp_path / 'A_s0_t99.0.png')
    images = dataset.images + [{'image_path': 'A_s0_t99.0.png', 'annotations': []}]
    groups = group_frames_by_episode(images, tmp_path)
    assert [len(frames) for frames in groups] == [6, 6]
    assert {frame.size for frames in groups for frame in frames} == {SIZE}


def test_split_by_visible_text():
    frames = [Frame(Path(str(i)), SIZE, [annotation(box) for box in boxes])
              for i, boxes in enumerate(([TITLE, SUBTITLE], [TITLE], [CUT_BY_ZONE, SUBTITLE], []))]
    with_text, without_text = split_by_visible_text(frames, top=360)
    assert [(frame.path.name, frame.annotations) for frame in with_text] == [('0', [annotation(SUBTITLE)])]
    assert [(frame.path.name, frame.annotations) for frame in without_text] == [('1', []), ('3', [])]


def test_grid_respects_videocr_limits():
    rng = random.Random(0)
    grids = [Grid.draw(720, 134, rng) for _ in range(300)]
    assert {grid.columns for grid in grids} == {1, 2}
    assert max(grid.cells for grid in grids) == 20
    assert max(grid.size for grid in grids) == (1450, 1430)
    assert Grid(2, 3, 720, 134).position(2) == (0, 144)
    assert Grid(3, 2, 400, 100).size == (810, 100)
