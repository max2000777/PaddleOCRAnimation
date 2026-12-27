import json
import os
import random
import threading
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from PaddleOCRAnimation.dataset import create_dataset
from PaddleOCRAnimation.dataset.utilis.create_dataset_utilis import remove_empty_dirs
from PaddleOCRAnimation.dataset.utilis.isolated_process import run_in_new_process, stop_running_processes

VIDEO = Path(__file__).parent.parent / 'examples' / 'data' / 'testVidExtrait.mkv'


@pytest.fixture(autouse=True)
def log_in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def videos(tmp_path) -> Path:
    """Two episodes of the same series and a broken file."""
    series = tmp_path / 'videos' / 'series'
    series.mkdir(parents=True)
    for name in ('episode 1.mkv', 'episode 2.mkv'):
        (series / name).symlink_to(VIDEO)
    (series / 'broken.mkv').write_text('not a video')
    return series.parent


def read_labels(path: Path) -> dict[str, list[dict]]:
    lines = path.read_text(encoding='utf-8').splitlines()
    return {image: json.loads(boxes) for image, boxes in (line.split('\t') for line in lines)}


def draw_numbers() -> tuple[float, float]:
    """Draw from the two generators used to create a dataset."""
    return random.random(), np.random.uniform()


def wait(seconds: float) -> None:
    time.sleep(seconds)


def test_run_in_new_process_returns_the_result():
    assert run_in_new_process(os.getpid, 'INFO', None) != os.getpid()


def test_each_process_has_its_own_seed():
    first, second = (run_in_new_process(draw_numbers, 'INFO', None) for _ in range(2))
    assert first[0] != second[0]
    assert first[1] != second[1]


def test_crash_is_reported_as_an_exception():
    with pytest.raises(BrokenProcessPool):
        run_in_new_process(os.abort, 'INFO', None)


def test_running_processes_can_be_stopped():
    timer = threading.Timer(2, stop_running_processes)
    timer.start()
    start = time.monotonic()
    with pytest.raises(BrokenProcessPool):
        run_in_new_process(wait, 'INFO', None, seconds=60)
    assert time.monotonic() - start < 30


def test_parallel_videos_give_a_complete_dataset(videos, tmp_path):
    dataset = tmp_path / 'dataset'
    create_dataset.create_ocr_dataset(videos, dataset_path=dataset, p_timing=0.05, padding=0.1, parallel_videos=2)

    images_dir = dataset / 'det_images'
    with_text = read_labels(images_dir / 'detImages_text.txt')
    labels = {}
    for path in images_dir.glob('detImages_*.txt'):
        labels |= read_labels(path)
    assert set(labels) == {path.relative_to(images_dir).as_posix() for path in images_dir.rglob('*.png')}
    for episode in ('episode 1', 'episode 2'):
        assert any(episode in image for image in with_text)
    for image, boxes in with_text.items():
        width, height = Image.open(images_dir / image).size
        assert boxes
        assert all(0 <= x <= width and 0 <= y <= height for box in boxes for x, y in box['points'])
        assert all(box['font'] for box in boxes)  # found in the process of the video


def test_failed_video_does_not_stop_the_others(videos, tmp_path, monkeypatch):
    processed = []

    def fake_run(function, video_path, **_):
        processed.append(video_path.name)
        if video_path.name == 'episode 1.mkv':
            raise BrokenProcessPool('crash')
        return []

    monkeypatch.setattr(create_dataset, 'run_in_new_process', fake_run)
    with pytest.warns(UserWarning, match=r'1 videos failed.*episode 1\.mkv'):
        create_dataset.create_ocr_dataset(videos, dataset_path=tmp_path / 'dataset')
    assert sorted(processed) == ['broken.mkv', 'episode 1.mkv', 'episode 2.mkv']


def test_remove_empty_dirs_keeps_files_and_root(tmp_path):
    root = tmp_path / 'attachements'
    (root / 'series' / 'empty').mkdir(parents=True)
    (root / 'only_empty' / 'empty').mkdir(parents=True)
    (root / 'series' / 'font.ttf').touch()
    remove_empty_dirs(root)
    assert sorted(path.relative_to(root).as_posix() for path in root.rglob('*')) == ['series', 'series/font.ttf']
    (root / 'series' / 'font.ttf').unlink()
    remove_empty_dirs(root)
    assert root.exists() and not any(root.iterdir())
