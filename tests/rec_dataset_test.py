import json
import random
from pathlib import Path

import pytest
from PIL import Image

from PaddleOCRAnimation.dataset.detDataset import detDataset


def test_to_rec_dataset_keeps_colors(tmp_path):
    Image.new("RGB", (200, 100), (250, 200, 10)).save(tmp_path / "yellow.png")
    label = [{"transcription": "Oui", "points": [[40, 30], [160, 30], [160, 70], [40, 70]]}]
    det_txt = tmp_path / "det.txt"
    det_txt.write_text(f"yellow.png\t{json.dumps(label)}\n", encoding="utf-8")

    detDataset.make_dataset(str(det_txt)).to_rec_dataset(
        dataset_root_path=str(tmp_path / "rec" / "train"), txt_name="recTrain.txt"
    )

    path, text = (tmp_path / "rec" / "recTrain.txt").read_text(encoding="utf-8").strip().split("\t")
    crop = Image.open(tmp_path / "rec" / path).convert("RGB")
    assert text == "Oui"
    assert crop.getpixel((crop.width // 2, crop.height // 2)) == (250, 200, 10)


def write_det_dataset(folder: Path, count: int) -> detDataset:
    """Images of one color each, with one short line, one long line and one ignored area."""
    lines = []
    for i in range(count):
        Image.new("RGB", (200, 160), (i, 255 - i, 40)).save(folder / f"image_{i:02d}.png")
        lines.append((f"image_{i:02d}.png", [
            {"transcription": text, "points": [[40, y], [160, y], [160, y + 30], [40, y + 30]]}
            for y, text in ((10, "Une ligne bien trop longue"), (60, f"Oui {i}"), (110, "###"))
        ]))
    return write_labels(folder, lines)


def write_labels(folder: Path, lines: list[tuple[str, list[dict]]]) -> detDataset:
    det_txt = folder / "det.txt"
    det_txt.write_text("".join(f"{path}\t{json.dumps(label)}\n" for path, label in lines), encoding="utf-8")
    return detDataset.make_dataset(str(det_txt))


def test_to_rec_dataset_keeps_each_text_with_its_image(tmp_path):
    write_det_dataset(tmp_path, 40).to_rec_dataset(
        dataset_root_path=str(tmp_path / "rec" / "train"), txt_name="recTrain.txt", max_text_length=10
    )

    labels = [l.split("\t") for l in (tmp_path / "rec" / "recTrain.txt").read_text(encoding="utf-8").splitlines()]
    # same order as the detection labels, and the crop is named after the rank of the line in its image
    assert labels == [[f"train/image_{i:02d}_1.png", f"Oui {i}"] for i in range(40)]
    assert len(list((tmp_path / "rec" / "train").iterdir())) == 40
    for i, (path, _) in enumerate(labels):
        crop = Image.open(tmp_path / "rec" / path).convert("RGB")
        assert crop.getpixel((crop.width // 2, crop.height // 2)) == (i, 255 - i, 40)


def test_to_rec_dataset_only_depends_on_the_seed(tmp_path):
    dataset = write_det_dataset(tmp_path, 40)
    results = []
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        random.seed(seed)
        dataset.to_rec_dataset(dataset_root_path=str(tmp_path / name), traintestsplit=0.5)
        files = sorted(path for path in (tmp_path / name).rglob("*") if path.is_file())
        results.append({path.relative_to(tmp_path / name): path.read_bytes() for path in files})

    assert results[0] == results[1] != results[2]
    train, test = ((tmp_path / "a" / name).read_text(encoding="utf-8").splitlines()
                   for name in ("recTrain.txt", "recTest.txt"))
    assert train and test and len(train) + len(test) == 80
    assert all(l.startswith("train/") for l in train) and all(l.startswith("test/") for l in test)


def test_to_rec_dataset_only_opens_the_images_with_a_usable_line(tmp_path):
    points = [[0, 0], [9, 0], [9, 9], [0, 9]]
    unused = [[], [{"transcription": "###", "points": points}], [{"transcription": "Trop long", "points": points}]]
    for annotations in unused:
        Image.new("RGB", (20, 20)).save(tmp_path / "broken.png")
        dataset = write_labels(tmp_path, [("broken.png", annotations)])
        (tmp_path / "broken.png").write_bytes(b"not an image")
        dataset.to_rec_dataset(
            dataset_root_path=str(tmp_path / "rec" / "train"), txt_name="recTrain.txt", max_text_length=5
        )
    assert not (tmp_path / "rec" / "recTrain.txt").exists()


def test_to_rec_dataset_writes_no_label_file_when_it_fails(tmp_path):
    dataset = write_det_dataset(tmp_path, 10)
    (tmp_path / "image_07.png").write_bytes(b"not an image")

    with pytest.raises(Exception, match="image_07.png"):
        dataset.to_rec_dataset(dataset_root_path=str(tmp_path / "rec" / "train"), txt_name="recTrain.txt")
    assert not (tmp_path / "rec" / "recTrain.txt").exists()
