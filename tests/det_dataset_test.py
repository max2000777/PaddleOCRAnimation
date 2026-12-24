import json

import pytest
from PIL import Image

from PaddleOCRAnimation.dataset.detDataset import detDataset


def test_save_no_text_for_paddle(tmp_path):
    for name in ("text.png", "empty.png"):
        Image.new("RGB", (200, 100)).save(tmp_path / name)
    label = [{"transcription": "Oui", "points": [[40, 30], [160, 30], [160, 70], [40, 70]]}]
    det_txt = tmp_path / "det.txt"
    original = f"text.png\t{json.dumps(label)}\nempty.png\t[]\n"
    det_txt.write_text(original, encoding="utf-8")
    dataset = detDataset.make_dataset(str(det_txt))

    out = tmp_path / "paddle" / "noText.txt"
    assert dataset.save_no_text_for_paddle(out) == 1
    assert dataset.save_no_text_for_paddle(out) == 1   # replaced, not completed

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    path, annotations = lines[0].split("\t")
    assert path == "empty.png"
    assert [box["transcription"] for box in json.loads(annotations)] == ["###"]

    # The original labels, in the file and in memory, still have an empty list
    assert det_txt.read_text(encoding="utf-8") == original
    assert dataset["empty.png"]["annotations"] == []
    with pytest.raises(ValueError):
        dataset.save_no_text_for_paddle(det_txt)
