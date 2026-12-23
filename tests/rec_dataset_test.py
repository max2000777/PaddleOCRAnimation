import json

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
