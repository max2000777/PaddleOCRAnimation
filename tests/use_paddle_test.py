from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from PaddleOCRAnimation.use_paddle.eval.rec_errors import analyse_rec_errors, edge_dots
from PaddleOCRAnimation.use_paddle.inspection import capture_rec_inputs, draw_ocr_result, read_model_name


@pytest.mark.parametrize("text, expected", [
    ("Oui.", (0, 1)), ("...et toi ?", (3, 0)), ("..non...", (2, 3)), ("...", (0, 3)), ("", (0, 0)), ("a.b", (0, 0)),
])
def test_edge_dots(text, expected):
    assert edge_dots(text) == expected


def test_analyse_rec_errors():
    report = analyse_rec_errors(
        ["Je le connais", "Attends…", "Oui", "Non", "Ah.......", "Bien"],
        ["Jeleconnais", "Attends...", "Oui.", "non", "Ah", "Rien"],
    )
    assert report.errors["index"].tolist() == [0, 2, 3, 4, 5]
    assert report.errors["only_spaces"].tolist() == [True, False, False, False, False]
    assert report.errors["only_dots"].tolist() == [False, True, False, True, False]
    assert report.errors["only_case"].tolist() == [False, False, True, False, False]
    assert report.dots.loc["3", "3"] == 1
    assert report.dots.loc["0", "1"] == 1  # dot added by the model
    assert report.dots.loc["5+", "0"] == 1
    summary = report.summary()
    assert summary["wrong_lines"] == 5
    assert summary["edges_with_dots_error_rate"] == pytest.approx(2 / 3)


def test_analyse_rec_errors_without_error():
    assert analyse_rec_errors(["Oui", "l'eau…"], ["Oui", "l’eau..."]).summary()["error_rate"] == 0
    with pytest.raises(ValueError):
        analyse_rec_errors(["Oui"], [])


def test_capture_rec_inputs_restores_the_model():
    def rec_model(images, **kwargs):
        for _ in images:
            yield {"rec_text": "Oui", "rec_score": 0.9}

    pipeline = SimpleNamespace(text_rec_model=rec_model)
    ocr = SimpleNamespace(paddlex_pipeline=SimpleNamespace(_pipeline=pipeline))
    blue_bgr = np.zeros((4, 8, 3), dtype=np.uint8)
    blue_bgr[..., 0] = 255
    with pytest.raises(RuntimeError):
        with capture_rec_inputs(ocr) as crops:
            assert [r["rec_text"] for r in pipeline.text_rec_model([blue_bgr])] == ["Oui"]
            raise RuntimeError
    assert pipeline.text_rec_model is rec_model
    image, text, score = crops[0]
    assert (image.size, image.getpixel((0, 0)), text, score) == ((8, 4), (0, 0, 255), "Oui", 0.9)


def test_draw_ocr_result():
    image = Image.new("RGBA", (40, 20))
    result = {"dt_polys": [np.array([[5, 5], [30, 5], [30, 15], [5, 15]])], "rec_polys": []}
    assert draw_ocr_result(result, image).getpixel((5, 5)) == (0, 0, 0)
    assert draw_ocr_result(result, image, detected=True).getpixel((5, 5)) == (255, 0, 80)
    assert image.getpixel((5, 5)) == (0, 0, 0, 0)


def test_read_model_name(tmp_path):
    (tmp_path / "inference.yml").write_text("Global:\n  model_name: PP-OCRv6_small_det\n", encoding="utf-8")
    assert read_model_name(tmp_path) == "PP-OCRv6_small_det"
    with pytest.raises(FileNotFoundError):
        read_model_name(tmp_path / "missing")
