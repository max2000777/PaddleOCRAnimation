import pytest

from PaddleOCRAnimation.video.utilis import clean_label_text


@pytest.mark.parametrize("text, expected", [
    (r"10\h%", "10 %"),
    ("Robin\u00a0?", "Robin ?"),
    ("Robin\u202f?", "Robin ?"),
    (r" Oui \h", "Oui"),
    ("Je le connais", "Je le connais"),
    (r"Une ligne\Nune autre", r"Une ligne\Nune autre"),
])
def test_clean_label_text(text, expected):
    assert clean_label_text(text) == expected
