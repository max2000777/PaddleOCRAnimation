from types import SimpleNamespace

import matplotlib.font_manager as fm
import pytest
from ass import line
from PIL import Image

from PaddleOCRAnimation.dataset.utilis import disturb
from PaddleOCRAnimation.video.classes import FrameToBoxEvent, eventWithPil
from PaddleOCRAnimation.video.sub.box import Box


@pytest.fixture(autouse=True)
def clear_font_cache():
    disturb.get_french_fonts.cache_clear()
    yield
    disturb.get_french_fonts.cache_clear()


class FakeFont:
    def __init__(self, family_name: str, chars):
        self.family_name = family_name
        self.chars = chars

    def get_charmap(self):
        return {ord(c): i for i, c in enumerate(self.chars)}


def mock_fonts(monkeypatch, fonts: dict):
    def get_font(path):
        if fonts[path] is None:
            raise RuntimeError("broken font")
        return fonts[path]
    monkeypatch.setattr(fm, "findSystemFonts", lambda *a, **k: list(fonts))
    monkeypatch.setattr(fm, "get_font", get_font)


def test_get_french_fonts_filters_incomplete_fonts(monkeypatch):
    mock_fonts(monkeypatch, {
        "good.ttf": FakeFont("Good", disturb.REQUIRED_CHARS),
        "good_bold.ttf": FakeFont("Good", disturb.REQUIRED_CHARS),
        "no_accent.ttf": FakeFont("NoAccent", disturb.REQUIRED_CHARS - {"é"}),
        "broken.ttf": None,
    })
    assert disturb.get_french_fonts() == ("Good",)


def test_get_french_fonts_raises_without_usable_font(monkeypatch):
    mock_fonts(monkeypatch, {"no_accent.ttf": FakeFont("NoAccent", "abc")})
    with pytest.raises(RuntimeError):
        disturb.get_french_fonts()


def test_style_transform_picks_a_french_font(monkeypatch):
    mock_fonts(monkeypatch, {"good.ttf": FakeFont("Good", disturb.REQUIRED_CHARS)})
    monkeypatch.setattr(disturb.random, "random", lambda: 0.59)
    style = line.Style(fontname="Original")
    assert disturb.style_transform(style).fontname == "Good"
    assert style.fontname == "Original"


def test_baseline_box_follows_small_image_transforms(monkeypatch):
    points = [[0, 0], [80, 0], [80, 40], [0, 40]]
    image = Image.new("RGBA", (100, 50))
    monkeypatch.setattr(disturb.random, "random", lambda: 0.0)
    monkeypatch.setattr(disturb.random, "gauss", lambda mu, sigma: 0.5)
    event = FrameToBoxEvent(
        Event=SimpleNamespace(text="Oui"),
        Boxes=Box(*[p.copy() for p in points]), baseline_Boxes=Box(*[p.copy() for p in points]),
    )
    out = disturb.disturb_eventWithPil(
        eventWithPil(image=image, events=[event]), p_pixelize=0, p_change_rez=1, p_double_border=1
    ).events[0]
    assert out.Boxes.full_box != points
    assert out.baseline_Boxes.full_box == out.Boxes.full_box
