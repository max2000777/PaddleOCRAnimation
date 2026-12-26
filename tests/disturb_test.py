from types import SimpleNamespace

from ass import line
from PIL import Image

from PaddleOCRAnimation.dataset.utilis import disturb
from PaddleOCRAnimation.dataset.utilis.fonts import get_fonts
from PaddleOCRAnimation.video.classes import FrameToBoxEvent, eventWithPil
from PaddleOCRAnimation.video.sub.box import Box


def test_style_transform_picks_a_font_of_the_wanted_group(monkeypatch):
    monkeypatch.setattr(disturb.random, "random", lambda: 0.59)
    style = line.Style(fontname="Original")
    new_style = disturb.style_transform(style, font_group_weights={"decorative": 1})
    assert new_style.fontname in get_fonts()["decorative"]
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
