from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from PaddleOCRAnimation.dataset.utilis import events_to_dataset
from PaddleOCRAnimation.dataset.utilis.color_isolation import isolate_event, isolate_text_color
from PaddleOCRAnimation.dataset.utilis.events_to_dataset import small_images_to_dataset
from PaddleOCRAnimation.video.classes import FrameToBoxEvent, eventWithPil, eventWithPilList
from PaddleOCRAnimation.video.sub.box import Box

YELLOW, WHITE, BLACK = (250, 255, 26, 255), (255, 255, 255, 255), (0, 0, 0, 255)


def make_event(*words, size=(400, 100), font_size=30, outline=3) -> eventWithPil:
    """Outlined words, given as (text, position, color), with a box 2 px around each one."""
    image = Image.new('RGBA', size)
    draw = ImageDraw.Draw(image)
    draw.fontmode = '1'  # no anti-aliasing, as on a DVD
    font = ImageFont.load_default(font_size)
    lines = []
    for text, position, color in words:
        draw.text(position, text, font=font, fill=color, stroke_width=outline, stroke_fill=BLACK)
        x0, y0, x1, y1 = (int(value) for value in draw.textbbox(position, text, font=font, stroke_width=outline))
        x0, y0, x1, y1 = x0 - 2, y0 - 2, x1 + 2, y1 + 2
        lines.append(FrameToBoxEvent(
            Event=SimpleNamespace(text=text), Boxes=Box([x0, y0], [x1, y0], [x1, y1], [x0, y1]),
            baseline_Boxes=Box([x0, y0], [x1, y0], [x1, y1], [x0, y1]),
        ))
    return eventWithPil(image=image, events=lines)


def test_the_text_is_kept_even_with_a_bigger_outline():
    image = Image.new('RGBA', (30, 30))
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, 27, 27), fill=BLACK)
    draw.rectangle((10, 10, 19, 19), fill=YELLOW)
    kept = isolate_text_color(image)
    assert kept.sum() == 100
    assert kept[10:20, 10:20].all()


def test_transparent_pixels_are_not_text():
    image = Image.new('RGBA', (30, 30))
    assert not isolate_text_color(image).any()
    ImageDraw.Draw(image).rectangle((5, 5, 20, 20), fill=(255, 255, 255, 100))
    assert not isolate_text_color(image).any()
    assert isolate_event(eventWithPil(image=image, events=[])) is None


def test_isolated_image_has_the_layout_of_subtitle_edit():
    event = make_event(('Oui !', (50, 20), YELLOW))
    left, top, right, bottom = event.image.getbbox()
    isolated = isolate_event(event)
    pixels = np.asarray(isolated.image)
    # margins of the crop, then 10 px of black and 10 px of transparency
    assert isolated.image.size == (right - left + 9 + 40, bottom - top + 9 + 40)
    assert not pixels[:10].any() and not pixels[:, -10:].any()
    assert (pixels[10:20, 10:-10] == BLACK).all()
    assert (pixels[20:23, 20:-20] == WHITE).all()
    assert set(np.unique(pixels[20:-20, 20:-20, :3])) == {0, 255}


def test_boxes_follow_the_text():
    event = make_event(('Oui !', (50, 20), YELLOW))
    x0, y0, x1, y1 = event.events[0].Boxes.get_bounding_box()
    left, top, _, _ = event.image.getbbox()
    line = isolate_event(event).events[0]
    dx, dy = 23 - left, 23 - top
    assert line.Boxes.get_bounding_box() == (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
    assert line.baseline_Boxes.full_box == line.Boxes.full_box


@pytest.mark.parametrize('second_color, is_isolated', [(YELLOW, True), (WHITE, False)])
def test_text_of_another_color_is_never_lost(second_color, is_isolated):
    event = make_event(('Un panneau', (10, 5), YELLOW), ('Oui.', (10, 50), second_color))
    before = event.image.copy()
    boxes = [line.Boxes.full_box for line in event.events]
    assert (isolate_event(event) is not None) is is_isolated
    if not is_isolated:
        assert event.image == before
        assert [line.Boxes.full_box for line in event.events] == boxes


def test_isolated_small_images(tmp_path):
    full_size = {'size': (720, 480)}
    events = eventWithPilList([
        make_event(('Oui !', (300, 420), WHITE), **full_size),
        make_event(('Jaune', (300, 370), YELLOW), ('Blanc', (300, 420), WHITE), **full_size),
    ])
    small_images_to_dataset(
        events, str(tmp_path), vid_name='vid', sub_id=0, timestamp=1.0, p=1, language='fre', p_isolated_colors=1
    )
    # the second one would lose a line
    assert sorted(path.name for path in tmp_path.iterdir()) == ['vid_s0_fre_t1.0_e0_iso.png', 'vid_s0_fre_t1.0_e1.png']
    assert events[0].image.size == (720, 480)


@pytest.mark.parametrize('font_size, expected', [(60, 0.5), (30, None)])
def test_isolated_text_has_the_size_of_a_dvd(monkeypatch, font_size, expected):
    monkeypatch.setattr(events_to_dataset, 'DVD_HEIGHTS', (540,))
    event = make_event(('Oui !', (700, 900), WHITE), size=(1920, 1080), font_size=font_size)
    _, top, _, bottom = event.events[0].Boxes.get_bounding_box()
    _, new_top, _, new_bottom = events_to_dataset.isolated_small_image(event).events[0].Boxes.get_bounding_box()
    height = (bottom - top) * expected if expected else events_to_dataset.MIN_ISOLATED_LINE_HEIGHT
    assert new_bottom - new_top == pytest.approx(height, abs=1)
