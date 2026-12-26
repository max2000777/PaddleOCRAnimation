from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from PaddleOCRAnimation.dataset.utilis import events_to_dataset
from PaddleOCRAnimation.dataset.utilis.events_to_dataset import (
    MIN_TEXT_CONTRAST, crop_to_text, small_images_to_dataset, text_contrast
)
from PaddleOCRAnimation.video.classes import FrameToBoxEvent, eventWithPil, eventWithPilList
from PaddleOCRAnimation.video.sub.box import Box


def make_event(color, box=(100, 200, 180, 230)):
    """Full-size subtitle image, with 5 px between the ink and the box."""
    x0, y0, x1, y1 = box
    image = Image.new("RGBA", (400, 300))
    ImageDraw.Draw(image).rectangle((x0 + 5, y0 + 5, (x0 + x1) // 2, y1 - 6), fill=color)

    def new_box():
        return Box([x0, y0], [x1, y0], [x1, y1], [x0, y1])
    return eventWithPil(image=image, events=[
        FrameToBoxEvent(Event=SimpleNamespace(text="Oui"), Boxes=new_box(), baseline_Boxes=new_box())
    ])


def test_event_bounding_box():
    assert make_event((255, 255, 255, 255)).get_bounding_box() == (100, 200, 180, 230)


def test_crop_to_text_keeps_the_box_padding():
    event = make_event((255, 255, 255, 255))
    cropped = crop_to_text(event)
    assert cropped.image.size == (80, 30)
    assert cropped.events[0].Boxes.full_box == [[0, 0], [80, 0], [80, 30], [0, 30]]
    assert cropped.events[0].baseline_Boxes.full_box == cropped.events[0].Boxes.full_box
    assert cropped.image.getchannel("A").getbbox()[:2] == (5, 5)
    # the original is still used for the full frame
    assert event.image.size == (400, 300)
    assert event.events[0].Boxes.full_box[0] == [100, 200]


@pytest.mark.parametrize("color, readable", [
    ((255, 255, 255, 255), True),
    ((255, 255, 255, 30), True),  # PaddleOCR ignores the transparency
    ((0, 0, 0, 255), False),
    ((20, 20, 25, 255), False),
])
def test_text_contrast(color, readable):
    assert (text_contrast(make_event(color)) >= MIN_TEXT_CONTRAST) is readable


def test_small_images_skip_unreadable_text(tmp_path, monkeypatch):
    monkeypatch.setattr(events_to_dataset, "disturb_eventWithPil", lambda event, **kwargs: event)
    events = eventWithPilList([make_event((0, 0, 0, 255)), make_event((255, 255, 255, 255))])
    images = small_images_to_dataset(
        events, image_save_path=str(tmp_path), vid_name="vid", sub_id=0, timestamp=1.0, p=1, p_isolated_colors=0
    )
    assert [path.name for path in tmp_path.iterdir()] == ["vid_s0_t1.0_e1.png"]
    assert len(images) == 1
