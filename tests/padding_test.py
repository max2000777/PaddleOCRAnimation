import random

import numpy as np
import pytest
from ass import line
from PIL import Image

from PaddleOCRAnimation.dataset.utilis.color_isolation import isolate_event
from PaddleOCRAnimation.video.Video import padded_box_from_xyxy
from PaddleOCRAnimation.video.classes import FrameToBoxEvent, eventWithPil
from PaddleOCRAnimation.video.sub.box import Box, padding_to_pixels
from PaddleOCRAnimation.video.sub.vobsub2png import crop_and_add_border

TEXT = (200, 300, 400, 330)  # 30 px high
PADDING = (0.1, 0.1, 0.3, 0.1)


def vobsub_event() -> eventWithPil:
    """Return a DVD-sized image with a white rectangle as text, and its boxes. The baseline is slanted."""
    image = np.zeros((576, 720, 4), dtype=np.uint8)
    image[TEXT[1]:TEXT[3], TEXT[0]:TEXT[2]] = 255
    box = padded_box_from_xyxy(TEXT, (720, 576), PADDING)
    left, top, right, bottom = box.get_bounding_box()
    baseline = Box([left, top], [right, top], [right, bottom - 5], [left, bottom])
    return eventWithPil(
        image=Image.fromarray(image), events=[FrameToBoxEvent(line.Dialogue(text='a'), box, baseline)]
    )


def assert_full_padding(event: eventWithPil, text_color: tuple[int, int, int]) -> None:
    """Check that the box has its whole padding (9 px on the right, 3 px elsewhere) around the text."""
    left, top, right, bottom = event.events[0].Boxes.get_bounding_box()
    assert (right - left, bottom - top) == (200 + 3 + 9, 30 + 3 + 3)
    # only one pixel after the text, because a border further away can have the same color
    row = [event.image.getpixel((x, top + 10))[:3] == text_color for x in range(left, left + 204)]
    assert row == [False] * 3 + [True] * 200 + [False]


@pytest.mark.parametrize('padding, expected', [
    (0.1, (3, 3, 3, 3)),
    (PADDING, (3, 3, 9, 3)),
    ((1, 2, 3, 4), (1, 2, 3, 4)),
    ((1, 1, 1, 1), (1, 1, 1, 1)),
])
def test_padding_to_pixels(padding, expected):
    assert padding_to_pixels(padding, line_height=30) == expected


@pytest.mark.parametrize('padding', [1.5, -0.1, 3, (0.1, 0.1), (0, 0.1, 0.3, 0.1), (0.1, 0.1, 1.3, 0.1), None])
def test_padding_to_pixels_refuses_other_formats(padding):
    with pytest.raises(ValueError):
        padding_to_pixels(padding, line_height=30)


@pytest.mark.parametrize('width', [20, 1000])
def test_ratios_do_not_depend_on_the_width(width):
    box = padded_box_from_xyxy((100, 100, 100 + width, 130), (2000, 500), PADDING)
    assert box.get_bounding_box() == (97, 97, 100 + width + 9, 133)


def test_padding_stays_inside_the_image():
    assert padded_box_from_xyxy((1, 1, 98, 31), (100, 32), PADDING).get_bounding_box() == (0, 0, 100, 32)


@pytest.mark.parametrize('p_crop', [0, 1])
def test_padding_goes_over_the_border(p_crop):
    for seed in range(20):  # the crop is random
        random.seed(seed)
        event = vobsub_event()
        crop_and_add_border(event, p_crop=p_crop, p_border=1)
        assert_full_padding(event, text_color=(255, 255, 255))


def test_box_is_cut_by_the_image_without_border(monkeypatch):
    monkeypatch.setattr(random, 'choices', lambda *args, **kwargs: [2])  # crop 2 px around the text
    event = vobsub_event()
    crop_and_add_border(event, p_crop=1, p_border=0)
    assert event.image.size == (204, 34)
    assert event.events[0].Boxes.get_bounding_box() == (0, 0, 204, 34)


def test_padding_goes_over_the_border_of_isolated_colors():
    assert_full_padding(isolate_event(vobsub_event()), text_color=(0, 0, 0))


def test_crop_keeps_the_slanted_baseline():
    random.seed(0)
    event = vobsub_event()
    crop_and_add_border(event, p_crop=1, p_border=1)
    _, _, bottom_right, bottom_left = event.events[0].baseline_Boxes.full_box
    assert bottom_left[1] - bottom_right[1] == 5
