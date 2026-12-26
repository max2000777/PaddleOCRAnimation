import json
from types import SimpleNamespace

import pytest

from PaddleOCRAnimation.dataset.utilis import create_dataset_utilis
from PaddleOCRAnimation.video.classes import FrameToBoxEvent, dataset_image
from PaddleOCRAnimation.video.sub.box import Box


def make_events(*texts):
    return [SimpleNamespace(text=text) for text in texts]


@pytest.mark.parametrize("texts, expected", [
    ([r"{\pos(1,2)\blur1}k", r"{\pos(3,2)\blur1}a"], True),
    (["mi", "rai", "Une vraie traduction"], True),
    (["Oui."], False),
    ([r"{\blur3}Oh…", "Oh…"], False),
    (["Ah !", "Un panneau"], False),
    (["", r"{\k10}", "Ah"], False),
    ([r"{\p1}m 0 0 l 1 1", r"{\p1}m 0 0", "Ah"], False),
    ([], False),
])
def test_is_split_karaoke(texts, expected):
    assert create_dataset_utilis.is_split_karaoke(make_events(*texts)) is expected


def test_timing_to_dataset_skips_split_karaoke():
    events = make_events("k", "a")
    doc = SimpleNamespace(nb_event_dans_frame=lambda *a, **k: (len(events), events))
    # no frame_reader: the frame must be skipped before reading the video
    vid = SimpleNamespace(path="fake.mkv", docs={0: doc})
    assert create_dataset_utilis.timing_to_dataset(
        timing_sec=1.0, vid=vid, frame_reader=None, selected_sub_id=0, no_text_image_save_path="", image_save_path="",
        test_image_save_path="", test_no_text_image_save_path="", dataset_path=""
    ) == []


def test_short_styled_text_keeps_its_label(tmp_path):
    event = FrameToBoxEvent(
        Event=SimpleNamespace(text=r"{\pos(100,200)\blur1}Ok"), Boxes=Box([0, 0], [9, 0], [9, 9], [0, 9])
    )
    path = tmp_path / "det.txt"
    dataset_image(image_path=str(tmp_path / "a.png"), event_list=[event]).to_paddleOCR(path)
    labels = json.loads(path.read_text(encoding="utf-8").split("\t")[1])
    assert [label["transcription"] for label in labels] == ["Ok"]
