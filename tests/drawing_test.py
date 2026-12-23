from datetime import timedelta

import pytest

from PaddleOCRAnimation.dataset.utilis.create_dataset_utilis import merge_duplicate_events
from PaddleOCRAnimation.video.sub.DocumentPlus import DocumentPlus
from PaddleOCRAnimation.video.sub.RendererClean import Context
from PaddleOCRAnimation.video.utilis import split_ass_drawing
from PaddleOCRAnimation.video.Video import Video

ASS = r"""[Script Info]
ScriptType: v4.00+
PlayResX: 640
PlayResY: 360

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,30,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
SHAPE = r"{\an7\pos(20,20)\p1}m 0 0 l 100 0 100 50 0 50"


@pytest.mark.parametrize("text, expected", [
    ("Bonjour", ("Bonjour", "")),
    (r"{\pos(1,2)\pbo3}Oui\Nnon", ("Oui non", "")),
    (r"{\clip(m 0 0 l 1 1)}Oui", ("Oui", "")),
    (r"{\an7\p1}m 0 0 l 1 1", ("", "m 0 0 l 1 1")),
    (r"{\p2}m 0 0{\p0}", ("", "m 0 0")),
    (r"{\p1}m 0 0{\p0}Oui", ("Oui", "m 0 0")),
])
def test_split_ass_drawing(text, expected):
    assert split_ass_drawing(text) == expected


def get_boxes(tmp_path, texts, size=None):
    path = tmp_path / "sub.ass"
    path.write_text(ASS + "".join(
        f"Dialogue: {i},0:00:00.00,0:00:05.00,Default,,0,0,0,,{text}\n" for i, text in enumerate(texts)
    ), encoding="utf-8")
    vid = Video(path="fake.mkv", taille=(640, 360), duree=5, sous_titres=[])
    vid.docs[0] = DocumentPlus.parse_file_plus(path)
    ctx = Context()
    renderer = ctx.make_renderer()
    renderer.set_fonts(fontconfig_config="\0")
    renderer.set_all_sizes((640, 360))
    return vid.get_subtitle_boxes(
        timestamp=timedelta(seconds=1), renderer=renderer, context=ctx, piste=0, SIZE=size, padding=0.1
    )


def test_drawing_is_rendered_but_not_labelled(tmp_path):
    drawing, text = get_boxes(tmp_path, [SHAPE, "Bonjour"])
    assert drawing.events == []
    assert drawing.image.getbbox() is not None
    assert [e.Event.text for e in text.events] == ["Bonjour"]


def test_drawing_has_no_small_image(tmp_path):
    events = get_boxes(tmp_path, [SHAPE, "Bonjour"], size=(0, 0))
    assert [[e.Event.text for e in event.events] for event in events] == [["Bonjour"]]


def test_offscreen_drawing_is_ignored(tmp_path):
    events = get_boxes(tmp_path, [SHAPE.replace("20,20", "5000,5000"), "Bonjour"])
    assert [[e.Event.text for e in event.events] for event in events] == [["Bonjour"]]


def test_drawings_are_not_merged(tmp_path):
    events = get_boxes(tmp_path, [SHAPE, "Bonjour", SHAPE])
    assert len(merge_duplicate_events(events)) == 3


def test_text_mixed_with_drawing_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mixes text and drawing"):
        get_boxes(tmp_path, [r"{\p1}m 0 0 l 100 0 100 50{\p0}Bonjour"])
