import json
from datetime import timedelta

import pytest
from ass import line

from PaddleOCRAnimation.dataset.utilis.fonts import get_font_files, get_fonts
from PaddleOCRAnimation.video.classes import FrameToBoxEvent, dataset_image
from PaddleOCRAnimation.video.sub.box import Box
from PaddleOCRAnimation.video.sub.DocumentPlus import DocumentPlus, split_dialogue
from PaddleOCRAnimation.video.sub.line_style import LineStyle, get_line_style
from PaddleOCRAnimation.video.sub.RendererClean import Context
from PaddleOCRAnimation.video.Video import Video

NORMAL = LineStyle("Arial")
ITALIC = LineStyle("Arial", slant=100)
BOLD = LineStyle("Arial", weight=700)
SIGN = LineStyle("Verdana", weight=700, slant=100)

STYLES = [
    line.Style(name="Default", fontname="Arial"),
    line.Style(name="Italic", fontname="Arial", italic=True),
    line.Style(name="Sign", fontname="Verdana", bold=True, italic=True),
]


@pytest.mark.parametrize("style, text, expected", [
    ("Default", "Oui", NORMAL),
    ("Italic", "Oui", ITALIC),
    ("Default", r"{\i1}Oui", ITALIC),
    ("Italic", r"{\i0}Oui", NORMAL),
    ("Italic", r"{\i0}{\i}Oui", ITALIC),
    ("Default", r"{\b1}Oui", BOLD),
    ("Default", r"{\b600\an8}Oui", LineStyle("Arial", weight=600)),
    ("Default", r"{\fnComic Sans MS\i1}Oui", LineStyle("Comic Sans MS", slant=100)),
    ("Default", r"{\fn@Verdana}Oui{\fn}", LineStyle("Verdana")),
    # these tags only start like the ones of the style
    ("Default", r"{\iclip(1,1,2,2)\blur1\bord1\be1\fs1\frz1}Oui", NORMAL),
    # a reset, and what the next tags without a value go back to
    ("Default", r"{\i1\b1\r}Oui", NORMAL),
    ("Default", r"{\rSign}Oui", SIGN),
    ("Default", r"{\rSign\i0\i}Oui", SIGN),
    ("Default", r"{\rAbsent}Oui", NORMAL),
    # the look of most letters, spaces excluded
    ("Default", r"Il a dit {\i1}oui", NORMAL),
    ("Default", r"Il {\i1}a dit oui", ITALIC),
    ("Default", r"Oui{\i1}\h \h   \h", NORMAL),
    ("Default", "", NORMAL),
])
def test_get_line_style(style, text, expected):
    event_style = next(s for s in STYLES if s.name == style)
    assert get_line_style(text, event_style, STYLES) == expected


def test_split_lines_keep_the_previous_tags():
    lines = split_dialogue(line.Dialogue(text=r"{\i1}Un\Ndeux{\b1}\n{\i0}trois"))
    assert [event.text for event in lines] == [r"{\i1}Un", r"{\i1}deux{\b1}", r"{\i1}{\b1}{\i0}trois"]


@pytest.mark.parametrize("style, expected", [
    (None, {}),
    (NORMAL, {"font": "Arial"}),
    (SIGN, {"font": "Verdana", "italic": True, "bold": True}),
    (LineStyle(None, slant=100), {"italic": True}),
])
def test_style_is_written_in_the_label(tmp_path, style, expected):
    corners = [[0, 0], [9, 0], [9, 9], [0, 9]]
    event = FrameToBoxEvent(Event=line.Dialogue(text=r"{\i1}Oui"), Boxes=Box(*corners), style=style)
    path = tmp_path / "labels.txt"
    dataset_image(image_path=str(tmp_path / "image.png"), event_list=[event]).to_text(path)
    (label,) = json.loads(path.read_text(encoding="utf-8").split("\t")[1])
    assert label == {"transcription": "Oui", "points": corners, **expected}


def render_styles(*texts: str, fontname: str = "Arial", fonts: tuple[str, ...] = ()) -> list[LineStyle]:
    """Render some events at the same time and return the style of all their lines."""
    document = DocumentPlus()
    document.styles.append(line.Style(name="Default", fontname=fontname))
    for text in texts:
        document.events.append(line.Dialogue(start=timedelta(0), end=timedelta(seconds=5), style="Default", text=text))
    video = Video(path="fake.mkv", taille=(640, 480), duree=5, sous_titres=[])
    video.docs[0] = document
    context = Context()
    for font in fonts:
        for path in get_font_files(font):
            context.add_font(path)
    renderer = context.make_renderer()
    renderer.set_fonts(fontconfig_config="\0")
    renderer.set_all_sizes((640, 480))
    events = video.get_subtitle_boxes(timestamp=1, renderer=renderer, context=context, piste=0, padding=0.1)
    return [text_line.style for event in events for text_line in event.events]


def test_every_font_of_the_repository_is_recognized():
    for families in get_fonts().values():
        for family in families:
            assert render_styles("Oui", fontname=family, fonts=(family,)) == [LineStyle(family)]


def test_missing_font_is_replaced_by_the_drawn_one():
    (style,) = render_styles("Oui", fontname="Police Absente")
    assert style.font not in (None, "Police Absente")


def test_font_is_known_for_each_event_and_line():
    first, second = [next(iter(families)) for families in list(get_fonts().values())[:2]]
    # libass announces a font once: the second event uses the one of the first
    styles = render_styles(
        r"{\i1}Un\Ndeux", rf"{{\an8\i1}}Trois{{\i0\fn{second}}}\Nquatre", fontname=first, fonts=(first, second)
    )
    assert styles == [LineStyle(first, slant=100)] * 3 + [LineStyle(second)]


def test_fonts_of_a_directory_are_recognized(tmp_path):
    family = next(iter(get_fonts()["decorative"]))
    (tmp_path / "cover.jpg").write_bytes(b"not a font")
    for path in get_font_files(family):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    document = DocumentPlus()
    document.styles.append(line.Style(name="Default", fontname=family))
    document.events.append(line.Dialogue(start=timedelta(0), end=timedelta(seconds=5), style="Default", text="Oui"))
    context = Context()
    context.fonts_dir = str(tmp_path).encode()
    renderer = context.make_renderer()
    renderer.set_fonts(fontconfig_config="\0")
    renderer.set_all_sizes((640, 480))
    track = context.make_track()
    track.populate(document)
    renderer.render_frame(track, timedelta(seconds=1))
    assert context.get_drawn_font(family, 400, 0) == family
    assert context.get_drawn_font("Jamais demandée", 400, 0) is None


@pytest.mark.parametrize("name, expected", [("*Sign", SIGN), ("**Sign", SIGN), ("Sign", SIGN), ("*Default", NORMAL)])
def test_star_before_a_style_name_is_ignored(tmp_path, name, expected):
    document = DocumentPlus()
    document.styles.extend(STYLES)
    document.events.append(line.Dialogue(end=timedelta(seconds=5), style=name, text="Oui"))
    path = tmp_path / "track.ass"
    with open(path, "w", encoding="utf_8_sig") as f:
        document.dump_file(f)
    assert f",{name}," in path.read_text(encoding="utf_8_sig")

    document = DocumentPlus.parse_file_plus(path)
    (event,) = document.events
    assert get_line_style(event.text, document.get_event_style(event), document.styles) == expected
