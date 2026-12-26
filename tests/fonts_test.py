from collections import Counter
from datetime import timedelta

import matplotlib.font_manager as fm
import numpy as np
import pytest
from ass import line

from PaddleOCRAnimation.dataset.utilis import fonts
from PaddleOCRAnimation.video.sub.DocumentPlus import DocumentPlus
from PaddleOCRAnimation.video.sub.RendererClean import Context


@pytest.fixture
def fake_fonts(monkeypatch, tmp_path):
    """Replace the fonts of the repository by fake ones, given as {'group/file.ttf': FakeFont or None}."""
    def install(files: dict):
        for name in files:
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).touch()

        def get_font(path):
            font = files[fonts.Path(path).relative_to(tmp_path).as_posix()]
            if font is None:
                raise RuntimeError("broken font")
            return font
        monkeypatch.setattr(fonts, "FONTS_DIR", tmp_path)
        monkeypatch.setattr(fm, "get_font", get_font)
        fonts.get_fonts.cache_clear()
    yield install
    fonts.get_fonts.cache_clear()


class FakeFont:
    def __init__(self, family_name: str, chars=fonts.REQUIRED_CHARS, placeholders=""):
        self.family_name = family_name
        self.chars = chars
        self.placeholders = placeholders

    def get_charmap(self):
        return {ord(c): i for i, c in enumerate(self.chars)}

    def load_char(self, code):
        self.loaded = 0 if chr(code) in self.placeholders else code

    def get_path(self):
        return np.array([[self.loaded, 0.0]]), np.array([1], dtype=np.uint8)


def test_all_the_fonts_of_the_repository_are_usable():
    groups = fonts.get_fonts()
    assert groups.keys() == fonts.FONT_GROUP_WEIGHTS.keys()
    files = [path for families in groups.values() for paths in families.values() for path in paths]
    assert sorted(files) == sorted(p for p in fonts.FONTS_DIR.glob("*/*") if p.suffix in (".ttf", ".otf"))
    families = [family for families in groups.values() for family in families]
    assert len(families) == len(set(families))


def test_get_fonts_skips_the_unusable_files(fake_fonts):
    fake_fonts({
        "standard/good.ttf": FakeFont("Good"),
        "standard/good_bold.otf": FakeFont("Good"),
        "standard/no_accent.ttf": FakeFont("NoAccent", fonts.REQUIRED_CHARS - {"é"}),
        "standard/broken.ttf": None,
        "decorative/dummy.ttf": FakeFont("Dummy", placeholders="éèà"),
        "licenses/OFL.txt": None,
    })
    assert {g: {f: [p.name for p in ps] for f, ps in fs.items()} for g, fs in fonts.get_fonts().items()} == {
        "standard": {"Good": ["good.ttf", "good_bold.otf"]}
    }


def test_a_font_without_euro_is_usable(fake_fonts):
    assert "€" not in fonts.REQUIRED_CHARS
    fake_fonts({"standard/no_euro.ttf": FakeFont("NoEuro", fonts.REQUIRED_CHARS - {"€"})})
    assert list(fonts.get_fonts()["standard"]) == ["NoEuro"]


def test_pick_font_follows_the_group_weights():
    fonts.random.seed(0)
    group_of = {family: group for group, families in fonts.get_fonts().items() for family in families}
    drawn = Counter(group_of[fonts.pick_font()] for _ in range(20000))
    for group, weight in fonts.FONT_GROUP_WEIGHTS.items():
        assert drawn[group] / 20000 == pytest.approx(weight, abs=0.01)
    assert {group_of[fonts.pick_font({"stylized": 1, "decorative": 0})] for _ in range(200)} == {"stylized"}


@pytest.mark.parametrize("weights", [{"unknown": 1}, {"standard": 0}, {"standard": 1, "stylized": -1}, {}])
def test_check_font_group_weights_refuses(weights):
    with pytest.raises(ValueError):
        fonts.check_font_group_weights(weights)


def test_libass_uses_the_files_of_the_repository(capfd):
    """Each family and each of its bold/italic files is found by libass under the name that is drawn."""
    for families in fonts.get_fonts().values():
        for family, paths in families.items():
            document = DocumentPlus()
            document.styles.append(line.Style(name="Default", fontname=family))
            document.events.append(line.Dialogue(
                start=timedelta(0), end=timedelta(seconds=5), style="Default", text="Où ? {\\b1}Là{\\i1}Là{\\b0}Là"
            ))
            context = Context()
            for path in paths:
                context.add_font(path)
            renderer = context.make_renderer()
            renderer.set_fonts(fontconfig_config="\0")
            renderer.set_all_sizes((640, 480))
            track = context.make_track()
            track.populate(document)
            capfd.readouterr()
            assert len(list(renderer.render_frame(track, now=timedelta(seconds=1)))) > 0
            out = "".join(capfd.readouterr())
            chosen = {l.split("-> ")[1].split(",")[0] for l in out.splitlines() if f"fontselect: ({family}," in l}
            # a font of the system is written with its path, and a font given from memory with its name only
            assert len(chosen) == len(paths) and not any("/" in name for name in chosen), (family, chosen)
