"""Font, weight and slant of a subtitle line, once its override tags are applied."""
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable

from ass.line import Style

# Values that libass uses to choose a font
NORMAL_WEIGHT, BOLD_WEIGHT = 400, 700
NORMAL_SLANT, ITALIC_SLANT = 0, 100
# `\b600` is a "semi-bold", already closer to the bold than to the normal weight
MIN_BOLD_WEIGHT = 600

# `\fn`, `\i`, `\b` and `\r` with their value, but not `\iclip`, `\blur`, `\bord` nor `\be`
STYLE_TAG = re.compile(r"\\(fn|i(?!clip)|b(?!lur|ord|e)|r)([^\\}]*)")


@dataclass(frozen=True)
class LineStyle:
    """Look of a text line.

    Attributes:
        font (str | None): Font family, None if unknown.
        weight (int): From 100 (thin) to 900 (black).
        slant (int): 0 for a normal text, 100 for an italic one.
    """
    font: str | None
    weight: int = NORMAL_WEIGHT
    slant: int = NORMAL_SLANT

    @classmethod
    def from_ass(cls, style: Style) -> "LineStyle":
        """Return the look given by a style of an ASS document."""
        return cls(
            font=style.fontname.strip().removeprefix("@"),  # "@" only asks for a vertical text
            weight=BOLD_WEIGHT if style.bold else NORMAL_WEIGHT,
            slant=ITALIC_SLANT if style.italic else NORMAL_SLANT,
        )

    def to_label(self) -> dict[str, str | bool]:
        """Return the fields to add to a dataset label. `italic` and `bold` are only written when true."""
        label: dict[str, str | bool] = {}
        if self.font is not None:
            label["font"] = self.font
        if self.slant > NORMAL_SLANT:
            label["italic"] = True
        if self.weight >= MIN_BOLD_WEIGHT:
            label["bold"] = True
        return label


def _apply_tag(current: LineStyle, tag: str, value: str, base: LineStyle) -> LineStyle:
    """Return a look changed by a `\\fn`, `\\i` or `\\b` tag.

    Args:
        current (LineStyle): Look before the tag.
        tag (str): Name of the tag, without its backslash.
        value (str): Value of the tag.
        base (LineStyle): Look that a tag without a valid value goes back to.
    """
    if tag == "fn":
        return replace(current, font=base.font if value in ("", "0") else value.removeprefix("@"))
    digits = re.match(r"\d+", value)
    number = int(digits[0]) if digits else None
    if tag == "i":
        return replace(current, slant={0: NORMAL_SLANT, 1: ITALIC_SLANT}.get(number, base.slant))
    if number is not None and number >= 100:
        return replace(current, weight=number)
    return replace(current, weight={0: NORMAL_WEIGHT, 1: BOLD_WEIGHT}.get(number, base.weight))


def get_line_style(text: str, style: Style, styles: Iterable[Style]) -> LineStyle:
    """Return the look of most letters of a text, with the same rules as libass.

    Args:
        text (str): Text of an ASS event, with its override tags.
        style (Style): Style of the event.
        styles (Iterable[Style]): Styles of the rendered document, that a `\\r` tag can use.

    Returns:
        LineStyle: The look requested by the document. libass may draw another font, see
            `RendererClean.Context.get_drawn_font`.
    """
    event_style = LineStyle.from_ass(style)
    named_styles = {named.name: LineStyle.from_ass(named) for named in styles}

    base = current = event_style
    letters: Counter[LineStyle] = Counter()
    for part in re.split(r"(\{[^}]*\})", text):
        if not (part.startswith("{") and part.endswith("}")):
            letters[current] += len(re.sub(r"\\h|\s", "", part))
            continue
        for tag, value in STYLE_TAG.findall(part):
            value = value.strip()
            if tag == "r":
                base = current = named_styles.get(value, event_style)
            else:
                current = _apply_tag(current, tag, value, base)
    return max(letters, key=letters.__getitem__)
