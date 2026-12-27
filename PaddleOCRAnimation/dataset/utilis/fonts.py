"""Fonts of the repository, used to replace the font of some subtitles."""
import logging
import random
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import matplotlib.font_manager as fm
from matplotlib.ft2font import FT2Font

logger = logging.getLogger(__name__)

# One directory per group. To add a font, drop its files in the right group.
FONTS_DIR = Path(__file__).resolve().parents[2] / 'libs' / 'fonts'

# Chance of each group when a font is drawn. Inside a group, all the families have the same chance.
FONT_GROUP_WEIGHTS = {'standard': 0.76, 'stylized': 0.17, 'monospace': 0.04, 'decorative': 0.03}

# A font file must be able to draw all of these to be used
# "€" is left out on purpose: many display fonts lack it, and libass draws it with a fallback font
REQUIRED_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "àâçéèêëîïôöùûüœæÀÂÇÉÈÊËÎÏÔÖÙÛÜŒÆ"
    ".,;:!?…'’\"«»“”-–—()% "
)


def has_placeholder_glyphs(font: FT2Font) -> bool:
    """Tell if a font draws several lowercase letters of REQUIRED_CHARS the same way.

    Some display fonts declare the accented letters but draw one dummy glyph for all of them,
    which would give images that do not match their label.
    """
    outlines = set()
    letters = [c for c in REQUIRED_CHARS if c.islower()]
    for letter in letters:
        font.load_char(ord(letter))
        vertices, codes = font.get_path()
        outlines.add((vertices.tobytes(), codes.tobytes()))
    return len(outlines) < len(letters)


@lru_cache(maxsize=1)
def get_fonts() -> dict[str, dict[str, tuple[Path, ...]]]:
    """Return the font files of the repository, by group then by family.

    The files that can't draw all the REQUIRED_CHARS are skipped with a warning: libass would
    silently replace the missing glyphs with another font. The result is cached: restart Python
    after adding a font.
    """
    required = {ord(c) for c in REQUIRED_CHARS}
    groups: dict[str, dict[str, tuple[Path, ...]]] = {}
    for path in sorted(FONTS_DIR.glob('*/*')):
        if path.suffix.lower() not in ('.ttf', '.otf'):
            continue
        try:
            font = fm.get_font(str(path))
            usable = required <= font.get_charmap().keys() and not has_placeholder_glyphs(font)
        except Exception as e:
            logger.warning(f'{path} : unreadable font, skipped ({e})')
            continue
        if not usable:
            logger.warning(f'{path} : this font lacks some French characters, skipped')
            continue
        families = groups.setdefault(path.parent.name, {})
        families[font.family_name] = families.get(font.family_name, ()) + (path,)
    return groups


def get_font_files(family: str) -> tuple[Path, ...]:
    """Return the files of a font family of the repository, empty if it is not there."""
    return next((families[family] for families in get_fonts().values() if family in families), ())


def check_font_group_weights(weights: Mapping[str, float]) -> None:
    """Raise a ValueError if the weights of the font groups are not usable."""
    unknown = weights.keys() - get_fonts().keys()
    if unknown:
        raise ValueError(f'No usable font in the groups {sorted(unknown)}, the groups are {sorted(get_fonts())}')
    if any(weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError(f'The weights should be positive, with at least one above 0, here {dict(weights)}')


def pick_font(group_weights: Mapping[str, float] | None = None) -> str:
    """Draw a font family of the repository: first a group, then a family of this group.

    Args:
        group_weights (Mapping[str, float] | None, optional): Relative chance of each group. A missing
            group is never drawn. Defaults to None (FONT_GROUP_WEIGHTS).
    """
    weights = group_weights or FONT_GROUP_WEIGHTS
    group, = random.choices(list(weights), weights=list(weights.values()))
    return random.choice(list(get_fonts()[group]))
