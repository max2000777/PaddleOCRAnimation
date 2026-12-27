"""Fonts really drawn by libass, which replaces a missing font without any error."""
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from matplotlib.ft2font import FT2Font

# Message of libass when it opens a font: "(requested family, weight, slant) -> file, face index, PostScript name".
# A font given from memory has no file: its PostScript name is written instead.
FONT_SELECTION = re.compile(
    r"fontselect: \((?P<family>.*), (?P<weight>\d+), (?P<slant>\d+)\) -> (?P<file>.*), \d+, (?P<name>.*)"
)


@lru_cache(maxsize=None)
def read_font_families(path: Path) -> dict[str, str]:
    """Read the family of each font of a file, a `.ttc` file has several ones.

    Returns:
        dict[str, str]: Family by PostScript name. Empty if the file is not a readable font, as the
            attachments of a video can be anything.
    """
    try:
        fonts = [FT2Font(path)]
        fonts += [FT2Font(path, face_index=i) for i in range(1, fonts[0].num_faces)]
    except (OSError, RuntimeError):
        return {}
    return {font.postscript_name: font.family_name for font in fonts}


class DrawnFonts:
    """Remember which font libass chose for each requested one, from its messages.

    libass only writes a message the first time a renderer needs a font, so the choices are kept.
    """

    def __init__(self) -> None:
        self._selected: dict[tuple[str, int, int], tuple[Path, str]] = {}

    def read_message(self, message: str) -> None:
        """Keep the choice described by a message of libass. The other messages are ignored."""
        selection = FONT_SELECTION.fullmatch(message)
        if selection is None:
            return
        request = selection["family"], int(selection["weight"]), int(selection["slant"])
        # The next choices for the same request only draw the characters missing from the first font
        self._selected.setdefault(request, (Path(selection["file"]), selection["name"]))

    def get_family(self, family: str, weight: int, slant: int, memory_fonts: Iterable[Path]) -> str | None:
        """Return the family of the font drawn for a requested one.

        Args:
            family (str): Requested family, as written in the style or in a `\\fn` tag.
            weight (int): Requested weight, 400 for a normal text and 700 for a bold one.
            slant (int): Requested slant, 0 for a normal text and 100 for an italic one.
            memory_fonts (Iterable[Path]): Files of the fonts that libass has in memory.

        Returns:
            str | None: The family, or the PostScript name if no file gives it. None if libass did
                not draw any text with this request.
        """
        if (family, weight, slant) not in self._selected:
            return None
        file, name = self._selected[family, weight, slant]
        for path in [file] if file.is_file() else memory_fonts:
            families = read_font_families(path)
            if name in families:
                return families[name]
        return name
