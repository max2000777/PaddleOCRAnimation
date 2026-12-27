"""Images of single subtitle lines, drawn with chosen fonts over frames without text.

These are the steps of `font_crops.create_font_crops`: read the texts of the extracted tracks, choose
the backgrounds, then draw one line on each of them.
"""

import logging
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from ass import line
from PIL import Image

from ...video.classes import dataset_image, eventWithPilList
from ...video.sub.box import Padding
from ...video.sub.DocumentPlus import DocumentPlus, split_dialogue
from ...video.sub.RendererClean import Context
from ...video.utilis import clean_label_text
from ...video.Video import Video, lineBreakError
from .create_dataset_utilis import find_dominant_style
from .disturb import add_random_noise, degrade_quality, disturb_text, style_transform
from .fonts import get_font_files
from .languages import image_stem, origin_from_image_name

logger = logging.getLogger(__name__)

# In pixels. The smaller images are mostly narrow strips, where a text would not have a realistic size
MIN_BACKGROUND_WIDTH = 600
MIN_BACKGROUND_HEIGHT = 480

# In pixels, kept around the text box. The recognition crops are cut up to 16 px outside of the box
BOX_SURROUNDINGS = 48

# Tags of the signs (placed by hand), of the karaokes and of the drawings
NOT_DIALOGUE_TAGS = re.compile(r'\\(?:pos|move|org|[kK]|p[1-9])')

# The line is drawn in the middle of its display time, when a fade is not too strong
DISPLAY_TIME = timedelta(seconds=4)
DRAWING_TIME = DISPLAY_TIME / 2


@dataclass(frozen=True)
class TextSource:
    """Line of a subtitle track.

    Attributes:
        text (str): Text of the line, without any tag.
        language (str): Language code of the track.
        document (DocumentPlus): Settings and style of the track. It is shared by all its lines.
    """
    text: str
    language: str
    document: DocumentPlus


@dataclass(frozen=True)
class FontLineTask:
    """Everything needed to draw a line in another process.

    Attributes:
        background (Path): Frame without text.
        source (TextSource): Line to draw.
        output_dir (Path): Folder of the created image.
        index (int): Number written in the name of the image, different for each one.
        seed (int): Seed of all the random draws.
        font_group_weights (Mapping[str, float]): See `fonts.pick_font`.
        padding (Padding): Space around the text box, see `padding_to_pixels`.
        max_text_length (int): Longest label accepted, in characters.
        replacements (Mapping[str, str]): Texts that will be replaced in the label, which can make
            it longer.
    """
    background: Path
    source: TextSource
    output_dir: Path
    index: int
    seed: int
    font_group_weights: Mapping[str, float]
    padding: Padding
    max_text_length: int
    replacements: Mapping[str, str]


def visible_text(text: str) -> str:
    """Return the label of the text of an ASS event."""
    return clean_label_text(re.sub(r'\{.*?\}', '', text))


def read_dialogue_lines(document: DocumentPlus) -> list[str]:
    """Return the dialogue lines of a track: those of its main style, without the signs and karaokes."""
    if not len(document.events):
        return []
    dominant_style = find_dominant_style(document)
    lines = []
    for event in document.events:
        if event.TYPE != 'Dialogue' or event.style != dominant_style or NOT_DIALOGUE_TAGS.search(event.text):
            continue
        lines += [visible_text(text_line.text) for text_line in split_dialogue(event)]
    return [text for text in lines if text]


def read_text_sources(
        subs_dir: Path, image_names: Iterable[str], max_text_length: int
    ) -> dict[str, list[TextSource]]:
    """Read the lines of the tracks used by a dataset. A text is only kept once per language.

    Args:
        subs_dir (Path): Folder of the tracks extracted by `create_ocr_dataset`.
        image_names (Iterable[str]): Images of the dataset. The language of a track is only written
            in their names.
        max_text_length (int): Longest text to keep, in characters.

    Returns:
        dict[str, list[TextSource]]: The lines of each language.
    """
    origins = {origin_from_image_name(name) for name in image_names} - {None}
    # see `choose_and_extract_sub` for the names of the files
    languages = {f'{origin.video}_{origin.sub_id}_': origin.language for origin in origins}

    sources: dict[str, dict[str, TextSource]] = defaultdict(dict)
    for path in sorted(path for path in subs_dir.rglob('*') if path.suffix in ('.ass', '.srt')):
        language = next((languages[start] for start in languages if path.name.startswith(start)), None)
        if language is None:
            logger.info(f'{path.name} : track not used by the dataset, ignored')
            continue
        document = DocumentPlus.parse_file_plus(path)
        lines = [text for text in read_dialogue_lines(document) if len(text) <= max_text_length]
        if not lines:
            continue
        try:
            style = document.get_event_style(line.Dialogue(style=find_dominant_style(document)))
        except ValueError as e:
            logger.warning(f'{path.name} : track ignored ({e})')
            continue
        template = DocumentPlus()
        template.info.set_data(document.info)
        template.styles.set_data([style])
        for text in lines:
            sources[language].setdefault(text, TextSource(text, language, template))
    return {language: list(texts.values()) for language, texts in sources.items()}


def group_backgrounds(paths: Iterable[Path]) -> dict[str, list[Path]]:
    """Group the frames that are big enough to receive a text by video.

    Args:
        paths (Iterable[Path]): Frames without text, created by `create_ocr_dataset`. The images
            with another name are ignored.
    """
    def is_big_enough(path: Path) -> bool:
        with Image.open(path) as image:
            return image.width >= MIN_BACKGROUND_WIDTH and image.height >= MIN_BACKGROUND_HEIGHT

    paths = list(paths)
    with ThreadPoolExecutor() as executor:
        big_enough = list(executor.map(is_big_enough, paths))

    videos = defaultdict(list)
    for path, usable in zip(paths, big_enough):
        origin = origin_from_image_name(path)
        if usable and origin:
            videos[origin.video].append(path)
    return dict(videos)


def draw_backgrounds(videos: Mapping[str, list[Path]], count: int, rng: random.Random) -> list[Path]:
    """Draw some frames: first a video, then one of its frames.

    All the videos have the same chance, whatever their number of frames. A frame is only drawn again
    once all the others were.

    Args:
        videos (Mapping[str, list[Path]]): Frames of each video.
        count (int): Number of frames to draw.
        rng (random.Random): Random generator.

    Raises:
        ValueError: If there is no frame at all.
    """
    if not any(videos.values()):
        raise ValueError(
            f'No image without text of at least {MIN_BACKGROUND_WIDTH}x{MIN_BACKGROUND_HEIGHT} px in the dataset'
        )
    drawn, remaining = [], []
    while len(drawn) < count:
        if not remaining:
            remaining = [rng.sample(paths, len(paths)) for paths in videos.values() if paths]
        paths = rng.choice(remaining)
        drawn.append(paths.pop())
        if not paths:
            remaining.remove(paths)
    return drawn


def draw_font_line(task: FontLineTask) -> dataset_image | None:
    """Draw a line on a frame and save the part of the image around it.

    The style of the track is modified as in the rest of the dataset, but the font is always replaced.

    Args:
        task (FontLineTask): What to draw.

    Returns:
        dataset_image | None: The saved image, with its single text line. None if the text can't be
            used: too long once modified, or cut in two lines by libass.
    """
    random.seed(task.seed)
    np.random.seed(task.seed % 2**32)

    language, template = task.source.language, task.source.document
    style = style_transform(template.styles[0], font_group_weights=task.font_group_weights, p_font=1)
    document = DocumentPlus()
    document.info.set_data(template.info)
    document.styles.set_data([style])
    document.events.set_data([
        line.Dialogue(start=timedelta(0), end=DISPLAY_TIME, style=style.name, text=task.source.text)
    ])
    disturb_text(document.events, timestamp=DRAWING_TIME, language=language)

    label = visible_text(document.events[0].text)
    for old, new in task.replacements.items():
        label = label.replace(old, new)
    if not 0 < len(label) <= task.max_text_length:
        return None

    with Image.open(task.background) as image:
        background = image.convert('RGBA')
    width, height = background.size

    context = Context()
    for path in get_font_files(style.fontname):
        context.add_font(path)
    renderer = context.make_renderer()
    renderer.set_fonts(fontconfig_config="\0")
    renderer.set_all_sizes(background.size)

    video = Video(path=str(task.background), taille=background.size, duree=0, sous_titres=[])
    video.docs[0] = document
    try:
        events = video.get_subtitle_boxes(
            timestamp=DRAWING_TIME, renderer=renderer, context=context, piste=0, padding=task.padding
        )
    except lineBreakError:
        return None
    if len(events) != 1 or len(events[0].events) != 1:
        return None
    event = events[0]
    font = event.events[0].style.font
    if font != style.fontname:
        logger.warning(f'{style.fontname} was replaced by {font} for "{label}", line ignored')
        return None

    left, top, right, bottom = event.get_bounding_box()
    left, top = max(0, left - BOX_SURROUNDINGS), max(0, top - BOX_SURROUNDINGS)
    right, bottom = min(width, right + BOX_SURROUNDINGS), min(height, bottom + BOX_SURROUNDINGS)
    event.add_padding((-left, -top, right - width, bottom - height))
    image = Image.alpha_composite(background.crop((left, top, right, bottom)), event.image)

    # The frame was already degraded, but not the text
    image, events = degrade_quality(add_random_noise(image), eventWithPilList([event]), resolution=height)

    origin = origin_from_image_name(task.background)
    stem = image_stem(origin.video, origin.sub_id, origin.timestamp, language)
    path = task.output_dir / f'{stem}_font{task.index}_{font}.png'
    image.convert('RGB').save(path)
    return dataset_image(image_path=str(path), event_list=events[0].events)
