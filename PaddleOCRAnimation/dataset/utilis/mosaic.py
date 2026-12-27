"""Mosaics of subtitle zones, laid out like the images VideOCR sends to its text detection pass.

VideOCR crops the subtitle zone of each video frame, shrinks it, then stitches many zones in one
grid. The constants below are the values of its source code (`CLI/videocr/video.py`).
"""

import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image
from tqdm.auto import tqdm

MAX_SIDE = 1500
MAX_COLUMNS = 3
MAX_ROWS = 10
SPACING = 10
JPEG_QUALITY = 80

TEXT_PROBABILITY = 0.45
REPEATS = (1, 1, 1, 2, 3, 4)

FRAME_NAME = re.compile(r'(?P<episode>.+)_s\d+(?:_[^_]+)?_t[\d.]+\.png')


@dataclass(frozen=True, eq=False)
class Frame:
    """Full video frame of the dataset.

    Attributes:
        path (Path): Image file.
        size (tuple[int, int]): Width and height of the image, in pixels.
        annotations (list[dict]): Text lines, in the PaddleOCR detection format.
    """

    path: Path
    size: tuple[int, int]
    annotations: list[dict]


@dataclass(frozen=True)
class Grid:
    """Layout of a mosaic, filled row by row.

    Attributes:
        columns (int): Number of cells in a full row.
        cells (int): Number of cells in the mosaic. The last row can be incomplete.
        cell_width (int): Width of a cell, in pixels.
        cell_height (int): Height of a cell, in pixels.
    """

    columns: int
    cells: int
    cell_width: int
    cell_height: int

    @classmethod
    def draw(cls, cell_width: int, cell_height: int, rng: random.Random) -> 'Grid':
        """Draw a random grid that respects the limits of VideOCR.

        Args:
            cell_width (int): Width of a cell, in pixels.
            cell_height (int): Height of a cell, in pixels.
            rng (random.Random): Random generator.

        Returns:
            Grid: Grid with at least half of the rows that fit in a mosaic.
        """
        max_rows = cls._fitting(cell_height, MAX_ROWS)
        columns = rng.randint(1, cls._fitting(cell_width, MAX_COLUMNS))
        rows = rng.randint((max_rows + 1) // 2, max_rows)
        cells = rng.randint(columns * (rows - 1) + 1, columns * rows)
        return cls(columns, cells, cell_width, cell_height)

    @staticmethod
    def _fitting(length: int, limit: int) -> int:
        return min(limit, max(1, (MAX_SIDE + SPACING) // (length + SPACING)))

    @property
    def size(self) -> tuple[int, int]:
        """tuple[int, int]: Width and height of the mosaic, in pixels."""
        columns = min(self.columns, self.cells)
        rows = -(-self.cells // self.columns)
        return (
            columns * (self.cell_width + SPACING) - SPACING,
            rows * (self.cell_height + SPACING) - SPACING,
        )

    def position(self, index: int) -> tuple[int, int]:
        """Return the top left corner of a cell.

        Args:
            index (int): Rank of the cell, starting at 0.

        Returns:
            tuple[int, int]: Coordinates x and y in the mosaic, in pixels.
        """
        row, column = divmod(index, self.columns)
        return column * (self.cell_width + SPACING), row * (self.cell_height + SPACING)


def group_frames_by_episode(images: Iterable[dict], root: Path) -> list[list[Frame]]:
    """Group the full frames of a detection dataset by episode.

    The small VobSub-like images are ignored. All the cells of a mosaic must have the same shape,
    so only the most common frame size of each episode is kept.

    Args:
        images (Iterable[dict]): Images of a `detDataset`, with `image_path` and `annotations`.
        root (Path): Folder the image paths are relative to.

    Returns:
        list[list[Frame]]: Frames of each episode.
    """
    def load(image: dict) -> Frame:
        path = root / image['image_path']
        with Image.open(path) as file:
            return Frame(path, file.size, image['annotations'])

    full_frames = [image for image in images if FRAME_NAME.fullmatch(Path(image['image_path']).name)]
    with ThreadPoolExecutor() as executor:
        frames = list(executor.map(load, full_frames))

    episodes = defaultdict(list)
    for frame in frames:
        episodes[FRAME_NAME.fullmatch(frame.path.name)['episode']].append(frame)

    groups = []
    for episode in episodes.values():
        (size, _), = Counter(frame.size for frame in episode).most_common(1)
        groups.append([frame for frame in episode if frame.size == size])
    return groups


def split_by_visible_text(frames: list[Frame], top: int) -> tuple[list[Frame], list[Frame]]:
    """Split frames according to the text visible in their subtitle zone.

    A frame is dropped when the zone cuts one of its lines: the rest of the line would be visible
    without a correct label.

    Args:
        frames (list[Frame]): Frames of one episode.
        top (int): First row of pixels of the zone, which extends to the bottom of the frame.

    Returns:
        tuple[list[Frame], list[Frame]]: Frames with text in the zone, then without. Their
        annotations only hold the lines of the zone.
    """
    with_text, without_text = [], []
    for frame in frames:
        spans = [[y for _, y in annotation['points']] for annotation in frame.annotations]
        if any(min(span) < top < max(span) for span in spans):
            continue
        visible = [
            annotation for annotation, span in zip(frame.annotations, spans) if min(span) >= top
        ]
        (with_text if visible else without_text).append(Frame(frame.path, frame.size, visible))
    return with_text, without_text


def draw_cells(
    with_text: list[Frame], without_text: list[Frame], count: int, rng: random.Random
) -> list[Frame]:
    """Draw the frames of a mosaic, with at least one that contains text.

    Some frames are repeated side by side, like the nearly identical frames of a video.

    Args:
        with_text (list[Frame]): Frames with text in the zone. Must not be empty.
        without_text (list[Frame]): Frames without text in the zone.
        count (int): Number of cells to fill.
        rng (random.Random): Random generator.

    Returns:
        list[Frame]: One frame per cell.
    """
    cells = []
    while len(cells) < count:
        use_text = not cells or not without_text or rng.random() < TEXT_PROBABILITY
        frame = rng.choice(with_text if use_text else without_text)
        cells += [frame] * rng.choice(REPEATS)
    start = rng.randrange(count)
    return cells[start:count] + cells[:start]


def render_mosaic(cells: list[Frame], top: int, grid: Grid) -> tuple[Image.Image, list[dict]]:
    """Stitch the subtitle zone of several frames.

    Args:
        cells (list[Frame]): One frame per cell, all of the same size.
        top (int): First row of pixels of the zone.
        grid (Grid): Layout of the mosaic.

    Returns:
        tuple[Image.Image, list[dict]]: The mosaic and its annotations.
    """
    width, height = cells[0].size
    scale_x = grid.cell_width / width
    scale_y = grid.cell_height / (height - top)

    zones = {}
    for frame in set(cells):
        with Image.open(frame.path) as image:
            zones[frame] = image.convert('RGB').resize(
                (grid.cell_width, grid.cell_height), Image.Resampling.BOX, box=(0, top, width, height)
            )

    mosaic = Image.new('RGB', grid.size)
    annotations = []
    for index, frame in enumerate(cells):
        left, upper = grid.position(index)
        mosaic.paste(zones[frame], (left, upper))
        annotations += [
            {
                # the text and its look. The baseline is only used to cut the recognition crops
                **{key: value for key, value in annotation.items() if key != 'baseline_points'},
                'points': [
                    [round(left + x * scale_x), round(upper + (y - top) * scale_y)]
                    for x, y in annotation['points']
                ],
            }
            for annotation in frame.annotations
        ]
    return mosaic, annotations


def create_mosaic(
    episodes: list[list[Frame]],
    cell_width: tuple[int, int],
    zone_share: tuple[float, float],
    rng: random.Random,
) -> tuple[Image.Image, list[dict]]:
    """Create one random mosaic from the frames of a single episode.

    Args:
        episodes (list[list[Frame]]): Frames of each episode, all of the same size in an episode.
        cell_width (tuple[int, int]): Minimum and maximum width of a cell, in pixels. Frames are
            never enlarged.
        zone_share (tuple[float, float]): Minimum and maximum share of the frame height used by
            the subtitle zone, from the bottom.
        rng (random.Random): Random generator.

    Returns:
        tuple[Image.Image, list[dict]]: The mosaic and its annotations.

    Raises:
        ValueError: If no episode has text in the subtitle zone.
    """
    share = rng.uniform(*zone_share)
    drawn_width = rng.randint(*cell_width)
    for frames in rng.sample(episodes, len(episodes)):
        width, height = frames[0].size
        top = round(height * (1 - share))
        with_text, without_text = split_by_visible_text(frames, top)
        if not with_text:
            continue
        fitted_width = min(drawn_width, width) // 2 * 2
        fitted_height = round((height - top) * fitted_width / width) // 2 * 2
        grid = Grid.draw(fitted_width, fitted_height, rng)
        return render_mosaic(draw_cells(with_text, without_text, grid.cells, rng), top, grid)
    raise ValueError('No frame with text in the subtitle zone')


def save_mosaics(
    images: Iterable[dict],
    root: Path,
    folder: str,
    count: int,
    cell_width: tuple[int, int],
    zone_share: tuple[float, float],
    seed: int,
) -> list[dict]:
    """Create and save several mosaics.

    Args:
        images (Iterable[dict]): Images of a `detDataset`, with `image_path` and `annotations`.
        root (Path): Folder the image paths are relative to.
        folder (str): Subfolder of `root` where the mosaics are saved.
        count (int): Number of mosaics.
        cell_width (tuple[int, int]): See `create_mosaic`.
        zone_share (tuple[float, float]): See `create_mosaic`.
        seed (int): Seed of the random draws. Each mosaic only depends on it and on its rank.

    Returns:
        list[dict]: The mosaics, with `image_path` and `annotations`.
    """
    episodes = group_frames_by_episode(images, root)
    (root / folder).mkdir(exist_ok=True)

    def save(index: int) -> dict:
        rng = random.Random(f'{seed}-{index}')
        mosaic, annotations = create_mosaic(episodes, cell_width, zone_share, rng)
        image_path = f'{folder}/mosaic_{index:05d}.jpg'
        mosaic.save(root / image_path, quality=JPEG_QUALITY)
        return {'image_path': image_path, 'annotations': annotations}

    with ThreadPoolExecutor() as executor:
        return list(tqdm(executor.map(save, range(count)), total=count, desc='Mosaics creation'))
