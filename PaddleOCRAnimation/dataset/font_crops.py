"""Recognition crops drawn with rare fonts, in addition to those cut from the detection images."""

import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping

from tqdm.auto import tqdm

from ..video.sub.box import DEFAULT_PADDING, Padding
from .detDataset import detDataset
from .utilis.font_lines import (
    FontLineTask, draw_backgrounds, draw_font_line, group_backgrounds, read_text_sources,
)
from .utilis.fonts import check_font_group_weights
from .utilis.isolated_process import initialize_process

# Chance of each font group. The detection images almost never use the `decorative` one
FONT_CROP_GROUP_WEIGHTS = {'decorative': 0.8, 'stylized': 0.2}

# A line that can't be used is replaced by another one. This only stops when almost none can be used
MAX_ATTEMPTS = 50


def create_font_crops(
        det_dataset: detDataset,
        subs_dir: str | Path,
        output_txt: str | Path,
        count: int,
        font_group_weights: Mapping[str, float] | None = None,
        language_weights: Mapping[str, float] | None = None,
        max_text_length: int = 23,
        padding: Padding = DEFAULT_PADDING,
        replacements: Mapping[str, str] | None = None,
        n_processes: int = 8,
    ) -> int:
    """Create recognition crops with chosen fonts, over the images without text of a dataset.

    The detection images rarely use the most distorted fonts, because they may teach the detection
    to see text in the drawings. The recognition then hardly sees them either. These crops are only
    for the recognition, so its fonts can be chosen without any effect on the detection.

    The texts are the dialogues of the extracted subtitle tracks, most of which are not in the
    detection images. They are modified, drawn and cut as in the rest of the dataset. The crops are
    saved in a folder named after `output_txt`, next to it. Everything comes from the given dataset,
    so the train and test sets stay separated.

    The result only depends on the state of the `random` module. In a script, call this function
    under `if __name__ == '__main__':`, because the lines are drawn in new processes.

    Args:
        det_dataset (detDataset): Detection dataset created by `create_ocr_dataset`, with its images
            without text.
        subs_dir (str | Path): Its `extracted_subs` folder.
        output_txt (str | Path): Label file to create, in the PaddleOCR recognition format.
        count (int): Number of crops to create.
        font_group_weights (Mapping[str, float] | None, optional): Relative chance of each font group,
            see `fonts.pick_font`. Defaults to None (`FONT_CROP_GROUP_WEIGHTS`).
        language_weights (Mapping[str, float] | None, optional): Relative chance of each language.
            Defaults to None (French only).
        max_text_length (int, optional): Longest label, in characters. Defaults to 23, the longest one
            that PaddleOCR accepts during the training.
        padding (Padding, optional): Space around the text boxes, which should be the one of the
            detection dataset. Defaults to `DEFAULT_PADDING`.
        replacements (Mapping[str, str] | None, optional): Texts to replace in the labels, as with
            `detDataset.replace`. Defaults to None.
        n_processes (int, optional): Number of lines drawn at the same time. Defaults to 8.

    Returns:
        int: Number of crops created.

    Raises:
        FileExistsError: If `output_txt` already exists.
        ValueError: If the weights are not usable, if a language does not have any text, or if there
            is no image without text.
        RuntimeError: If almost no text can be drawn.
    """
    output_txt = Path(output_txt).resolve()
    if output_txt.exists():
        raise FileExistsError(f'{output_txt} already exists, delete it to create the crops again')
    font_group_weights = dict(font_group_weights or FONT_CROP_GROUP_WEIGHTS)
    check_font_group_weights(font_group_weights)
    language_weights = dict(language_weights or {'fre': 1.0})
    replacements = dict(replacements or {})

    sources = read_text_sources(
        Path(subs_dir), (image['image_path'] for image in det_dataset.images), max_text_length
    )
    missing = language_weights.keys() - sources.keys()
    if missing:
        raise ValueError(f'No text in {sorted(missing)} in {subs_dir}, the languages are {sorted(sources)}')

    rng = random.Random(random.getrandbits(64))
    root = Path(det_dataset.path).resolve().parent
    videos = group_backgrounds(root / image['image_path'] for image in det_dataset.images if not image['annotations'])
    backgrounds = draw_backgrounds(videos, count, rng)
    # Drawn once per crop: a new draw at each attempt would favor the language with the fewest refused texts
    languages = rng.choices(list(language_weights), weights=list(language_weights.values()), k=count)

    def make_task(index: int, output_dir: Path) -> FontLineTask:
        return FontLineTask(
            background=backgrounds[index], source=rng.choice(sources[languages[index]]), output_dir=output_dir,
            index=index, seed=rng.getrandbits(64), font_group_weights=font_group_weights, padding=padding,
            max_text_length=max_text_length, replacements=replacements,
        )

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    # Not in the temporary folder of the system, which can be stored in memory
    with TemporaryDirectory(dir=output_txt.parent, prefix='font_lines_') as folder:
        line_dir = Path(folder)
        images = {}
        # In processes, because libass can crash and the drawing is limited by the GIL
        with (
            ProcessPoolExecutor(
                max_workers=n_processes, mp_context=multiprocessing.get_context('spawn'),
                initializer=initialize_process, initargs=('WARNING', 'DEBUG'),
            ) as executor,
            tqdm(total=count, desc='Font lines creation') as progress,
        ):
            for _ in range(MAX_ATTEMPTS):
                tasks = [make_task(index, line_dir) for index in range(count) if index not in images]
                if not tasks:
                    break
                for task, image in zip(tasks, executor.map(draw_font_line, tasks, chunksize=4)):
                    if image is not None:
                        images[task.index] = image
                        progress.update()
        if len(images) < count:
            raise RuntimeError(f'Only {len(images)} usable lines out of {count} after {MAX_ATTEMPTS} attempts')

        line_txt = line_dir / 'lines.txt'
        for index in range(count):
            images[index].to_text(line_txt)
        lines = detDataset.make_dataset(str(line_txt))
        lines.replace(replacements)
        lines.to_rec_dataset(
            dataset_root_path=str(output_txt.with_suffix('')), txt_name=output_txt.name,
            max_text_length=max_text_length,
        )
    with open(output_txt, encoding='utf-8') as f:
        return sum(1 for _ in f)
