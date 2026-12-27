"""Languages of a dataset: how often each one is drawn, and how it is written in the image names."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from ...video.Video import Video

logger = logging.getLogger(__name__)

IMAGE_NAME = re.compile(
    r'(?P<video>.*)_s(?P<sub_id>\d+)_(?P<language>[^_]+)_t(?P<timestamp>\d+(?:\.\d+)?)'
)


@dataclass(frozen=True)
class ImageOrigin:
    """Where an image of the dataset comes from, as written in its name by `image_stem`.

    Attributes:
        video (str): Name of the video, without its extension.
        sub_id (int): ID of the subtitle track.
        language (str): Language code of the track.
        timestamp (float): Timestamp of the frame, in seconds.
    """
    video: str
    sub_id: int
    language: str
    timestamp: float


def image_stem(vid_name: str, sub_id: int, timestamp: float, language: str | None = None) -> str:
    """Return the start of the name of an image, shared by all the images of a timestamp."""
    language_part = f'_{language}' if language else ''
    return f'{vid_name}_s{sub_id}{language_part}_t{timestamp}'


def origin_from_image_name(path: str | Path) -> ImageOrigin | None:
    """Read the name of an image or of a recognition crop.

    Args:
        path (str | Path): Path or name of an image created by `create_ocr_dataset`, or of a crop
            made from it.

    Returns:
        ImageOrigin | None: None for the other images (real VobSub, older dataset...).
    """
    match = IMAGE_NAME.match(Path(path).name)
    if match is None:
        return None
    return ImageOrigin(match['video'], int(match['sub_id']), match['language'], float(match['timestamp']))


def language_from_image_name(path: str | Path) -> str | None:
    """Return the subtitle language written in the name of an image, see `origin_from_image_name`."""
    origin = origin_from_image_name(path)
    return origin.language if origin else None


def check_secondary_languages(primary: str, secondary: Mapping[str, float]) -> None:
    """Raise a ValueError if the shares of the secondary languages are not usable."""
    if primary in secondary:
        raise ValueError(f"{primary} is already the main language, it can't be a secondary one")
    if any(not 0 < share < 1 for share in secondary.values()) or sum(secondary.values()) >= 1:
        raise ValueError(f'The shares should be between 0 and 1, with a total below 1, here {dict(secondary)}')


def _probe(path: Path, primary: str, secondary: Iterable[str]) -> tuple[float, set[str]] | None:
    """Return the duration of a video and its usable secondary languages, or None if it will be skipped."""
    try:
        video = Video.make_video(path)
    except Exception as e:
        logger.warning(f'{path} : unreadable, ignored to share the languages ({e})')
        return None
    if not video.find_sub_tracks(primary):
        return None
    return video.duree, {language for language in secondary if video.find_sub_tracks(language, strict=True)}


def plan_languages(
        paths: Iterable[Path], primary: str, secondary: Mapping[str, float]
    ) -> dict[Path, dict[str, float]]:
    """Compute how often each video should use each secondary language.

    Only some of the videos have a track in a secondary language. They use it more often than the
    requested share, so that the share is right for the whole dataset.

    Args:
        paths (Iterable[Path]): Videos of the dataset.
        primary (str): Main language. The videos without it are not used.
        secondary (Mapping[str, float]): Share of the dataset wanted for each other language.

    Returns:
        dict[Path, dict[str, float]]: For each video with at least one secondary language, the
            probability of each language at a given timestamp. The rest is for the main language.
    """
    if not secondary:
        return {}

    paths = list(paths)
    # ffprobe does the work in its own process, the threads only wait for it
    with ThreadPoolExecutor() as executor:
        probes = executor.map(lambda path: _probe(path, primary, secondary), paths)
        videos = {path: probe for path, probe in zip(paths, probes) if probe is not None}

    total = sum(duration for duration, _ in videos.values())
    available = {
        language: sum(duration for duration, languages in videos.values() if language in languages)
        for language in secondary
    }
    plan = {}
    for path, (_, languages) in videos.items():
        wanted = {
            language: share * total / available[language]
            for language, share in secondary.items() if language in languages and available[language]
        }
        if wanted:
            excess = max(1.0, sum(wanted.values()))
            plan[path] = {language: probability / excess for language, probability in wanted.items()}

    for language, share in secondary.items():
        expected = sum(videos[path][0] * chances.get(language, 0) for path, chances in plan.items())
        expected = expected / total if total else 0
        logger.info(f'{language} : wanted {share:.1%}, expected {expected:.1%}')
        if expected < share - 0.005:
            logger.warning(f'Not enough videos with {language} subtitles : {expected:.1%} instead of {share:.1%}')
    return plan
