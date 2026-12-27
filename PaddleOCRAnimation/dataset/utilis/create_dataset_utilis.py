from pathlib import Path
from ...video.Video import Video, NoCorrectSubFound, lineBreakError
from ...video.frame_reader import FrameReader, can_opencv_decode
import os
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta, datetime
from typing import Literal
from .disturb import disturb_image, style_transform, disturb_text
from .fonts import FONT_GROUP_WEIGHTS, get_font_files, get_fonts
from ...video.sub.RendererClean import Context
from ...video.sub.DocumentPlus import DocumentPlus
from PIL import Image
from ...video.classes import dataset_image, eventWithPilList, eventWithPil
from .events_to_dataset import small_images_to_dataset, big_images_to_dataset
from .languages import image_stem
from ...video.utilis import split_ass_drawing
from ass import line
from typing import Iterable, Mapping
import sys
from collections import Counter
from dataclasses import dataclass
import threading
import random
from ...video.sub.box import Box, DEFAULT_PADDING, Padding
from copy import deepcopy
import re

logger = logging.getLogger(__name__)

# Consecutive timings read by the same thread. Longer batches decode less, but share the work less evenly
TIMINGS_PER_BATCH = 8

@dataclass(frozen=True)
class SelectedTrack:
    """Subtitle track used to create the images of a video.

    Attributes:
        sub_id (int): ID of the track.
        language (str): Language code of the track.
        dominant_style (str): Style of most of its events.
    """
    sub_id: int
    language: str
    dominant_style: str

def is_split_karaoke(
    events: Iterable[line.Dialogue],
    max_length: int = 3,
    min_fragments: int = 2
) -> bool:
    """Return True if the events shown together look like a karaoke cut into letters or syllables.

    Args:
        events (Iterable[line.Dialogue]): Events active at the same time.
        max_length (int, optional): Longest visible text considered as a fragment. Defaults to 3.
        min_fragments (int, optional): Number of different fragments needed. Defaults to 2.
    """
    # a set, because the same text is often duplicated to draw its shadow or its outline
    texts = {split_ass_drawing(event.text)[0] for event in events}
    return sum(0 < len(text) <= max_length for text in texts) >= min_fragments

def find_dominant_style(
    doc: DocumentPlus, 
    boosted_style: str = "Default", 
    multiplier: float = 1.3
) -> str:
    """Return the dominant style used in the ASS document.

    Counts how many times each style appears in the event list and optionally
    applies a weighting factor to a specific style before determining which one
    is the most frequent.

    Args:
        doc (DocumentPlus): The ASS document containing events.
        boosted_style (str, optional): The style to artificially boost in the 
            final scoring. Defaults to "Default".
        multiplier (float, optional): Weight applied to the boosted style. 
            Defaults to 1.3.

    Returns:
        str: The dominant style name.
    """
    style_counts = Counter(event.style for event in doc.events)
    if not style_counts:
        raise ValueError("No events found in document")
    if boosted_style in style_counts:
        style_counts[boosted_style] *= multiplier
    dom_style  = max(style_counts, key=style_counts.get)
    logger.debug(f'The dominant style was {dom_style}, {style_counts[dom_style]} ev')
    return dom_style

def get_annotation_txt_paths(
        train_test_split: float | None,
        image_save_path: str | Path,
        no_text_image_save_path: str | Path,
        test_image_save_path: str | Path, 
        test_no_text_image_save_path: str | Path,
        split_text_nontext_datasets_txt: bool = True,
    )-> tuple[str, str, str, str]:
    """
    Build the annotation text file paths used to write dataset entries.

    The annotation files are always placed one directory above the corresponding
    image folders, which matches the folder layout commonly used with PaddleOCR
    and works well with PPOCRLabel.

    Depending on `train_test_split` and `split_text_nontext_datasets_txt`, the
    returned paths may point to four distinct files or to shared files when
    train/test or text/no-text separation is disabled.

    Args:
        train_test_split (float | None):
            If not None, separate annotation files are created for train and test.
        image_save_path (str | Path):
            Directory used for train images containing text.
        no_text_image_save_path (str | Path):
            Directory used for train images without text.
        test_image_save_path (str | Path):
            Directory used for test images containing text.
        test_no_text_image_save_path (str | Path):
            Directory used for test images without text.
        split_text_nontext_datasets_txt (bool, optional):
            If True, use separate annotation files for text and no-text images.
            Otherwise, both categories share the same train/test annotation file.
            Defaults to True.

    Returns:
        tuple:
            Annotation file paths in this order:
            (txt_dataset_train_text, txt_dataset_test_text,
            txt_dataset_train_notext, txt_dataset_test_notext).
"""
    if train_test_split is not None and split_text_nontext_datasets_txt:
        txt_dataset_train_text = Path(image_save_path).parent / 'detImages_train_text.txt'
        txt_dataset_test_text = Path(test_image_save_path).parent / 'detImages_test_text.txt'
        txt_dataset_train_notext = Path(no_text_image_save_path).parent / 'detImages_train_noText.txt'
        txt_dataset_test_notext = Path(test_no_text_image_save_path).parent / 'detImages_test_noText.txt'
    elif train_test_split is None and split_text_nontext_datasets_txt:
        txt_dataset_train_text = Path(image_save_path).parent / 'detImages_text.txt'
        txt_dataset_test_text = Path(test_image_save_path).parent / 'detImages_text.txt'
        txt_dataset_train_notext = Path(no_text_image_save_path).parent / 'detImages_noText.txt'
        txt_dataset_test_notext = Path(test_no_text_image_save_path).parent / 'detImages_noText.txt'
    elif train_test_split is not None and not split_text_nontext_datasets_txt:
        txt_dataset_train_text = Path(image_save_path).parent / 'detImages_train.txt'
        txt_dataset_test_text = Path(test_image_save_path).parent / 'detImages_test.txt'
        txt_dataset_train_notext = Path(no_text_image_save_path).parent / 'detImages_train.txt'
        txt_dataset_test_notext = Path(test_no_text_image_save_path).parent / 'detImages_test.txt'
    else: 
        txt_dataset_train_text = Path(image_save_path).parent / 'detImages.txt'
        txt_dataset_test_text = Path(test_image_save_path).parent / 'detImages.txt'
        txt_dataset_train_notext = Path(no_text_image_save_path).parent / 'detImages.txt'
        txt_dataset_test_notext = Path(test_no_text_image_save_path).parent / 'detImages.txt'
    
    return str(txt_dataset_train_text), str(txt_dataset_test_text), str(txt_dataset_train_notext), str(txt_dataset_test_notext)

def choose_annotation_path(
        image:dataset_image, txt_dataset_train_text: str | Path, 
        txt_dataset_test_text: str | Path, txt_dataset_train_notext: str | Path, 
        txt_dataset_test_notext: str | Path,
) -> str:
    """
    Select the annotation file path for a generated image.

    The returned path depends on two properties of `image`:
    - whether it belongs to the test split (`image.test`)
    - whether it contains at least one valid text box

    An image is considered to contain text if at least one event has a
    non-empty bounding box.

    Args:
        image (dataset_image):
            Generated dataset image to classify as train/test and text/no-text.
        txt_dataset_train_text (str | Path):
            Annotation file used for train images containing text.
        txt_dataset_test_text (str | Path):
            Annotation file used for test images containing text.
        txt_dataset_train_notext (str | Path):
            Annotation file used for train images without text.
        txt_dataset_test_notext (str | Path):
            Annotation file used for test images without text.

    Returns:
        str:
            Path to the annotation file where this image entry should be written.
    """
    has_text = any(
        event.Boxes.full_box != [[0, 0], [0, 0], [0, 0], [0, 0]]
        for event in image.event_list
    )
    if image.test:
        return str(txt_dataset_test_text if has_text else txt_dataset_test_notext)
    return str(txt_dataset_train_text if has_text else txt_dataset_train_notext)
    
def save_annotations(
        images: Iterable[dataset_image],
        annotation_paths: tuple[str, str, str, str],
        save_format: Literal['PaddleOCR'] = 'PaddleOCR'
) -> tuple[int, int]:
    """Append the entries of some images to the annotation files.

    Args:
        images (Iterable[dataset_image]): Images already saved on disk.
        annotation_paths (tuple[str, str, str, str]): Result of `get_annotation_txt_paths`.
        save_format (Literal['PaddleOCR'], optional): Format of the entries. Defaults to 'PaddleOCR'.

    Returns:
        tuple[int, int]: The number of images with text and without text.
    """
    n_text_image, n_no_text_image = 0, 0
    for image in images:
        image.to_text(path=choose_annotation_path(image, *annotation_paths), format=save_format)
        if image.event_list:
            n_text_image += 1
        else:
            n_no_text_image += 1
    return n_text_image, n_no_text_image

def merge_duplicate_events(event_list: eventWithPilList) -> eventWithPilList:
    """Merge events when they have the same text and the earlier event contains the later one."""

    def box1_contains_box2(
        b1: Box | tuple[int, int, int, int],
        b2: Box | tuple[int, int, int, int],
        tol: int = 5
    ) -> bool:
        """Return True if b1 contains b2, within a tolerance."""
        if isinstance(b1, Box):
            x_min1, y_min1, x_max1, y_max1 = b1.get_bounding_box()
        else:
            x_min1, y_min1, x_max1, y_max1 = b1

        if isinstance(b2, Box):
            x_min2, y_min2, x_max2, y_max2 = b2.get_bounding_box()
        else:
            x_min2, y_min2, x_max2, y_max2 = b2

        return (
            x_min1 <= x_min2 + tol and
            y_min1 <= y_min2 + tol and
            x_max1 >= x_max2 - tol and
            y_max1 >= y_max2 - tol
        )

    def rem_or(text: str) -> str:
        """Remove override tags from ASS text."""
        return re.sub(r"\{.*?\}", "", text)

    def normalized_texts(event: eventWithPil) -> list[str]:
        """Return normalized texts for all lines of an event."""
        return [rem_or(line.Event.text).strip() for line in event.events]

    def can_merge(back_event: eventWithPil, front_event: eventWithPil) -> bool:
        """
        Return True if both events have the same texts in the same order
        and the back event contains the front event.
        """
        if not back_event.events or not front_event.events:
            return False # drawings have no text to compare, and their order matters
        return (
            normalized_texts(back_event) == normalized_texts(front_event)
            and box1_contains_box2(
                back_event.get_bounding_box(),
                front_event.get_bounding_box()
            )
        )

    def alpha_merge(img_back:Image.Image, img_front:Image.Image):
        """Alpha-composite two PIL images."""
        if img_back.mode != "RGBA":
            img_back = img_back.convert("RGBA")
        if img_front.mode != "RGBA":
            img_front = img_front.convert("RGBA")

        if img_back.size != img_front.size:
            raise ValueError("Images must have the same size for alpha compositing.")

        return Image.alpha_composite(img_back, img_front)

    if len(event_list) <= 1:
        return event_list

    used = [False] * len(event_list)
    new_events: list[eventWithPil] = []

    for i, event in enumerate(event_list):
        if used[i]:
            continue

        # Start from the current event and progressively merge into it
        merged_event = deepcopy(event)

        for j in range(i + 1, len(event_list)):
            if used[j]:
                continue

            next_event = event_list[j]

            # libass sends background events first
            if can_merge(merged_event, next_event):
                logger.debug(f'Found a event with text {normalized_texts(merged_event)} with the same text')
                merged_event.image = alpha_merge(merged_event.image, next_event.image)
                used[j] = True

        new_events.append(merged_event)

    return eventWithPilList(new_events)


def dataset_metadata_before(
        dataset_path: str,
        main_mkv_path: str,
        preferd_sub_language: str,
        save_format: str,
        multiline: bool,
        padding: Padding,
        secondary_languages: Mapping[str, float] | None = None,
        font_group_weights: Mapping[str, float] | None = None

    ) -> None:
    """metadata logging before processing
    """
    with open(os.path.join(dataset_path, 'dataset_metadata.txt'), mode='a', encoding='utf-8') as f:
        f.write("\n========================================\nDataset generation summary\n")
        f.write(f'Date: {datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")}\n')
        f.write(f'Main MKV path: {Path(main_mkv_path).as_posix()}\n')
        f.write(f'Sub language: {preferd_sub_language}\n')
        for language, share in (secondary_languages or {}).items():
            f.write(f'Secondary language: {language} ({share:.1%} wanted)\n')
        f.write(f'Font groups: {dict(font_group_weights or FONT_GROUP_WEIGHTS)}\n')
        f.write(f'Padding: {padding}\n')
        f.write(f'Multiline: {multiline}\n')
        f.write(f'Save format: {save_format}\n')

def dataset_metadata_after(
        n_video_found: int,
        n_video_skiped: int,
        n_images_text: int,
        n_images_no_text: int,
        dataset_text_path: str,
        start_time: datetime,
        languages: Mapping[str, int] | None = None
) -> None:
    """metadata logging after processing
    """
    def format_duration(td: timedelta) -> str:
        seconds = int(td.total_seconds())
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    metadata_path = os.path.join(os.path.dirname(dataset_text_path), 'dataset_metadata.txt')
    total_time= datetime.now() - start_time
    with open(metadata_path, mode='a', encoding='utf-8') as f:
        f.write('----------------------------------------\n')
        f.write(f'Time elapsed: {format_duration(total_time)}\n')
        f.write(f'Videos found: {n_video_found}\n')
        f.write(f'Processed: {n_video_found-n_video_skiped}\n')
        f.write(f'Images generated: {n_images_text+n_images_no_text} (text: {n_images_text}, no_text: {n_images_no_text})\n')
        for language, n_images in sorted((languages or {}).items(), key=lambda item: -item[1]):
            f.write(f'Images with {language} text: {n_images} ({n_images / n_images_text:.1%})\n')
        f.write(f'Output dataset: {Path(dataset_text_path).as_posix()}\n')
        f.write('========================================\n')


def redirect_c_stdout_to_logger(
        ass_log_level: Literal['INFO', 'DEBUG', 'WARNING', 'CRITICAL', 'ERROR']  | None = 'DEBUG'
) -> int:
    """Redirects all C-level and Python stdout/stderr output to the Python logger.

    This function creates a pipe, redirects the process's standard output and error 
    streams (file descriptors 1 and 2) to it, and spawns a background thread that 
    continuously reads from the pipe and sends each line to the logger.

    Args:
        ass_log_level (Literal | None): The log level of the libass related outs.

    Note:
        The redirection remains active until stdout and stderr are manually restored.
        To revert to the original state, duplicate and save the original file 
        descriptors before calling this function, then restore them later with os.dup2().

    Returns:
        int: The write-end file descriptor of the pipe used for redirection.
    """
    r_fd, w_fd = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(w_fd, 1)
    os.dup2(w_fd, 2)

    ass_log_method = getattr(logger, ass_log_level.lower(), logger.debug) if ass_log_level else None

    def reader():
        with os.fdopen(r_fd) as r:
            for line in r:
                if line.startswith('[ass]'):
                    if ass_log_method:
                        ass_log_method(line.strip())
                elif line.strip() != '': 
                    logger.info(line.strip())

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    return w_fd 

def choose_and_extract_sub(
        vid:Video, main_path: str,
        extracted_sub_path: str | Path |None = None,
        preferd_sub_language: str = 'fre',
        strict: bool = False
    ) -> tuple[int, str]:
    """randomly select a subtitle track of the desired language.
    Track with higher fps have higher chance of getting selected.
    See `Video.find_sub_tracks` for `strict`.
    """

    video_path= Path(vid.path)
    selected_sub_id, selected_sub_name = vid.choose_sub_track(langage=preferd_sub_language, strict=strict)
    logger.debug(f'chose sub {selected_sub_name} with id {selected_sub_id} for {video_path.name}')
    extracted_sub_path = os.path.join(os.getcwd(),'extracted_subs') if extracted_sub_path is None else extracted_sub_path
    extracted_sub_path = os.path.join(
        extracted_sub_path,
        os.path.relpath(os.path.abspath(os.path.dirname(video_path)), os.path.abspath(main_path)),
        f'{video_path.stem}_{selected_sub_id}_{selected_sub_name}'
    )
    vid.extractSub(
        piste=selected_sub_id,
        sortie=extracted_sub_path,
    )
    return selected_sub_id, selected_sub_name

def dump_attachement(
        vid: Video, main_path: str, attachement_path: str | Path | None = None
    ) -> None:
    video_path= Path(vid.path)
    attachement_path = os.path.join(os.getcwd(),'attachements') if attachement_path is None else attachement_path
    attachement_path = os.path.join(
        attachement_path,
        os.path.relpath(os.path.abspath(os.path.dirname(video_path)), os.path.abspath(main_path)),
        video_path.stem
    )
    vid.dumpAtachement(dossier=str(attachement_path))
    

def select_timings(duration_sec:float, p:float=0.01, precision:float=0.1) -> list[float]:
    """select random timings of a video
    Note:
    - binomial mean = n*p so here the a average number of picked timing is duration/precision * p
    - With duration_sec = 1500, p = 0.01 and precision = 0.1, mean = 150
    """
    import numpy as np
    n = int(duration_sec/precision)
    k = np.random.binomial(n, p)
    timings = np.random.uniform(0, duration_sec, size=k)
    timings = (np.round(np.sort(timings), 3)).tolist()
    timings = list(dict.fromkeys(timings)) # remove duplicates
    logger.debug(f'Selected {len(timings)} timings')
    return timings

def timing_to_dataset(
        timing_sec:float, vid:Video, frame_reader: FrameReader, selected_sub_id: int,
        no_text_image_save_path: str | Path, 
        test_image_save_path: str | Path, test_no_text_image_save_path: str | Path,
        dataset_path: str | Path,
        image_save_path: str | Path, multiline: bool = False,
        padding: Padding = DEFAULT_PADDING,
        dominant_style: str = 'Default',
        use_transparency: bool = True,
        train_test_split: float | None = None,
        language: str = 'fre',
        font_group_weights: Mapping[str, float] | None = None,
    )-> list[dataset_image]:
    """
    Generates one or more dataset images for a specific video timestamp.

    This function extracts a background frame from the video at `timing_sec`
    and overlays the active subtitles (if any) using `libass`. Depending on random
    probabilities, it may also:
      - Produce transparent images containing only subtitles.
      - Generate individual images per subtitle event.
      - Apply visual transformations such as cropping, blurring, padding, or 
        subtitle style modifications (font, size, color, etc.).

    Args:
        timing_sec (float): Timestamp (in seconds) within the video.
        vid (Video): Video object containing subtitle and attachment data.
        frame_reader (FrameReader): Reader of the same video, used for the background.
        selected_sub_id (int): ID of the subtitle track being processed.
        no_text_image_save_path (str | Path): Directory for frames without text.
        dataset_path (str | Path): Root dataset directory (used for relative paths).
        image_save_path (str | Path): Directory for frames with subtitles.
        multiline (bool, optional): Whether multiline subtitle rendering is allowed (a sub is an event). Defaults to `False`, a line is an event.
        padding (Padding, optional): Space around the text boxes (see `padding_to_pixels`).
        dominant_style (str, optional): The default style of the document (most often the one used by most events)
        use_transparency (bool, optional): TODO
        language (str, optional): Language of the track, which decides the words that can be added to
            the text. It is written in the image names. Defaults to `fre`.
        font_group_weights (Mapping[str, float] | None, optional): See `fonts.pick_font`.

    Returns:
        list[dataset_image]: A list of generated dataset images, including the
        main composite image and optional variant images. Empty if the frame shows a split karaoke.

    Notes:
        - Each image may be visually or textually augmented with a certain probability.
        - The function is typically called internally by `video_to_dataset()` and is
          not meant for direct use.
    """
    vid_name = Path(vid.path).stem
    stem = image_stem(vid_name, selected_sub_id, timing_sec, language)
    n_event_in_frame, event_section = vid.docs[selected_sub_id].nb_event_dans_frame(timedelta(seconds=timing_sec), returnEvents=True)

    # One box per letter would teach the det to split lines, and no box to ignore visible text:
    # skip the whole frame. Real short lines ("Oui.") are almost always alone on screen.
    if is_split_karaoke(event_section):
        logger.debug(f'{vid_name}, {timing_sec} : split karaoke, frame skipped')
        return []

    is_test = False if train_test_split is None else random.random() > train_test_split 
    if is_test:
        no_text_image_save_path = test_no_text_image_save_path
        image_save_path = test_image_save_path


    
    background = frame_reader.read(timing_sec)
    if n_event_in_frame == 0:
        # there is no sub active in that timing, not much to do
        #TODO  : ajouter texte japonais non considéré comme texte ?
        background = disturb_image(img=background)
        image_name = os.path.join(no_text_image_save_path, f'{stem}.png')
        background.save(image_name)
        return [
            dataset_image(
                image_path=image_name,
                event_list=[],
                test=is_test
            )
        ]
    
    ctx = Context()
    ctx.fonts_dir = str(vid.attachement_path).encode('utf-8')
    text_list = []
    if n_event_in_frame == 1 and event_section[0].style == dominant_style:
        for i, style in enumerate(vid.docs[selected_sub_id].styles):
            if style.name == dominant_style:
                new_style = style_transform(style=style, font_group_weights=font_group_weights)
                vid.docs[selected_sub_id].styles[i] = new_style
                for font_path in get_font_files(new_style.fontname):
                    ctx.add_font(font_path)
        vid.docs[selected_sub_id].events = disturb_text(event_list=vid.docs[selected_sub_id].events, timestamp=timing_sec, language=language)
        text_list += [event.text for event in vid.docs[selected_sub_id].events]

    # after the fonts were added: set_fonts is what makes libass read them
    r = ctx.make_renderer()
    r.set_fonts(fontconfig_config="\0")
    r.set_all_sizes(background.size)

    events_with_pil = vid.get_subtitle_boxes(timestamp=timing_sec, renderer=r, context=ctx, 
                                             piste=selected_sub_id, multiline = multiline, padding=padding,
                                             use_transparency=use_transparency)
    return_event_list = []
    events_with_pil = merge_duplicate_events(events_with_pil)
    for event in events_with_pil: 
        background = Image.alpha_composite(background, event.image)
        return_event_list+=event.events
    # drawings are now in the background, only the events with text have boxes to follow
    events_with_pil = eventWithPilList([event for event in events_with_pil if event.events])

    # before disturb_image, which modifies the events
    n_words= [len(re.findall(r"\b\w+\b", s)) for s in text_list] if text_list else []
    return_dataset_image_list = small_images_to_dataset(
        events_with_pil=events_with_pil, image_save_path=str(image_save_path),
        vid_name=vid_name, sub_id=selected_sub_id, timestamp=timing_sec,
        is_test=is_test, language=language,
        p= 0.6 if (len(n_words) ==1 and 1 in n_words) else 0.3 # the model has a hard time detecting lonely word
    )

    background, events_with_pil = disturb_image(background, events_with_pil) # disturb image after composite to try to disturb subs too

    # crop can remove all events in the frame
    image_name = os.path.join(image_save_path if len(events_with_pil)>0 else no_text_image_save_path, f'{stem}.png')
    background.save(image_name)

    return_dataset_image_list += big_images_to_dataset(
        events_with_pil=events_with_pil, dataset_path=str(dataset_path), image_save_path= str(image_save_path),
        vid_name= vid_name, sub_id=selected_sub_id, timestamp= timing_sec,
        is_test=is_test, language=language
    )
    return_dataset_image_list += [
        dataset_image(
            image_path=os.path.abspath(image_name),
            event_list=return_event_list,
            test=is_test
    )]
    return return_dataset_image_list

def timings_to_dataset(
        timings: list[tuple[float, SelectedTrack]], vid: Video, use_opencv: bool = True, **kwargs
    ) -> list[dataset_image]:
    """Generate the dataset images of several timestamps of a video with a single `FrameReader`.

    A timestamp that fails is logged and skipped, the others are still processed.

    Args:
        timings (list[tuple[float, SelectedTrack]]): Timestamps in seconds, in ascending order, with
            the subtitle track to use for each one.
        vid (Video): Video object containing subtitle and attachment data. Not modified.
        use_opencv (bool, optional): See `FrameReader`. Defaults to True.
        **kwargs: Other arguments of `timing_to_dataset`.

    Returns:
        list[dataset_image]: The images of all the timestamps.
    """
    vid_name = Path(vid.path).stem
    images = []
    with FrameReader(vid.path, use_opencv=use_opencv) as frame_reader:
        for timing, track in timings:
            try:
                images += timing_to_dataset(
                    timing_sec=timing,
                    vid=vid.copy(timing=timing, doc_id=track.sub_id),
                    frame_reader=frame_reader,
                    selected_sub_id=track.sub_id,
                    dominant_style=track.dominant_style,
                    language=track.language,
                    **kwargs
                )
            except lineBreakError as e:
                logger.error(f'{vid_name} : {e}')
            except Exception as e:
                logger.error(f'{vid_name}, {timing} : Error during image generation {e}')
    return images

def remove_empty_dirs(root: str | Path) -> None:
    """Delete the empty directories inside a directory, which is itself kept."""
    # bottom-up, so that a directory containing only empty directories is deleted too
    for directory, _, _ in os.walk(root, topdown=False):
        if directory != str(root) and not os.listdir(directory):
            os.rmdir(directory)

def video_to_dataset(
        video_path: Path, root_mkv_path: str,
        image_save_path: str | Path,
        extracted_sub_path: str | Path,
        attachement_path: str | Path,
        no_text_image_save_path: str | Path,
        test_image_save_path:str|Path,
        test_no_text_image_save_path:str|Path,
        dataset_path: str | Path,
        preferd_sub_language: str = 'fre', p_timing: float = 0.005,
        padding: Padding = DEFAULT_PADDING,
        multiline: bool = False,
        use_transparency: bool = True,
        train_test_split: float | None = None,
        n_threads: int | None = None,
        secondary_languages: Mapping[str, float] | None = None,
        font_group_weights: Mapping[str, float] | None = None
) -> list[dataset_image]:
    """
    Extracts subtitle-based training data from an MKV video and saves its images.

    This function processes a single `.mkv` video by:
      1. Selecting and extracting the most suitable subtitle track (e.g., French).
      2. Extracting video attachments (such as font files embedded in the MKV).
      3. Sampling multiple time positions ("timings") across the video duration.
      4. Rendering screenshots at each timing — with and without subtitles — using `cv2` for
         background frames and `libass` for subtitle rendering.
      5. Returning the subtitle text and bounding boxes of each image, to be written with
         `save_annotations`.

    This is typically used to generate OCR training data where subtitles serve as labeled text
    over video frames.

    Args:
        video_path (Path):
            Path to the input MKV video file.
        root_mkv_path (str):
            Root directory containing the MKV files (and possibly subdirectories of MKV files).
        image_save_path (str | Path):
            Root path for images rendered **with subtitles**.
        extracted_sub_path (str | Path):
            Directory where the extracted subtitle file will be saved.
        attachement_path (str | Path):
            Root directory where extracted attachments (e.g., fonts) will be stored.
        no_text_image_save_path (str | Path):
            Root path for images rendered **without subtitles** (clean background).
        dataset_path (str | Path):
            Directory containing the dataset output.
        preferd_sub_language (str, optional):
            Preferred subtitle language code (e.g., `'fre'` for French, `'eng'` for English).
            Defaults to `'fre'`.
        p_timing (float, optional):
            Probability parameter controlling the number of selected timings over the
            video duration. Roughly corresponds to a sampling ratio.
            Defaults to `0.005`.
        padding (Padding, optional):
            Space around the text boxes (see `padding_to_pixels`). Defaults to `DEFAULT_PADDING`.
        multiline (bool, optional):
            If one event (detection box) can contain multiple text lines. If `False`, one box 
            will contain maximum one line. Default to `False`.
        use_transparency (bool, optional):
            TODO
        n_threads (int | None, optional):
            Number of frames processed at the same time. Defaults to the number of CPU threads.
        secondary_languages (Mapping[str, float] | None, optional):
            Probability of using each other language instead of the preferred one, at each timing.
            A language without a complete track is ignored. Defaults to None.
        font_group_weights (Mapping[str, float] | None, optional):
            See `create_ocr_dataset`. Defaults to None.

    Raises:
        FileNotFoundError:
            If the specified MKV video file does not exist.
        ValueError:
            If the provided file is not an MKV file.
        NoCorrectSubFound:
            If no suitable subtitle track matching the preferred language is found.
            (Handled internally — the video is skipped with a warning.)

    Side Effects:
        - Creates multiple image files in `image_save_path` and `no_text_image_save_path`.
        - Extracts subtitle and attachment files into `extracted_sub_path` and `attachement_path`.
        - Uses multithreading (via ThreadPoolExecutor) to parallelize frame extraction.

    Notes:
        - Batches of consecutive timings are processed concurrently, see `timings_to_dataset`.
        - The function logs detailed progress and errors using `logger`.

    Example:
        >>> video_to_dataset(
        ...     video_path=Path("movies/example.mkv"),
        ...     root_mkv_path="/datasets/mkv/",
        ...     image_save_path="dataset/images/text",
        ...     extracted_sub_path="dataset/subs",
        ...     attachement_path="dataset/attachments",
        ...     no_text_image_save_path="dataset/images/no_text",
        ...     dataset_path="dataset/",
        ...     preferd_sub_language="eng"
        ... )

    Returns:
        list[dataset_image]: The images created, empty if the video is skipped.
    """
    logger.debug(f'starting {os.path.basename(video_path)}')
    if not video_path.exists():
        raise FileNotFoundError(f'video {video_path.absolute()} was not found')
    if not str(video_path).endswith('.mkv'):
        raise ValueError(f'{video_path} is not a mkv file')
    try:
        vid = Video.make_video(video_path)
    except RuntimeError:
        logger.error(f"Error opening video {os.path.basename(video_path)}, this video will be skipped.")
        return []
    try:
        selected_sub_id, selected_sub_name =choose_and_extract_sub(vid=vid, main_path=root_mkv_path,
                            extracted_sub_path=extracted_sub_path, 
                            preferd_sub_language=preferd_sub_language)
    except NoCorrectSubFound:
        logger.warning(f'Cannot find a good sub track for {os.path.dirname(video_path)}, this video will be skiped')
        return []
    
    dump_attachement(vid=vid, main_path=root_mkv_path, attachement_path=attachement_path)

    timings = select_timings(
        duration_sec=vid.duree,
        p=p_timing
    )

    main_track = SelectedTrack(selected_sub_id, preferd_sub_language, find_dominant_style(vid.docs[selected_sub_id]))
    tracks, weights = [], []
    for language, probability in (secondary_languages or {}).items():
        try:
            sub_id, _ = choose_and_extract_sub(vid=vid, main_path=root_mkv_path,
                                               extracted_sub_path=extracted_sub_path,
                                               preferd_sub_language=language, strict=True)
            track = SelectedTrack(sub_id, language, find_dominant_style(vid.docs[sub_id]))
        except Exception as e:
            # the video is still useful with its main track
            logger.warning(f'{video_path.name} : no usable {language} track, {preferd_sub_language} used instead ({e})')
            continue
        tracks.append(track)
        weights.append(probability)
    tracks.append(main_track)
    weights.append(max(0.0, 1 - sum(weights)))
    timings = list(zip(timings, random.choices(tracks, weights=weights, k=len(timings))))

    use_opencv = can_opencv_decode(vid.path)
    # The cache does not prevent the threads below from all computing it at the same time, which is very slow
    get_fonts()
    batches = [timings[i:i + TIMINGS_PER_BATCH] for i in range(0, len(timings), TIMINGS_PER_BATCH)]

    images = []
    with ThreadPoolExecutor(max_workers=n_threads or os.cpu_count()) as executor:
        futures = [
            executor.submit(
                timings_to_dataset,
                timings=batch,
                vid=vid,
                use_opencv=use_opencv,
                image_save_path=image_save_path,
                no_text_image_save_path=no_text_image_save_path,
                dataset_path=dataset_path,
                multiline=multiline,
                padding=padding,
                use_transparency=use_transparency,
                font_group_weights=font_group_weights,
                test_image_save_path=test_image_save_path,
                test_no_text_image_save_path=test_no_text_image_save_path,
                train_test_split=train_test_split,
            ) for batch in batches
        ]
        for future in as_completed(futures):
            try:
                images += future.result()
            except Exception as e:
                logger.error(f'{Path(video_path).stem} : Error during result opening {e}')

    logger.debug(f"Finished video {video_path}, {len(images)} images.")
    return images
