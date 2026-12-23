import random
from pathlib import Path
from os.path import join, abspath, dirname
from ...video.classes import dataset_image, eventWithPil, eventWithPilList, FrameToBoxEvent
from .disturb import disturb_eventWithPil
import logging 
from copy import deepcopy
import numpy as np

logger = logging.getLogger(__name__)

# Between 0 and 255. On real subtitles, unreadable texts were below 20 and readable ones above 55
MIN_TEXT_CONTRAST = 40

def crop_to_text(event: eventWithPil) -> eventWithPil:
    """Return a copy of a full-size subtitle image cropped around its text and its boxes."""
    event = deepcopy(event)
    w, h = event.image.size
    areas = [event.get_bounding_box()]
    drawn = event.image.getchannel("A").getbbox()
    if drawn is not None:
        areas.append(drawn)
    left, top = min(a[0] for a in areas), min(a[1] for a in areas)
    right, bottom = max(a[2] for a in areas), max(a[3] for a in areas)
    event.add_padding((-left, -top, right - w, bottom - h))
    return event

def text_contrast(event: eventWithPil) -> int:
    """Return the contrast (0-255) of the least visible text line of the image.

    The transparency is dropped, as PaddleOCR does when it reads the file: a dark text without
    outline is therefore invisible.
    """
    image = event.image.convert("RGB")
    contrasts = []
    for line in event.events:
        pixels = np.asarray(image.crop(line.Boxes.get_bounding_box())).reshape(-1, 3)
        if pixels.size == 0:
            return 0
        low, high = np.percentile(pixels, [2, 98], axis=0)
        contrasts.append(int((high - low).max()))
    return min(contrasts, default=0)

def small_images_to_dataset(
        events_with_pil: eventWithPilList,
        image_save_path: str,
        vid_name: str, sub_id: int, timestamp: float,
        p: float = 0.30,
        is_test: bool = False,
) -> list[dataset_image]:
    """Save each subtitle event as a small transparent image, like a VobSub.

    Args:
        events_with_pil (eventWithPilList): Full-size subtitle images. The layers of a same text
            must already be merged (`merge_duplicate_events`), otherwise a shadow or a blur would be
            saved alone with the label of the text. Not modified.
        image_save_path (str): Directory where the images will be saved.
        vid_name (str): Video name identifier.
        sub_id (int): Subtitle track ID.
        timestamp (float): Video timestamp of the events.
        p (float, optional): Probability of saving the events of this frame. Defaults to 0.30.
        is_test (bool, optional): Whether the images belong to the test split.

    Returns:
        list[dataset_image]: One entry per saved image. Images with an unreadable text are skipped.
    """
    if random.random()>p:
        return []

    return_list = []
    for i, event in enumerate(events_with_pil):
        event = disturb_eventWithPil(crop_to_text(event), p_double_border=0.5)
        if text_contrast(event) < MIN_TEXT_CONTRAST:
            logger.debug(f'{vid_name}, {timestamp} : unreadable small image skipped')
            continue
        save_path = join(image_save_path, f'{vid_name}_s{sub_id}_t{timestamp}_e{i}.png')
        event.image.save(save_path)
        return_list.append(dataset_image(
            image_path=abspath(save_path),
            event_list=event.events,
            test=is_test
        ))
    return return_list

def big_images_to_dataset(
        events_with_pil:eventWithPilList,
        dataset_path: str, image_save_path: str,
        vid_name: str, sub_id: int, timestamp: float,
        p:float = 0.2,
        is_test:bool = False,
    ) -> list[dataset_image]:
    """Generates and saves a dataset image from subtitle events.

    Combines multiple subtitle events with their transparent PIL images,
    optionally rescales the final image and bounding boxes, then saves it
    to disk for dataset creation.

    Args:
        events_with_pil (eventWithPilList): List of subtitle events with PIL images.
        dataset_path (str): Root dataset directory.
        image_save_path (str): Directory where the generated image will be saved.
        vid_name (str): Video name identifier.
        sub_id (int): Subtitle sequence ID.
        timestamp (float): Video timestamp of the events.
        p (float, optional): Base probability of skipping an image; the more events 
            in the frame, the lower the chance of being skipped. Defaults to 0.2.

    Returns:
        list[dataset_image]: List containing one dataset image entry or empty if skipped.
    """
    if random.random() > 1 - (1 - p)**(len(events_with_pil) * 1.5):
        # more event in the frame = more chance
        return []
    
    save_path = join(image_save_path, f'{vid_name}_s{sub_id}_t{timestamp}_full.png')

    return_list: list[FrameToBoxEvent] = []
    for event in events_with_pil:
        return_list += event.events
    
    events_with_pil.to_pil(show_boxes=False).save(save_path)

    return [dataset_image(image_path=abspath(save_path), event_list=return_list, test=is_test)]



    
