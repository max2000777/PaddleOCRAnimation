import numpy as np
import pytest

from PaddleOCRAnimation.video.sub.vobsub2png import vobsub2png, vobsubpng_to_eventWithPilList
from pathlib import Path
from shutil import rmtree

def test_vobsub2png():
    sub_path = Path(__file__).parent.parent/'examples'/'data'/'subs'/'tiny.idx'
    output_path = Path(__file__).parent/'tmp'/'vobsub2png_results'
    if output_path.exists():
        rmtree(output_path)
    
    vobsub2png(
        idx_path=str(sub_path),
        outputdir=str(output_path)
    )
    index_path = output_path / 'index.json'
    last_image_path = output_path / '0000.png'

    assert index_path.exists()
    assert last_image_path.exists()
    rmtree(output_path)

def test_vobsubpng_to_eventWithPilList():
    idx_path = Path(__file__).parent.parent/'examples'/'data'/'subs'/'tiny.idx'
    str_path= Path(__file__).parent.parent/'examples'/'data'/'subs'/'tiny.srt'
    output_path = Path(__file__).parent/'tmp'/'vobsub2png_results'
    if output_path.exists():
        rmtree(output_path)
    
    vobsub2png(
        idx_path=str(idx_path),
        outputdir=str(output_path)
    )

    b = vobsubpng_to_eventWithPilList(
        path_to_sub=str_path,
        path_to_vobsubpng_folder=output_path
    )
    assert len(b)==1
    assert b[0].events[0].Event.text == ','


def test_vobsubpng_ratio_padding_and_border(tmp_path):
    subs = Path(__file__).parent.parent/'examples'/'data'/'subs'
    vobsub2png(idx_path=str(subs/'tiny.idx'), outputdir=str(tmp_path))

    def boxes(p_border):
        event = vobsubpng_to_eventWithPilList(
            path_to_sub=subs/'tiny.srt', path_to_vobsubpng_folder=tmp_path, multiline=False,
            padding=0.1, p_CreateDoubleBorder=p_border, p_crop_png=0,
            p_isolated_colors=0
        )[0].events[0]
        return event.Boxes.full_box, event.baseline_Boxes.full_box

    # both boxes must follow the 20 px border added around the image
    for without_border, with_border in zip(boxes(0), boxes(1)):
        assert with_border == [[x + 20, y + 20] for x, y in without_border]


@pytest.mark.parametrize('p_isolated_colors', [0, 1])
@pytest.mark.parametrize('name, n_images', [('Ep01v2_(E0EE8D27)', 334), ('Ep11_(6B10AE3A)', 283)])
def test_corrected_vobsub(tmp_path, name, n_images, p_isolated_colors):
    base = Path(__file__).parent.parent/'examples'/'data'/'subs'/f'[Exiled-Destiny]_Yugo_The_Negotiator_{name}_track5_[eng]'
    vobsub2png(idx_path=f'{base}.idx', outputdir=str(tmp_path))
    events = vobsubpng_to_eventWithPilList(
        path_to_vobsubpng_folder=tmp_path, path_to_sub=f'{base}.srt', multiline=False, padding=0.1,
        p_crop_png=0, p_isolated_colors=p_isolated_colors
    )
    # an image is skipped when its number of lines is not the one of the text
    assert len(events) == n_images
    for event in events:
        assert event.events
        for line in event.events:
            # the first letter is close to the left side of the box, and the last one to the right side
            left, top, right, bottom = line.Boxes.get_bounding_box()
            pixels = np.asarray(event.image.crop((left, top, right, bottom)).convert('RGB')).astype(int)
            columns = np.flatnonzero(np.ptp(pixels.max(axis=2), axis=0) > 100)
            assert columns[0] < 15 and right - left - columns[-1] < 15, line.Event.text
