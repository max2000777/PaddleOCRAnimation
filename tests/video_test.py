from pathlib import Path
from shutil import rmtree

import cv2
import numpy as np
from PIL import Image

from video_capture_proxy import VideoCaptureProxy

vid_path = Path(__file__).parent.parent /'examples'/'data'/'testVidExtrait.mkv'
temp_folder_path = Path(__file__).parent /'tmp'

from PaddleOCRAnimation.video.Video import Video
from PaddleOCRAnimation.video.sub.RendererClean import Context, Renderer

def initialise_video() -> tuple[Video, Context, Renderer]:
    if temp_folder_path.exists():
        rmtree(temp_folder_path)

    vid = Video.make_video(vid_path)
    attachement_path= Path(__file__).parent/'tmp'/'attachement'
    vid.dumpAtachement(dossier=str(attachement_path))
    vid.extractSub(0, str(Path(__file__).parent/'tmp'/'subtest'))
    SIZE = (1920, 1080)
    ctx = Context()
    ctx.fonts_dir = str(attachement_path).encode('utf-8')
    r = ctx.make_renderer()
    r.set_fonts(fontconfig_config="\0")
    r.set_all_sizes(SIZE)
    return vid, ctx, r

def test_make_video():
    vid = Video.make_video(vid_path)
    print(str(Path(__file__).parent))
    assert vid.duree==43.057, "the test vid is about 43 sec long"

def test_extractSub():
    if temp_folder_path.exists():
        rmtree(temp_folder_path)

    vid = Video.make_video(vid_path)
    vid.extractSub(0, str(Path(__file__).parent/'tmp'/'subtest'))
    subpath=Path(__file__).parent/'tmp'/'subtest.ass'
    assert vid.extracted_sub_path[0]== str(subpath), "The subpath should be registered"
    assert subpath.exists(), "the subfile should be extracted"

def test_extract_extarnal_srt_sub():
    if temp_folder_path.exists():
        rmtree(temp_folder_path)

    vid = Video.make_video(vid_path)
    assert len(vid.sous_titres) == 3, "the video should have 3 sub track (2 internal and 1 external)"
    assert vid.sous_titres[2]['is_extarnal']
    vid.extractSub(2, str(Path(__file__).parent/'tmp'/'subtest'))
    subpath=Path(__file__).parent/'tmp'/'subtest.ass'
    assert subpath.exists(), "the external srt sub should be copied and converted to .ass format"

def test_dump_attachement():
    if temp_folder_path.exists():
        rmtree(temp_folder_path)

    vid = Video.make_video(vid_path)
    attachement_path= Path(__file__).parent/'tmp'/'attachement'
    vid.dumpAtachement(dossier=str(attachement_path))
    assert vid.attachement_path == str(attachement_path), 'the attachement path should be registered'

    font_path = attachement_path/'MyriadPro-Semibold.ttf'

    assert font_path.exists(), 'The font should be extracted'

def test_initialise_function():
    vid, ctx, r = initialise_video()
    assert isinstance(vid, Video) and isinstance(ctx, Context) and isinstance(r, Renderer)

def test_extract_frame_as_pil():
    vid, ctx, r = initialise_video()
    image = vid.extract_frame_as_pil(timestamp=26)
    assert image.size == (1920, 1080)

def test_get_subtitle_boxes():
    vid, ctx, r = initialise_video()
    event_list = vid.get_subtitle_boxes(
        timestamp=26,
        SIZE=(0, 0),
        renderer=r,
        context=ctx,
        piste=0,
        multiline=False,
        padding=(0, 0, 0, 0)
    )

    assert str(event_list[3].events[1].Boxes) == '[[0, 72], [861, 72], [861, 132], [0, 132]]'
    assert isinstance(event_list[2].image, Image.Image)

def test_eventWithPilList_topil():
    vid, ctx, r = initialise_video()
    event_list = vid.get_subtitle_boxes(
        timestamp=26,
        SIZE=(1920, 1080),
        renderer=r,
        context=ctx,
        piste=0,
        multiline=False
    )

    assert isinstance(event_list.to_pil(), Image.Image)
    assert event_list.to_pil().size == (1920, 1080)

def test_add_padding():
    vid, ctx, r = initialise_video()
    event_list = vid.get_subtitle_boxes(
        timestamp=26.1,
        SIZE=(0, 0),
        renderer=r,
        context=ctx,
        piste=0,
        multiline=False,
        padding=(0, 0, 0, 0)
    )
    padding = (10, 33, 44, 55)

    assert event_list[1].image.size == (621, 61)
    assert event_list[1].events[0].Boxes.full_box == [[2, 3], [609, 3], [609, 42], [2, 42]]

    event_list[1].add_padding(padding=padding)

    assert event_list[1].image.size == (621+10+44, 61+33+55)
    assert event_list[1].events[0].Boxes.full_box == [[12, 36], [619, 36], [619, 75], [12, 75]]

def test_crop():
    vid, ctx, r = initialise_video()
    event_list = vid.get_subtitle_boxes(
        timestamp=26.1,
        SIZE=(1920, 1080),
        renderer=r,
        context=ctx,
        piste=0,
        multiline=False,
        padding=(0, 0, 0, 0)
    )
    padding = (-10, 33, -44, -170)

    assert len(event_list[3].events) == 2
    assert event_list[2].events[1].Boxes.full_box == [[249, 875], [694, 875], [694, 914], [249, 914]]
    
    event_list.add_padding(padding)

    assert len(event_list[3].events) == 1, "One event should be removed with the cropping"
    assert event_list[2].events[1].Boxes.full_box == [[239, 908], [684, 908], [684, 943], [239, 943]]


def test_choose_sub_track():
    vid, ctx, r = initialise_video()
    assert len(vid.sous_titres) ==3, 'the test video should have 3 sub tracks'

    i, name = vid.choose_sub_track()
    assert type(i) == int
    assert (i==1 and name == 'Edits') or (name == 'Complets' and i ==0) or (i == 2 and name == 'testVidExtrait.fr.srt')


def test_crop_image():
    from PaddleOCRAnimation.dataset.utilis.disturb import crop_image
    vid, ctx, r = initialise_video()
    im = vid.extract_frame_as_pil(8)
    events = vid.get_subtitle_boxes(timestamp=8, context=ctx, renderer=r, piste=0)

    l = len(events)

    im, events = crop_image(image= im, event_list=events, p_cut_h=1)

    assert len(events) != l, "The crop should remove some events"

def test_add_black_band():
    from PaddleOCRAnimation.dataset.utilis.disturb import add_black_band
    vid, ctx, r = initialise_video()
    im = vid.extract_frame_as_pil(8)
    events = vid.get_subtitle_boxes(timestamp=8, context=ctx, renderer=r, piste=0)

    w, h = im.size

    im, events = add_black_band(img= im, event_list=events, p=1)
    assert w != im.size[0], "The add should increse the size"

def test_extract_frame_falls_back_to_ffmpeg(monkeypatch):
    vid = Video.make_video(vid_path)
    expected = vid.extract_frame_as_pil(26).convert("RGB")

    class UnreadableVideo(VideoCaptureProxy):
        def grab(self):
            return False

    monkeypatch.setattr(cv2, "VideoCapture", UnreadableVideo)
    image = vid.extract_frame_as_pil(26)
    assert image.mode == "RGBA"
    assert image.size == expected.size
    # same frame; the colors differ a little, OpenCV ignores the BT.709 tag of the video
    gray, expected_gray = (np.asarray(im.convert("L"), dtype=float).ravel() for im in (image, expected))
    assert np.corrcoef(gray, expected_gray)[0, 1] > 0.99
