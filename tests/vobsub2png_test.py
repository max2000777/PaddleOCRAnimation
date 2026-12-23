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
            padding=0.1, p_CreateDoubleBorder=p_border, p_crop_png=0
        )[0].events[0]
        return event.Boxes.full_box, event.baseline_Boxes.full_box

    # both boxes must follow the 20 px border added around the image
    for without_border, with_border in zip(boxes(0), boxes(1)):
        assert with_border == [[x + 20, y + 20] for x, y in without_border]
