import json
import random
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from ass import line
from PIL import Image

from PaddleOCRAnimation.dataset.detDataset import detDataset
from PaddleOCRAnimation.dataset.font_crops import create_font_crops
from PaddleOCRAnimation.dataset.utilis import font_lines
from PaddleOCRAnimation.dataset.utilis.font_lines import (
    BOX_SURROUNDINGS, FontLineTask, TextSource, draw_backgrounds, draw_font_line, group_backgrounds,
    read_dialogue_lines, read_text_sources,
)
from PaddleOCRAnimation.dataset.utilis.fonts import get_fonts
from PaddleOCRAnimation.dataset.utilis.languages import ImageOrigin, language_from_image_name, origin_from_image_name
from PaddleOCRAnimation.video.sub.DocumentPlus import DocumentPlus

SIZE = (960, 540)
FRENCH = ['Oui, je sais.', 'Je reviens demain', 'Attendez-moi ici']
ENGLISH = ['Yes, I know.', 'See you tomorrow']


def make_document(*events: tuple[str, str]) -> DocumentPlus:
    """Track of 960x540 with some (style, text) events."""
    document = DocumentPlus()
    document.info.set_data({'PlayResX': SIZE[0], 'PlayResY': SIZE[1]})
    document.styles.set_data([
        line.Style(name=name, fontname='Arial', fontsize=40, alignment=2, margin_v=30) for name in ('Main', 'Sign')
    ])
    document.events.set_data([
        line.Dialogue(start=timedelta(seconds=i), end=timedelta(seconds=i + 1), style=style, text=text)
        for i, (style, text) in enumerate(events)
    ])
    return document


def make_task(folder: Path, text: str = 'Oui, je sais.', color: str = 'navy', **changes) -> FontLineTask:
    background = folder / 'Show 01_s0_fre_t12.5.png'
    Image.new('RGBA', SIZE, color).save(background)
    return FontLineTask(**{
        'background': background, 'source': TextSource(text, 'eng', make_document()), 'output_dir': folder,
        'index': 7, 'seed': 0, 'font_group_weights': {'decorative': 1}, 'padding': (0.1, 0.1, 0.3, 0.1),
        'max_text_length': 60, 'replacements': {}, **changes
    })


@pytest.fixture
def dataset(tmp_path) -> detDataset:
    """Two videos, a French and an English track. The frames with text are red, the small ones lime."""
    images_dir, subs_dir = tmp_path / 'det_images', tmp_path / 'extracted_subs' / 'Show'
    images_dir.mkdir()
    subs_dir.mkdir(parents=True)
    box = [{'transcription': 'Oui', 'points': [[10, 10], [90, 10], [90, 40], [10, 40]]}]
    labels = []
    for video, track in (('Show 01', 's0_fre'), ('Show 02', 's3_eng')):
        for i, (size, color, annotations) in enumerate([
            (SIZE, 'navy', []), (SIZE, 'navy', []), (SIZE, 'red', box), ((960, 100), 'lime', []),
        ]):
            name = f'{video}_{track}_t{i}.5.png'
            Image.new('RGBA', size, color).save(images_dir / name)
            labels.append(f'{name}\t{json.dumps(annotations)}\n')
    for name, texts in (('Show 01_0_Full', FRENCH), ('Show 02_3_Dialogue', ENGLISH), ('Show 02_4_Unused', ['Nein'])):
        with open(subs_dir / f'{name}.ass', 'w', encoding='utf_8_sig') as f:
            make_document(*(('Main', text) for text in texts)).dump_file(f)
    (images_dir / 'labels.txt').write_text(''.join(labels), encoding='utf-8')
    return detDataset.make_dataset(str(images_dir / 'labels.txt'))


@pytest.mark.parametrize('name, expected', [
    ('Show_s1_x_s12_fre_t34.5_e0_1.png', ImageOrigin('Show_s1_x', 12, 'fre', 34.5)),
    ('Show_s0_eng_t7.png', ImageOrigin('Show', 0, 'eng', 7)),
    ('Show_s0_t7.png', None),
    ('0001.png', None),
])
def test_origin_from_image_name(name, expected):
    assert origin_from_image_name(f'text/{name}') == expected
    assert language_from_image_name(name) == (expected.language if expected else None)


def test_only_the_dialogue_lines_are_read():
    document = make_document(
        ('Main', r'{\i1}Oui{\i0},\N je\hsais.'), ('Main', r'{\an8}Encore'), ('Main', r'{\pos(1,2)}Panneau'),
        ('Main', r'{\k20}Ka{\k30}ra'), ('Main', r'{\p1}m 0 0 l 9 9'), ('Main', r'{\i1}'), ('Sign', 'Gare'),
    )
    document.events.append(line.Comment(style='Main', text='Note'))
    assert read_dialogue_lines(document) == ['Oui,', 'je sais.', 'Encore']
    assert read_dialogue_lines(make_document()) == []


def test_text_sources_have_the_language_of_their_track(dataset, tmp_path):
    names = [image['image_path'] for image in dataset.images]
    sources = read_text_sources(tmp_path / 'extracted_subs', names, max_text_length=16)
    assert {language: sorted(source.text for source in texts) for language, texts in sources.items()} == {
        'fre': sorted(set(FRENCH) - {'Je reviens demain'}), 'eng': sorted(ENGLISH)
    }


def test_a_track_without_its_main_style_is_ignored(dataset, tmp_path):
    path = tmp_path / 'extracted_subs' / 'Show' / 'Show 01_0_Full.ass'
    path.write_text(path.read_text(encoding='utf_8_sig').replace(',Main,,', ',Absent,,'), encoding='utf_8_sig')
    assert ',Absent,' in path.read_text(encoding='utf_8_sig')
    names = [image['image_path'] for image in dataset.images]
    assert set(read_text_sources(tmp_path / 'extracted_subs', names, max_text_length=23)) == {'eng'}


def test_backgrounds_are_shared_between_the_videos_and_used_once(dataset, tmp_path):
    paths = [tmp_path / 'det_images' / image['image_path'] for image in dataset.images if not image['annotations']]
    assert {video: len(frames) for video, frames in group_backgrounds(paths).items()} == {'Show 01': 2, 'Show 02': 2}

    videos = {'long': [Path(f'long{i}') for i in range(900)], 'short': [Path(f'short{i}') for i in range(100)]}
    drawn = draw_backgrounds(videos, 100, random.Random(0))
    assert len(set(drawn)) == 100
    assert 30 < sum(path in videos['short'] for path in drawn) < 70
    assert set(Counter(draw_backgrounds(videos, 2000, random.Random(0))).values()) == {2}
    with pytest.raises(ValueError, match='No image without text'):
        draw_backgrounds({'empty': []}, 1, random.Random(0))


def test_font_line_is_inside_its_box(tmp_path, monkeypatch):
    monkeypatch.setattr(font_lines, 'add_random_noise', lambda image: image)
    monkeypatch.setattr(font_lines, 'degrade_quality', lambda image, events, resolution: (image, events))
    fonts = set()
    for seed in range(12):
        image = draw_font_line(make_task(tmp_path, seed=seed))
        (event,) = image.event_list
        fonts.add(event.style.font)
        path = Path(image.image_path)
        assert path.name == f'Show 01_s0_eng_t12.5_font7_{event.style.font}.png'

        with Image.open(path) as saved:
            changed = np.abs(np.asarray(saved).astype(int) - (0, 0, 128)).max(axis=2) > 0
        left, top, right, bottom = event.Boxes.get_bounding_box()
        assert max(left, top, changed.shape[1] - right, changed.shape[0] - bottom) <= BOX_SURROUNDINGS
        assert changed[top:bottom, left:right].any()
        # the shadow and the outline of the style can go a little further than the text
        changed[max(0, top - 4):bottom + 4, max(0, left - 4):right + 4] = False
        assert not changed.any()
    assert len(fonts) > 3 and fonts <= set(get_fonts()['decorative'])


def test_unusable_font_lines_are_refused(tmp_path):
    assert draw_font_line(make_task(tmp_path, max_text_length=1)) is None
    # libass cuts it in two lines
    assert draw_font_line(make_task(tmp_path, text='un texte bien trop long ' * 5, max_text_length=500)) is None


def test_the_length_is_the_one_of_the_final_label(tmp_path, monkeypatch):
    monkeypatch.setattr(font_lines, 'disturb_text', lambda events, **_: events)
    task = {'text': 'Oui…', 'max_text_length': 4}
    assert draw_font_line(make_task(tmp_path, **task)) is not None
    assert draw_font_line(make_task(tmp_path, **task, replacements={'…': '...'})) is None


def test_create_font_crops(dataset, tmp_path):
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    results = []
    for name in ('a', 'b'):
        random.seed(3)
        output_txt = tmp_path / name / 'recTrain_polices.txt'
        count = create_font_crops(
            det_dataset=dataset, subs_dir=tmp_path / 'extracted_subs', output_txt=output_txt, count=24,
            font_group_weights={'decorative': 1}, language_weights={'fre': 0.5, 'eng': 0.5},
            replacements={'…': '...'}, n_processes=2,
        )
        assert count == 24
        assert sorted(path.name for path in output_txt.parent.iterdir()) == ['recTrain_polices', 'recTrain_polices.txt']
        results.append({path.relative_to(tmp_path / name): path.read_bytes()
                        for path in output_txt.parent.rglob('*') if path.is_file()})
    assert results[0] == results[1]
    assert {path: path.read_bytes() for path in before} == before

    labels = [text.split('\t') for text in output_txt.read_text(encoding='utf-8').splitlines()]
    assert len({path for path, _ in labels}) == 24
    assert all(0 < len(text) <= 23 and '…' not in text for _, text in labels)
    assert {language_from_image_name(path) for path, _ in labels} == {'fre', 'eng'}
    for path, _ in labels:
        with Image.open(output_txt.parent / path) as crop:
            red, green, blue = np.median(np.asarray(crop.convert('RGB')).reshape(-1, 3), axis=0)
        # neither the red frames, which have a text, nor the lime ones, which are too small
        assert not (red > 200 and green < 60 and blue < 60) and not (green > 200 and red < 60 and blue < 60)

    with pytest.raises(FileExistsError):
        create_font_crops(dataset, tmp_path / 'extracted_subs', output_txt, count=1)


@pytest.mark.parametrize('arguments, message', [
    ({'font_group_weights': {'calligraphy': 1}}, 'calligraphy'),
    ({'language_weights': {'fre': 0.5, 'ger': 0.5}}, 'ger'),
])
def test_wrong_weights_are_refused(dataset, tmp_path, arguments, message):
    with pytest.raises(ValueError, match=message):
        create_font_crops(dataset, tmp_path / 'extracted_subs', tmp_path / 'rec.txt', count=1, **arguments)
    assert not (tmp_path / 'rec.txt').exists()
