import random
import subprocess
from datetime import timedelta
from pathlib import Path

import pytest
from ass import line

from PaddleOCRAnimation.dataset import create_dataset
from PaddleOCRAnimation.dataset.utilis import disturb, languages
from PaddleOCRAnimation.dataset.utilis.languages import (
    check_secondary_languages, image_stem, language_from_image_name, plan_languages
)
from PaddleOCRAnimation.dataset.utilis.mosaic import FRAME_NAME
from PaddleOCRAnimation.video.Video import NoCorrectSubFound, Video

VIDEO = Path(__file__).parent.parent / 'examples' / 'data' / 'testVidExtrait.mkv'


def make_video(*tracks, duration=100.0) -> Video:
    """Video with the given (language, title, fps) text tracks."""
    return Video(path='fake.mkv', taille=(1, 1), duree=duration, sous_titres=[
        {'index': i, 'id_sub': i, 'langage': language, 'title': title, 'codec': 'ass', 'nb_frames': 0, 'fps': fps,
         'is_extarnal': False}
        for i, (language, title, fps) in enumerate(tracks)
    ])


@pytest.fixture
def fake_videos(monkeypatch):
    def install(videos: dict[str, Video | None]) -> list[Path]:
        def open_video(path):
            if videos[path.name] is None:
                raise RuntimeError('broken file')
            return videos[path.name]
        monkeypatch.setattr(languages.Video, 'make_video', open_video)
        return [Path(name) for name in videos]
    return install


@pytest.mark.parametrize('title', ['Signs & Songs', 'Signs/Songs [9volt]', 'S&S', 'French Forced'])
def test_incomplete_tracks_are_a_last_resort(title):
    video = make_video(('eng', title, 0.5), ('eng', 'Dialogue', 0.2))
    assert [track['title'] for track in video.find_sub_tracks('eng')] == ['Dialogue']
    alone = make_video(('eng', title, 0.5))
    assert alone.choose_sub_track('eng') == (0, title)
    assert alone.find_sub_tracks('eng', strict=True) == []
    with pytest.raises(NoCorrectSubFound):
        alone.choose_sub_track('eng', strict=True)


def test_track_with_an_unknown_size_is_kept_when_alone():
    video = make_video(('eng', 'English', 0), ('eng', 'Signs', 0.1))
    assert [track['title'] for track in video.find_sub_tracks('eng', strict=True)] == ['English']


def test_image_names():
    stem = image_stem('[Group] Show_s1 - 02', 4, 12.345, 'eng')
    for name in (f'{stem}.png', f'{stem}_full.png', f'{stem}_e0.png', f'text/{stem}_e0_1.png'):
        assert language_from_image_name(name) == 'eng'
    assert language_from_image_name('Show_s4_t12.345_e0_1.png') is None
    assert language_from_image_name('vobsub_0001.png') is None


def test_mosaics_find_the_episode_with_or_without_language():
    for language in (None, 'fre', 'eng'):
        assert FRAME_NAME.fullmatch(image_stem('Show - 01', 4, 12.345, language) + '.png')['episode'] == 'Show - 01'


@pytest.mark.parametrize('shares', [{'fre': 0.1}, {'eng': 0}, {'eng': 1.0}, {'eng': 0.6, 'ger': 0.4}])
def test_wrong_shares_are_refused(shares):
    with pytest.raises(ValueError):
        check_secondary_languages('fre', shares)


def test_wrong_shares_do_not_create_any_directory(tmp_path):
    with pytest.raises(ValueError):
        create_dataset.create_ocr_dataset(tmp_path, dataset_path=tmp_path / 'dataset', secondary_languages={'eng': 2})
    assert not (tmp_path / 'dataset').exists()


def test_videos_with_english_compensate_for_the_others(fake_videos):
    paths = fake_videos({
        'both.mkv': make_video(('fre', '', 1), ('eng', '', 1), duration=100),
        'french.mkv': make_video(('fre', '', 1), duration=300),
        'signs.mkv': make_video(('fre', '', 1), ('eng', 'Signs & Songs', 1), duration=100),
        'english.mkv': make_video(('eng', '', 1), duration=1000),
        'broken.mkv': None,
    })
    assert plan_languages(paths, 'fre', {'eng': 0.15}) == {Path('both.mkv'): {'eng': pytest.approx(0.75)}}


def test_share_that_cannot_be_reached(fake_videos, caplog):
    paths = fake_videos({
        'both.mkv': make_video(('fre', '', 1), ('eng', '', 1), ('ger', '', 1)),
        'french.mkv': make_video(('fre', '', 1), duration=900),
    })
    plan = plan_languages(paths, 'fre', {'eng': 0.3, 'ger': 0.1})
    assert plan == {Path('both.mkv'): {'eng': pytest.approx(0.75), 'ger': pytest.approx(0.25)}}
    assert 'Not enough videos with eng' in caplog.text


def test_no_secondary_language_does_not_open_the_videos(monkeypatch):
    monkeypatch.setattr(languages.Video, 'make_video', lambda path: pytest.fail('opened'))
    assert plan_languages([Path('a.mkv')], 'fre', {}) == {}


def disturbed_texts(language: str) -> list[str]:
    texts = []
    for _ in range(150):
        event = line.Dialogue(text="I'll go!", start=timedelta(0), end=timedelta(seconds=2))
        texts.append(disturb.disturb_text([event], timestamp=1.0, language=language)[0].text)
    return texts


def test_french_words_are_only_added_to_french():
    random.seed(0)
    accents = set('âîôêûàéèÂÎÔÊÛÀÉÈ')
    english, french = disturbed_texts('eng'), disturbed_texts('fre')
    # a single accented letter can still be added, but never a French word
    assert not any(len(word) > 1 and accents & set(word) for text in english for word in text.split())
    assert not any('ouais' in text.lower() or ' !' in text or ' ?' in text for text in english)
    assert any(len(word) > 1 and accents & set(word) for text in french for word in text.split())


def test_dataset_with_two_languages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sources = tmp_path / 'videos'
    sources.mkdir()
    # the second French track becomes an English one
    subprocess.run([
        'ffmpeg', '-v', 'error', '-i', str(VIDEO), '-map', '0', '-c', 'copy', '-metadata:s:s:1', 'language=eng',
        str(sources / 'episode.mkv')
    ], check=True)
    dataset = tmp_path / 'dataset'
    create_dataset.create_ocr_dataset(
        sources, dataset_path=dataset, p_timing=0.1, padding=0.1, secondary_languages={'eng': 0.5}
    )
    labels = (dataset / 'det_images' / 'detImages_text.txt').read_text(encoding='utf-8').splitlines()
    assert {language_from_image_name(label.split('\t')[0]) for label in labels} == {'fre', 'eng'}
    metadata = (dataset / 'dataset_metadata.txt').read_text(encoding='utf-8')
    assert 'Secondary language: eng (50.0% wanted)' in metadata
    assert 'Images with fre text' in metadata and 'Images with eng text' in metadata
