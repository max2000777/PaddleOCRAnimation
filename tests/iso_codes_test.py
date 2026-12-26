import pytest

from PaddleOCRAnimation.video.iso_codes import iso_639_2t_to_2b, iso_639_dict, language_from_filename

def test_iso_639_dict():
    assert iso_639_dict['fr'] == 'fre'

def test_second_codes_lead_to_known_languages():
    assert set(iso_639_2t_to_2b.values()) <= set(iso_639_dict.values())

@pytest.mark.parametrize("filename, language", [
    ("episode.fr.srt", "fre"),
    ("episode.OCR.fre.srt", "fre"),
    ("episode.fra.ass", "fre"),
    ("episode.eng.srt", "eng"),
    ("episode.srt", "inconnu"),
    ("episode.xyz.srt", "inconnu"),
    ("episode.fre.txt", "inconnu"),
])
def test_language_from_filename(filename, language):
    assert language_from_filename(filename) == language
