import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from PaddleOCRAnimation.dataset.utilis import create_dataset_utilis
from PaddleOCRAnimation.video import frame_reader
from PaddleOCRAnimation.video.frame_reader import FrameReader, can_opencv_decode
from video_capture_proxy import VideoCaptureProxy

VIDEO = str(Path(__file__).parent.parent / 'examples' / 'data' / 'testVidExtrait.mkv')


def read_directly(path: str, timestamp: float) -> np.ndarray:
    """Read a frame with a plain OpenCV seek, without FrameReader."""
    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp * capture.get(cv2.CAP_PROP_FPS)))
    decoded, frame = capture.read()
    capture.release()
    assert decoded
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)


@pytest.fixture
def seeks(monkeypatch) -> list[float]:
    """Record the seeks made by the readers."""
    recorded = []

    class RecordingCapture(VideoCaptureProxy):
        def set(self, prop, value):
            recorded.append(value)
            return self.capture.set(prop, value)

    monkeypatch.setattr(frame_reader.cv2, "VideoCapture", RecordingCapture)
    return recorded


@pytest.mark.parametrize("timestamps", [
    [5.0, 5.3, 6.9, 7.0],       # close: decoded forward
    [5.0, 5.001, 5.0],          # same frame several times
    [2.0, 25.0, 10.0, 10.5],    # far and backward: seeks needed
])
def test_reader_returns_the_same_frames_as_a_direct_seek(timestamps):
    with FrameReader(VIDEO) as reader:
        for timestamp in timestamps:
            assert np.array_equal(np.asarray(reader.read(timestamp)), read_directly(VIDEO, timestamp))


def test_close_timestamps_need_a_single_seek(seeks):
    with FrameReader(VIDEO) as reader:
        for timestamp in (5.0, 5.0, 5.3, 6.9):
            reader.read(timestamp)
        assert len(seeks) == 1
        reader.read(25.0)
        assert len(seeks) == 2


def test_variable_frame_rate_follows_the_timestamps(tmp_path):
    # 2 s at 10 fps then 2 s at 30 fps, the gray level gives the time
    path = str(tmp_path / "vfr.mkv")
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=30:d=4,format=gray",
        "-vf", r"geq=lum='50*T',select='gte(t\,2)+not(mod(n\,3))'",
        "-fps_mode", "vfr", "-c:v", "ffv1", path
    ], check=True)
    with FrameReader(path) as reader:
        for timestamp in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
            level = np.asarray(reader.read(timestamp).convert("L")).mean()
            assert abs(level / 50 - timestamp) < 0.06


def test_can_opencv_decode(tmp_path):
    assert can_opencv_decode(VIDEO)
    not_a_video = tmp_path / "fake.mkv"
    not_a_video.write_text("not a video")
    assert not can_opencv_decode(str(not_a_video))


def test_reader_without_opencv_uses_ffmpeg(monkeypatch):
    def no_opencv(*_):
        raise AssertionError("OpenCV must not be used")

    monkeypatch.setattr(frame_reader.cv2, "VideoCapture", no_opencv)
    with FrameReader(VIDEO, use_opencv=False) as reader:
        assert reader.read(5.0).mode == "RGBA"


def test_failed_timing_does_not_stop_its_batch(monkeypatch):
    class FakeVideo:
        path = VIDEO

        def copy(self, timing, doc_id):
            return self

    def fake_timing_to_dataset(timing_sec, **_):
        if timing_sec == 2.0:
            raise ValueError("broken timing")
        return [timing_sec]

    monkeypatch.setattr(create_dataset_utilis, "timing_to_dataset", fake_timing_to_dataset)
    track = create_dataset_utilis.SelectedTrack(sub_id=0, language="fre", dominant_style="Default")
    timings = [(1.0, track), (2.0, track), (3.0, track)]
    assert create_dataset_utilis.timings_to_dataset(timings, vid=FakeVideo()) == [1.0, 3.0]
