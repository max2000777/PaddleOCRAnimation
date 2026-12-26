import math
import subprocess
from io import BytesIO
from os.path import abspath

import cv2
from PIL import Image

# Up to this distance, decoding forward is cheaper than seeking back to the previous keyframe
MAX_FORWARD_FRAMES = 60


def _open_capture(path: str) -> cv2.VideoCapture:
    """Open a video with a single decoding thread."""
    # By default OpenCV uses one thread per core, which decode many frames after the wanted one for nothing
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])


def can_opencv_decode(path: str) -> bool:
    """Tell if OpenCV can decode a video, by reading its first frame.

    Opening the video is not enough: the OpenCV wheels open AV1 without error but cannot decode it.

    Args:
        path (str): Path to the video.
    """
    capture = _open_capture(path)
    try:
        return capture.grab()
    finally:
        capture.release()


class FrameReader:
    """Read several frames of a video, without its subtitles.

    A frame can only be decoded from the previous keyframe. Reading close timestamps in ascending
    order with the same reader avoids decoding the same part of the video several times.

    A reader must not be shared between threads.

    Args:
        path (str): Path to the video.
        use_opencv (bool, optional): Set to False to always use ffmpeg, when OpenCV is known to be
            unable to decode the video (see `can_opencv_decode`). Defaults to True.

    Raises:
        IOError: If OpenCV cannot open the file.
    """

    def __init__(self, path: str, use_opencv: bool = True):
        self.path = path
        self._capture = _open_capture(path) if use_opencv else None
        if self._capture is not None and not self._capture.isOpened():
            raise IOError(f"Impossible d'ouvrir la vidéo : {path}")
        self._position_ms = -math.inf

    def __enter__(self) -> 'FrameReader':
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        """Release the video."""
        if self._capture is not None:
            self._capture.release()

    def read(self, timestamp: float) -> Image.Image:
        """Return the frame shown at a given time, in RGBA.

        Args:
            timestamp (float): Time in seconds.

        Raises:
            ValueError: If neither OpenCV nor ffmpeg can read the frame.
        """
        if self._capture is not None and self._go_to(timestamp):
            decoded, frame = self._capture.retrieve()
            if decoded:
                return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
        return self._read_with_ffmpeg(timestamp)

    def _go_to(self, timestamp: float) -> bool:
        """Decode the video until the frame shown at a given time.

        Args:
            timestamp (float): Time in seconds.

        Returns:
            bool: False if OpenCV cannot decode this frame.
        """
        frame_ms = 1000 / self._capture.get(cv2.CAP_PROP_FPS)
        frame_index = round(timestamp * 1000 / frame_ms)
        target_ms = frame_index * frame_ms
        # Half a frame of margin, because MKV timestamps are rounded to the millisecond
        margin_ms = frame_ms / 2

        if not -margin_ms <= target_ms - self._position_ms <= MAX_FORWARD_FRAMES * frame_ms:
            if not self._seek(frame_index):
                return False
            # With a variable frame rate, OpenCV can seek far after the wanted time
            while self._position_ms > target_ms + margin_ms and frame_index > 0:
                frame_index = max(0, frame_index - math.ceil((self._position_ms - target_ms) / frame_ms))
                if not self._seek(frame_index):
                    return False

        while self._position_ms < target_ms - margin_ms:
            if not self._grab():
                return False
        return True

    def _seek(self, frame_index: int) -> bool:
        """Decode the frame at an index, which is only approximate with a variable frame rate."""
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        return self._grab()

    def _grab(self) -> bool:
        """Decode the next frame and update the position, unknown after a failure."""
        decoded = self._capture.grab()
        self._position_ms = self._capture.get(cv2.CAP_PROP_POS_MSEC) if decoded else -math.inf
        return decoded

    def _read_with_ffmpeg(self, timestamp: float) -> Image.Image:
        """Read a frame with ffmpeg, slower than OpenCV but able to decode more codecs.

        Args:
            timestamp (float): Time in seconds.

        Raises:
            ValueError: If ffmpeg cannot read the frame either.
        """
        # 2 threads: the dataset generation already extracts many frames in parallel
        command = [
            "ffmpeg", "-v", "error", "-threads", "2", "-ss", str(timestamp), "-i", abspath(self.path),
            "-map", "0:v:0", "-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "-"
        ]
        result = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL)
        if result.returncode != 0 or not result.stdout:
            raise ValueError(
                f"Impossible de lire la frame {timestamp} : {result.stderr.decode('utf-8', 'replace').strip()}"
            )
        return Image.open(BytesIO(result.stdout)).convert("RGBA")
