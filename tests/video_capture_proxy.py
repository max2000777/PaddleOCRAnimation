import cv2

_VideoCapture = cv2.VideoCapture


class VideoCaptureProxy:
    """Stand-in for cv2.VideoCapture, to override some of its methods in a test.

    Subclassing cv2.VideoCapture corrupts the memory and randomly crashes Python later on.
    """

    def __init__(self, *args):
        self.capture = _VideoCapture(*args)

    def __getattr__(self, name):
        return getattr(self.capture, name)
