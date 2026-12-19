"""Live video: read frames from a camera (or a video file) and detect objects in each."""
import os
import sys
import threading
import time
from collections import Counter

import cv2

from .vision import Vision

IDLE_SECONDS = 3  # release the camera if nobody asks for a frame for this long


class Live:
    def __init__(self, vision: Vision, source=0):
        self.vision, self.source = vision, source
        self.capture = None
        self.lock = threading.Lock()
        self.last_read = 0.0
        self.presence = vision.module.Presence()

    def _open(self):
        if sys.platform == "darwin":
            # macOS cannot show its permission box from a web app's background thread
            os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                "I could not open the camera. On a Mac, allow your terminal under System Settings > "
                "Privacy & Security > Camera. Running 'python detect.py camera' once in "
                "object-detection-opencv makes macOS ask.")
        self.capture = capture
        threading.Thread(target=self._close_when_idle, daemon=True).start()

    def _close_when_idle(self):
        while time.monotonic() - self.last_read < IDLE_SECONDS:
            time.sleep(0.5)
        self.close()

    def read(self):
        """Return (frame, frame with boxes, {label: count}, appeared, left)."""
        with self.lock:
            self.last_read = time.monotonic()
            if self.capture is None:
                self._open()
            ok, frame = self.capture.read()
            if not ok and isinstance(self.source, str):  # a video file: start again
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.capture.read()
            if not ok:
                raise RuntimeError("The camera stopped sending pictures.")
        found, _ = self.vision.model.detect(frame)
        counts = dict(Counter(d.label for d in found))
        appeared, left = self.presence.update(set(counts))
        return frame, self.vision.module.draw(frame, found), counts, appeared, left

    def close(self):
        with self.lock:
            if self.capture is not None:
                self.capture.release()
                self.capture = None
