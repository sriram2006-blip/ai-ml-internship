"""Tool: object detection, reusing the OpenCV + YOLOv4-tiny detector from my earlier project."""
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2] / "object-detection-opencv"
sys.path.append(str(PROJECT))


class Vision:
    def __init__(self, folder=PROJECT / "model"):
        import detector
        files = [folder / n for n in ("yolov4-tiny.cfg", "yolov4-tiny.weights", "coco.names")]
        if not all(f.exists() for f in files):
            raise FileNotFoundError("YOLO files missing. Run: python detect.py fetch "
                                    "in object-detection-opencv.")
        self.module, self.model = detector, detector.Detector(*files)

    def annotate(self, image):
        """Return (picture with boxes, {label: how many}). `image` is a BGR NumPy array."""
        found, _ = self.model.detect(image)
        return self.module.draw(image, found), dict(Counter(d.label for d in found))

    def counts(self, image):
        return self.annotate(image)[1]
