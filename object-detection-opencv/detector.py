"""
detector.py - The object detection logic (no printing, no command line here).

The model is YOLOv4-tiny, a neural network that was trained on the COCO
dataset (80 everyday object types). OpenCV loads it and runs it.

How one image becomes boxes:
  1. RESIZE   the image is squeezed to 416 x 416 and scaled to 0..1 (a "blob")
  2. NETWORK  layers of filters look for patterns: edges first, then textures,
              then parts (wheel, face), then whole objects
  3. GRIDS    the network answers on two grids, a coarse 13x13 one (big objects)
              and a finer 26x26 one (small objects). Every grid cell proposes
              3 boxes, so there are 3 x (13x13 + 26x26) = 2535 candidates
  4. SCORE    each candidate gets   confidence = "is there an object?" x "which class?"
  5. FILTER   candidates below the confidence limit are dropped
  6. NMS      many boxes land on the same object, so Non-Maximum Suppression
              keeps the best one and drops boxes that overlap it too much
"""
from dataclasses import dataclass

import cv2
import numpy as np

INPUT_SIZE = 416


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple      # (x, y, width, height) in pixels of the ORIGINAL image
    grid: int       # 13 = coarse grid (large objects), 26 = fine grid (small objects)


def iou(a, b):
    """Overlap of two boxes (x, y, w, h): 0 = apart, 1 = identical."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = min(ax2, bx2) - max(a[0], b[0])
    h = min(ay2, by2) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


class Detector:
    def __init__(self, cfg, weights, names):
        with open(names) as f:
            self.labels = [line.strip() for line in f if line.strip()]
        self.net = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
        self.output_names = self.net.getUnconnectedOutLayersNames()

    def blob(self, image):
        return cv2.dnn.blobFromImage(image, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE),
                                     swapRB=True, crop=False)

    def detect(self, image, conf_limit=0.4, nms_limit=0.4):
        """Return (detections, stats). `stats` counts the candidates at each step."""
        height, width = image.shape[:2]
        self.net.setInput(self.blob(image))
        outputs = self.net.forward(self.output_names)

        boxes, scores, class_ids, grids = [], [], [], []
        total = 0
        for out in outputs:
            total += len(out)
            grid = int(round((len(out) / 3) ** 0.5))     # 3 boxes per cell
            class_scores = out[:, 5:]
            ids = class_scores.argmax(axis=1)
            confidence = out[:, 4] * class_scores[np.arange(len(out)), ids]
            for row in np.flatnonzero(confidence >= conf_limit):
                cx, cy, w, h = out[row, :4] * np.array([width, height, width, height])
                boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
                scores.append(float(confidence[row]))
                class_ids.append(int(ids[row]))
                grids.append(grid)

        kept = []
        if boxes:
            kept = np.array(cv2.dnn.NMSBoxesBatched(boxes, scores, class_ids,
                                                    conf_limit, nms_limit)).flatten()
        detections = [Detection(self.labels[class_ids[i]], scores[i], tuple(boxes[i]), grids[i])
                      for i in kept]
        detections.sort(key=lambda d: -d.confidence)
        stats = {"candidates": total, "above_confidence": len(boxes), "after_nms": len(detections)}
        return detections, stats

    def feature_maps(self, image, layer):
        """What one inner layer 'sees': an array (channels, height, width)."""
        self.net.setInput(self.blob(image))
        return self.net.forward(layer)[0]


def draw(image, detections):
    """Return a copy of the image with boxes and labels drawn on it."""
    out = image.copy()
    for d in detections:
        x, y, w, h = d.box
        # a stable colour for each label
        colour = tuple(int(c) for c in np.random.RandomState(abs(hash(d.label)) % 2**31).randint(60, 255, 3))
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
        text = f"{d.label} {d.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y, th + 6)
        cv2.rectangle(out, (x, top - th - 6), (x + tw + 4, top), colour, -1)
        cv2.putText(out, text, (x + 2, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def montage(maps, count=16, tile=104):
    """Tile the `count` most active channels of a feature map into one picture."""
    strongest = np.argsort(maps.reshape(len(maps), -1).std(axis=1))[::-1][:count]
    tiles = []
    for channel in strongest:
        m = maps[channel]
        m = (m - m.min()) / (m.max() - m.min() + 1e-9)
        tiles.append(cv2.resize((m * 255).astype(np.uint8), (tile, tile), interpolation=cv2.INTER_AREA))
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return cv2.applyColorMap(np.vstack(rows), cv2.COLORMAP_VIRIDIS)


class Presence:
    """Turns noisy frame-by-frame detections into steady "appeared" / "left" events.

    A label must be seen in `appear_after` frames in a row to count as present,
    and missing for `vanish_after` frames in a row to count as gone. This stops
    the screen flickering when the model is unsure for a single frame.
    """

    def __init__(self, appear_after=2, vanish_after=8):
        self.appear_after, self.vanish_after = appear_after, vanish_after
        self.seen, self.missed, self.present = {}, {}, set()

    def update(self, labels):
        """Give the labels found in this frame; return (appeared, left)."""
        appeared, left = set(), set()
        for label in set(labels) | set(self.seen) | self.present:
            if label in labels:
                self.seen[label] = self.seen.get(label, 0) + 1
                self.missed[label] = 0
                if label not in self.present and self.seen[label] >= self.appear_after:
                    self.present.add(label)
                    appeared.add(label)
            else:
                self.seen[label] = 0
                self.missed[label] = self.missed.get(label, 0) + 1
                if label in self.present and self.missed[label] >= self.vanish_after:
                    self.present.discard(label)
                    left.add(label)
        return appeared, left
