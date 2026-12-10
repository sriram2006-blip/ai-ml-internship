"""
fetch.py - Download the model files and the 20 sample images.

Nothing here is stored in git: run `python detect.py fetch` to get them.
"""
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
MODEL_DIR = HERE / "model"
IMAGE_DIR = HERE / "images"

# YOLOv4-tiny: https://github.com/AlexeyAB/darknet (Darknet project)
MODEL_FILES = {
    "yolov4-tiny.cfg": ("https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg", 3231),
    "coco.names": ("https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names", 625),
    "yolov4-tiny.weights": ("https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights", 24251276),
}

# The first 20 images of the official COCO 2017 validation set: https://cocodataset.org
COCO_IDS = [139, 285, 632, 724, 776, 785, 802, 872, 885, 1000,
            1268, 1296, 1353, 1425, 1490, 1503, 1532, 1584, 1675, 1761]


def _download(url, target, expected_size=None):
    if target.exists() and (expected_size is None or target.stat().st_size == expected_size):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as reply, open(temp, "wb") as f:
        while chunk := reply.read(1 << 16):
            f.write(chunk)
    if expected_size is not None and temp.stat().st_size != expected_size:
        size = temp.stat().st_size
        temp.unlink()
        raise RuntimeError(f"{target.name}: expected {expected_size} bytes but got {size}")
    temp.replace(target)
    return True


def fetch_all(print=print):
    for name, (url, size) in MODEL_FILES.items():
        new = _download(url, MODEL_DIR / name, size)
        print(f"  {'downloaded' if new else 'already have'}  model/{name}")
    for number in COCO_IDS:
        name = f"{number:012d}.jpg"
        new = _download(f"http://images.cocodataset.org/val2017/{name}", IMAGE_DIR / name)
        print(f"  {'downloaded' if new else 'already have'}  images/{name}")
