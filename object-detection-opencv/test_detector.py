"""Tests for the object detector. Run with:  python -m pytest

The tests that run the real model are skipped until `python detect.py fetch` has been run.
"""
import subprocess
import sys

import cv2
import numpy as np
import pytest

import fetch
from detector import Detection, Detector, Presence, draw, iou, montage

HERE = fetch.HERE
HAVE_MODEL = all((fetch.MODEL_DIR / n).exists() for n in fetch.MODEL_FILES)
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="run `python detect.py fetch` first")


def test_iou_identical_apart_and_half():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_twenty_different_images_are_listed():
    assert len(fetch.COCO_IDS) == 20 == len(set(fetch.COCO_IDS))


def test_draw_does_not_change_the_original():
    image = np.zeros((100, 100, 3), np.uint8)
    out = draw(image, [Detection("cat", 0.9, (10, 10, 50, 50), 13)])
    assert image.sum() == 0 and out.sum() > 0


def test_montage_is_a_picture():
    assert montage(np.random.rand(32, 20, 20)).shape == (416, 416, 3)


@needs_model
def test_labels_are_the_80_coco_classes():
    detector = Detector(*(fetch.MODEL_DIR / n for n in ("yolov4-tiny.cfg", "yolov4-tiny.weights", "coco.names")))
    assert len(detector.labels) == 80


@needs_model
def test_finds_the_stop_sign_and_counts_candidates():
    detector = Detector(*(fetch.MODEL_DIR / n for n in ("yolov4-tiny.cfg", "yolov4-tiny.weights", "coco.names")))
    image = cv2.imread(str(fetch.IMAGE_DIR / "000000000724.jpg"))
    found, stats = detector.detect(image)
    assert "stop sign" in [d.label for d in found]
    assert stats["candidates"] == 2535
    assert stats["candidates"] >= stats["above_confidence"] >= stats["after_nms"] == len(found)


@needs_model
def test_lower_confidence_never_finds_less():
    detector = Detector(*(fetch.MODEL_DIR / n for n in ("yolov4-tiny.cfg", "yolov4-tiny.weights", "coco.names")))
    image = cv2.imread(str(fetch.IMAGE_DIR / "000000001000.jpg"))
    assert len(detector.detect(image, 0.25)[0]) >= len(detector.detect(image, 0.6)[0])


def run_cli(*args):
    return subprocess.run([sys.executable, "detect.py", *args], cwd=HERE, capture_output=True, text=True)


def test_bad_confidence_is_rejected():
    result = run_cli("run", "--conf", "1.5")
    assert result.returncode != 0 and "between 0 and 1" in result.stderr


def test_missing_image_folder_gives_a_clear_message(tmp_path):
    result = run_cli("run", "--images", str(tmp_path / "nope"))
    assert result.returncode != 0
    assert "not found" in result.stderr or "missing" in result.stderr


@needs_model
def test_unreadable_image_is_skipped_not_a_crash(tmp_path):
    (tmp_path / "broken.jpg").write_text("this is not an image")
    result = run_cli("run", "--images", str(tmp_path), "--out", str(tmp_path / "out"))
    assert result.returncode == 0 and "skipped broken.jpg" in result.stdout


def test_presence_needs_two_frames_to_appear_and_eight_to_leave():
    p = Presence(appear_after=2, vanish_after=8)
    assert p.update({"scissors"}) == (set(), set())          # one frame is not enough
    assert p.update({"scissors"}) == ({"scissors"}, set())   # second frame: it appeared
    assert p.update({"scissors"}) == (set(), set())          # no repeat alert
    for _ in range(7):
        assert p.update(set()) == (set(), set())             # missing, but not yet "gone"
    assert p.update(set()) == (set(), {"scissors"})


def test_presence_ignores_a_single_frame_flicker():
    p = Presence()
    p.update({"cup"})
    p.update(set())
    assert p.update({"cup"}) == (set(), set())               # the streak was broken


def test_camera_rejects_unknown_object_name():
    result = run_cli("camera", "--watch", "scisors")
    assert result.returncode != 0 or "Model files missing" in result.stderr


def test_camera_reports_a_missing_video_file():
    if not HAVE_MODEL:
        pytest.skip("run `python detect.py fetch` first")
    result = run_cli("camera", "--source", "no_such_video.mp4")
    assert result.returncode != 0 and "Cannot open video file" in result.stderr
