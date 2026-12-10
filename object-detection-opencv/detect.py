"""
detect.py - Terminal object detector (no user interface, backend only).

  python detect.py fetch                       download the model and 20 images
  python detect.py run                         detect objects in every image in images/
  python detect.py explain images/NAME.jpg     show HOW the detector finds objects in one image
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from detector import Detector, draw, iou, montage
from fetch import HERE, IMAGE_DIR, MODEL_DIR, fetch_all

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
# Layers of YOLOv4-tiny to look inside: early, middle and late
LAYERS = {"early (edges and colours)": "leaky_1",
          "middle (textures and shapes)": "leaky_14",
          "late (parts and objects)": "leaky_28"}


def load_detector():
    files = [MODEL_DIR / n for n in ("yolov4-tiny.cfg", "yolov4-tiny.weights", "coco.names")]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"Model files missing: {', '.join(missing)}. Run:  python detect.py fetch")
    return Detector(*files)


def find_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        sys.exit(f"Image folder not found: {folder}. Run:  python detect.py fetch")
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not images:
        sys.exit(f"No images in {folder}. Run:  python detect.py fetch")
    return images


def cmd_fetch(_):
    print("Downloading model and images (about 25 MB)...")
    fetch_all()
    print("Done.")


def cmd_run(args):
    detector = load_detector()
    images = find_images(args.images)
    out = Path(args.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)

    print(f"Feeding {len(images)} images to YOLOv4-tiny "
          f"(confidence limit {args.conf}, overlap limit {args.nms})\n")
    rows, totals, confidences, skipped = [], Counter(), [], []
    started = time.time()
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"  skipped {path.name}: not a readable image")
            skipped.append(path.name)
            continue
        t0 = time.time()
        found, stats = detector.detect(image, args.conf, args.nms)
        ms = (time.time() - t0) * 1000
        cv2.imwrite(str(out / "annotated" / path.name), draw(image, found))

        names = Counter(d.label for d in found)
        totals.update(names)
        confidences += [d.confidence for d in found]
        for d in found:
            rows.append([path.name, d.label, round(d.confidence, 3), *d.box])
        summary = ", ".join(f"{n} {k}" for k, n in names.most_common()) or "nothing found"
        print(f"  {path.name}  {len(found):2d} objects  {ms:4.0f} ms  {summary}")

    done = len(images) - len(skipped)
    with open(out / "detections.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "confidence", "x", "y", "width", "height"])
        writer.writerows(rows)
    report = {"images": done, "skipped": skipped, "objects": len(rows),
              "average_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
              "seconds": round(time.time() - started, 1), "by_label": dict(totals.most_common())}
    (out / "summary.json").write_text(json.dumps(report, indent=2))

    print(f"\n{report['objects']} objects in {done} images, "
          f"average confidence {report['average_confidence']}, {report['seconds']} s in total")
    print("Most common:", ", ".join(f"{k} ({n})" for k, n in totals.most_common(8)))
    print(f"Saved: {out}/annotated/ (pictures), {out}/detections.csv, {out}/summary.json")


def cmd_explain(args):
    detector = load_detector()
    path = Path(args.image)
    image = cv2.imread(str(path)) if path.is_file() else None
    if image is None:
        sys.exit(f"Cannot read image: {path}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]

    print(f"STEP 1  RESIZE   {path.name} is {width}x{height}. It is squeezed to 416x416 and "
          f"each pixel is scaled to 0..1.")
    print("STEP 2  NETWORK  the layers apply filters. Saving what some of them respond to:")
    for title, layer in LAYERS.items():
        maps = detector.feature_maps(image, layer)
        target = out / f"{path.stem}_{layer}.png"
        cv2.imwrite(str(target), montage(maps))
        print(f"          {title:32s} {layer}: {maps.shape[0]} filters of {maps.shape[1]}x{maps.shape[2]}"
              f"  ->  {target}")

    found, stats = detector.detect(image, args.conf, args.nms)
    print(f"STEP 3  GRIDS    the network proposes {stats['candidates']} candidate boxes "
          f"(3 per cell on a 13x13 grid and on a 26x26 grid).")
    print(f"STEP 4  SCORE    confidence = objectness x class probability.")
    print(f"STEP 5  FILTER   {stats['above_confidence']} candidates have confidence >= {args.conf}; "
          f"the other {stats['candidates'] - stats['above_confidence']} are dropped.")
    print(f"STEP 6  NMS      overlapping boxes for the same object are merged: "
          f"{stats['above_confidence']} -> {stats['after_nms']} boxes.\n")

    print("Final detections:")
    for d in found:
        scale = "coarse 13x13 grid" if d.grid == 13 else "fine 26x26 grid"
        x, y, w, h = d.box
        print(f"  {d.label:14s} {d.confidence:5.0%}  box x={x} y={y} w={w} h={h}  found on the {scale}")
    # How much do the surviving boxes overlap? (NMS should keep this low)
    worst = max((iou(a.box, b.box) for i, a in enumerate(found) for b in found[i + 1:]
                 if a.label == b.label), default=0)
    print(f"\nLargest overlap between two kept boxes of the same type: {worst:.2f} "
          f"(limit {args.nms})")
    cv2.imwrite(str(out / f"{path.stem}_detected.jpg"), draw(image, found))
    print(f"Saved picture: {out / (path.stem + '_detected.jpg')}")


def main():
    parser = argparse.ArgumentParser(description="Terminal object detector (OpenCV + YOLOv4-tiny)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="download the model and the 20 sample images").set_defaults(func=cmd_fetch)

    def common(p):
        p.add_argument("--conf", type=float, default=0.4, help="minimum confidence (default 0.4)")
        p.add_argument("--nms", type=float, default=0.4, help="overlap limit for NMS (default 0.4)")

    run = sub.add_parser("run", help="detect objects in every image of a folder")
    run.add_argument("--images", default=str(IMAGE_DIR), help="image folder (default images/)")
    run.add_argument("--out", default=str(HERE / "output"), help="output folder (default output/)")
    common(run)
    run.set_defaults(func=cmd_run)

    explain = sub.add_parser("explain", help="show how the detector works on one image")
    explain.add_argument("image")
    explain.add_argument("--out", default=str(HERE / "output" / "explain"))
    common(explain)
    explain.set_defaults(func=cmd_explain)

    args = parser.parse_args()
    for name in ("conf", "nms"):
        if name in args and not 0 < getattr(args, name) < 1:
            parser.error(f"--{name} must be between 0 and 1")
    args.func(args)


if __name__ == "__main__":
    main()
