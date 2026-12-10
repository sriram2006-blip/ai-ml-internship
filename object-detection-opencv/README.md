# Object Detection with OpenCV (terminal only)

A backend-only machine learning application. It is fed **20 images** and finds the objects in them using **OpenCV** and a pretrained **YOLOv4-tiny** object detection model. There is no user interface; everything runs in the terminal.

## Run it
```bash
cd object-detection-opencv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python detect.py fetch              # downloads the model (24 MB) and 20 photos
python detect.py run                # detects objects in all 20 images
python detect.py explain images/000000000139.jpg   # shows HOW it finds objects
python -m pytest                    # tests
```
Options: `--conf 0.25` lowers the confidence limit (finds more, with more mistakes), `--nms` sets the overlap limit.

OpenCV 5 removed the loader for this model format, so `requirements.txt` pins OpenCV 4.

## How does it recognise patterns, and how does it find objects?
The model was trained by other people on **COCO**, a dataset of about 118,000 photos where every object was boxed and labelled, so it learned patterns for 80 kinds of everyday object. This project does not train it; it feeds the model new images.

`python detect.py explain <image>` prints these steps for one image:

1. **Resize:** the image is squeezed to 416 x 416 and scaled to 0..1.
2. **Network:** layers of filters scan the image. Early layers respond to **edges and colours**, middle layers to **textures and shapes**, late layers to **parts and whole objects**. The command saves a picture of 16 filters from an early, a middle and a late layer.
3. **Grids:** the network answers on a coarse 13x13 grid (large objects) and a fine 26x26 grid (small objects). Each cell proposes 3 boxes: **2,535 candidates** per image.
4. **Score:** confidence = "is there an object here?" x "which class is it?".
5. **Filter:** candidates under the confidence limit (0.4) are dropped. For one living-room photo, 2,529 of 2,535 were dropped.
6. **NMS (non-maximum suppression):** several boxes land on the same object, so the best one is kept and boxes overlapping it by more than 0.4 are removed.

## Results on the 20 images
Full output: [results/run_log.txt](results/run_log.txt), [results/detections.csv](results/detections.csv), [results/summary.json](results/summary.json).

| Confidence limit | Objects found | Average confidence | Images with nothing found |
|---|---|---|---|
| 0.40 (default) | 44 | 0.74 | 3 |
| 0.25 | 56 | 0.65 | 1 |

Most common objects at 0.40: person (18), car (3), bus (3). Detection takes about 17 ms per image on a laptop CPU.

## What it gets wrong
I did not measure accuracy against labelled boxes (that needs the COCO annotation files), so I checked the annotated pictures by eye.
- At the default limit it **missed a cat and a pile of teddy bears**. At 0.25 it finds both, but accepts weaker guesses.
- It found **no one** in a photo of children riding a small train, even at 0.25.
- It is the "tiny" version of YOLO: fast, but less accurate than larger models.
- It only knows the 80 COCO classes, and names follow the Darknet list (`tvmonitor`, `aeroplane`).

## Files
| File | Purpose |
|---|---|
| `detect.py` | Command line: `fetch`, `run`, `explain` |
| `detector.py` | Detection logic: blob, network, scoring, NMS, drawing |
| `fetch.py` | Downloads the model files and the 20 COCO images |
| `test_detector.py` | Tests |
| `results/` | Output from my run |

The model, images and output pictures are not stored in git. The images come from the COCO 2017 validation set (https://cocodataset.org); the model is YOLOv4-tiny from the Darknet project (https://github.com/AlexeyAB/darknet).
