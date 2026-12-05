# YOLO26 Smart Traffic Inspection + OCR

One Python application that demonstrates all released YOLO26 vision task families on a road/traffic scene:

- Detection and tracking (every frame)
- Instance segmentation
- Semantic segmentation
- Monocular depth estimation
- Image classification
- Human pose estimation
- Oriented bounding boxes (OBB)
- OCR of text inside detected vehicle crops (PaddleOCR)

The internal YOLO26 architecture (backbone, C3k2, SPPF, C2PSA, FPN/PAN neck, and task head) is already inside each downloaded checkpoint. The script uses those layers through the Ultralytics API rather than rebuilding them manually.

## 1) Environment and installation

Use Python 3.10 or 3.11 in a clean virtual environment. Install the packages:

```bash
python -m pip install -r requirements.txt
```

PaddleOCR needs a PaddlePaddle inference engine. The requirements file installs the CPU package. For a GPU OCR setup, install the PaddlePaddle wheel that matches your operating system, Python version, CUDA and cuDNN from the official PaddlePaddle installation selector, then configure the OCR `device` in the script.

## 2) Run

Image:

```bash
python traffic_yolo26_ocr.py --source traffic.jpg --device cpu --show
```

Video:

```bash
python traffic_yolo26_ocr.py --source traffic.mp4 --device cpu --show
```

Webcam:

```bash
python traffic_yolo26_ocr.py --source 0 --device cpu --show
```

Use a CUDA GPU for YOLO (after installing a compatible PyTorch build):

```bash
python traffic_yolo26_ocr.py --source traffic.mp4 --device 0 --show
```

The first run downloads the YOLO26 Nano task checkpoints and PaddleOCR models. Keep an internet connection available for the first run.

## 3) Output

The default output directory is `runs/traffic_ocr/`:

- `annotated.jpg` or `annotated.mp4`: object detection/tracking with OCR labels
- `detections_ocr.csv`: frame, track, class, confidence, bounding box, OCR text, plate candidate
- `tasks/segment_*.jpg`: instance segmentation
- `tasks/semantic_*.jpg`: semantic segmentation
- `tasks/depth_*.jpg`: depth visualization
- `tasks/classify_*.txt`: top ImageNet scene class and confidence
- `tasks/pose_*.jpg`: pose/keypoint visualization
- `tasks/obb_*.jpg`: oriented-box visualization

For video, the additional six task models run once every `--aux-every` frames (30 by default) to control compute. Detection/tracking runs on every frame. OCR runs every `--ocr-every` frames (5 by default).

## 4) OCR / license plate notes

Without `--plate-model`, PaddleOCR reads text from each detected vehicle crop. This is a runnable OCR demonstration, but a car crop can contain logos, stickers, signs or other text; OCR alone does not localize a license plate. For proper automatic number-plate recognition, train a YOLO26 checkpoint with a `license_plate` class and pass it as:

```bash
python traffic_yolo26_ocr.py --source traffic.mp4 --plate-model best_plate.pt --show
```

That checkpoint must detect plate rectangles in vehicle crops. The OCR output is filtered using common Indian registration-number patterns, but every candidate needs review before use.

## 5) Task-model limitations

The seven pretrained YOLO26 checkpoints were trained for different task datasets. In particular, the stock OBB checkpoint is oriented toward aerial/DOTA-style data; fine-tune it on road-view OBB annotations for reliable street-camera results. The stock classification checkpoint is ImageNet classification, not a traffic-event classifier. Train task-specific datasets for your target deployment.

This is a multi-task traffic-perception demo, not a safety-certified autonomous-driving or automatic enforcement system. Monocular depth estimates are not a substitute for calibrated LiDAR/radar. Do not connect the output directly to steering/braking or issue penalties without a validated plate detector, human review, calibration and legal safeguards.
