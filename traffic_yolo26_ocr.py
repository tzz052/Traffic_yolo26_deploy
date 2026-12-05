"""Smart Traffic Inspection: YOLO26 multi-task vision + OCR.

Runs detection/tracking on every frame; runs all other YOLO26 task models
on sampled frames to keep video processing practical. OCR reads text inside
vehicle crops. For reliable number-plate reading, pass a plate-specific YOLO
checkpoint with --plate-model (train it on annotated plate images).
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import colorize_depth
from paddleocr import PaddleOCR

VEHICLES = {"car", "motorcycle", "bus", "truck"}
# Common Indian registration format + Bharat-series format. OCR results are
# only candidates; always verify before using them for enforcement decisions.
PLATE_RE = re.compile(r"^(?:[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}|\d{2}BH\d{4}[A-Z]{1,2})$")


def parse_source(value: str):
    """Accept a webcam index (e.g. '0') or a path to an image/video."""
    return int(value) if value.isdigit() else value


def ocr_texts(ocr: PaddleOCR, image: np.ndarray) -> list[str]:
    """Return recognized text strings from a BGR/RGB image crop."""
    output = []
    for item in ocr.predict(image):
        payload = item.json  # PaddleOCR 3.x result dictionary
        payload = payload.get("res", payload) if isinstance(payload, dict) else {}
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        for text, score in zip(texts, scores):
            text = str(text).strip()
            if text and float(score) >= 0.35:
                output.append(text)
    return output


def normalize_plate(text: str) -> str:
    """Remove spaces/punctuation so an OCR string can be tested as a plate."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def save_auxiliary(frame: np.ndarray, frame_no: int, models: dict, out_dir: Path,
                   device: str, imgsz: int) -> None:
    """Run every YOLO26 task family and save one visual/result per task."""
    task_dir = out_dir / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)

    # Instance segmentation: bounding boxes + individual object masks.
    seg = models["segment"].predict(frame, imgsz=imgsz, device=device, verbose=False)[0]
    cv2.imwrite(str(task_dir / f"segment_{frame_no:06d}.jpg"), seg.plot())

    # Semantic segmentation: one class label for each pixel in the scene.
    sem = models["semantic"].predict(frame, imgsz=imgsz, device=device, verbose=False)[0]
    cv2.imwrite(str(task_dir / f"semantic_{frame_no:06d}.jpg"), sem.plot())

    # Monocular depth: dense per-pixel estimated depth map (not a safety sensor).
    dep = models["depth"].predict(frame, imgsz=imgsz, device=device, verbose=False)[0]
    depth_map = dep.depth.data.detach().cpu().numpy()
    depth_vis = colorize_depth(depth_map, cmap="inferno")  # relative-depth visualization
    cv2.imwrite(str(task_dir / f"depth_{frame_no:06d}.jpg"), depth_vis)

    # Image classification: top ImageNet class for the whole scene.
    cls = models["classify"].predict(frame, imgsz=224, device=device, verbose=False)[0]
    if cls.probs is not None:
        label = cls.names[cls.probs.top1]
        score = float(cls.probs.top1conf)
        (task_dir / f"classify_{frame_no:06d}.txt").write_text(
            f"Top class: {label}\nConfidence: {score:.4f}\n", encoding="utf-8"
        )

    # Pose estimation: person boxes and body keypoints.
    pose = models["pose"].predict(frame, imgsz=imgsz, device=device, verbose=False)[0]
    cv2.imwrite(str(task_dir / f"pose_{frame_no:06d}.jpg"), pose.plot())

    # Oriented boxes: rotated-object model; its pretrained weights are trained
    # for aerial/DOTA-style imagery, so fine-tune for road-camera imagery.
    obb = models["obb"].predict(frame, imgsz=imgsz, device=device, verbose=False)[0]
    cv2.imwrite(str(task_dir / f"obb_{frame_no:06d}.jpg"), obb.plot())


def process_frame(frame: np.ndarray, frame_no: int, detector: YOLO,
                  ocr: PaddleOCR, args, is_video: bool, plate_model: YOLO | None,
                  csv_rows: list[dict]) -> np.ndarray:
    """Detect/track vehicles, OCR text, write detections and return annotated frame."""
    common = {"conf": args.conf, "iou": args.iou, "imgsz": args.imgsz,
              "device": args.device, "verbose": False}

    # Default YOLO26 inference uses one-to-many predictions + NMS.
    # --nms-free selects the one-to-one end-to-end head instead.
    if args.nms_free:
        common["nms"] = False

    if is_video:
        result = detector.track(frame, persist=True, tracker="botsort.yaml", **common)[0]
    else:
        result = detector.predict(frame, **common)[0]

    annotated = result.plot()
    boxes = result.boxes
    if boxes is None:
        return annotated

    for box in boxes:
        class_id = int(box.cls.item())
        label = result.names[class_id]
        if label not in VEHICLES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        track_id = int(box.id.item()) if box.id is not None else -1
        confidence = float(box.conf.item())
        vehicle_crop = frame[y1:y2, x1:x2]
        plate_text = ""
        raw_text = ""

        # Best practice: detect a plate with a plate-specific model first,
        # then OCR only the plate crop. Without that model, OCR scans the
        # vehicle crop as a fallback, so it may read logos/signs as well.
        crops = []
        if plate_model is not None:
            plate_results = plate_model.predict(
                vehicle_crop, conf=0.25, imgsz=args.imgsz,
                device=args.device, verbose=False
            )[0]
            if plate_results.boxes is not None:
                for pbox in plate_results.boxes:
                    px1, py1, px2, py2 = map(int, pbox.xyxy[0].tolist())
                    ph, pw = vehicle_crop.shape[:2]
                    px1, py1 = max(0, px1), max(0, py1)
                    px2, py2 = min(pw, px2), min(ph, py2)
                    if px2 > px1 and py2 > py1:
                        crops.append(vehicle_crop[py1:py2, px1:px2])
        else:
            crops = [vehicle_crop]

        if (not is_video) or frame_no % args.ocr_every == 0:
            for crop in crops:
                # Enlarge small text before OCR. PaddleOCR performs text
                # detection + recognition; it is not a license-plate detector.
                crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                texts = ocr_texts(ocr, crop)
                raw_text += " ".join(texts) + " "
                for text in texts:
                    candidate = normalize_plate(text)
                    if PLATE_RE.fullmatch(candidate):
                        plate_text = candidate
                        break
                if plate_text:
                    break

        raw_text = raw_text.strip()
        caption = f"{label} #{track_id} {confidence:.2f}"
        if plate_text:
            caption += f" PLATE:{plate_text}"
        elif raw_text:
            caption += f" OCR:{raw_text[:24]}"
        cv2.putText(annotated, caption, (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        csv_rows.append({
            "frame": frame_no, "track_id": track_id, "class": label,
            "confidence": round(confidence, 4), "x1": x1, "y1": y1,
            "x2": x2, "y2": y2, "ocr_text": raw_text,
            "plate_candidate": plate_text,
        })

    return annotated


def main():
    parser = argparse.ArgumentParser(description="YOLO26 traffic monitoring + OCR")
    parser.add_argument("--source", required=True, help="Image, video, or webcam index (0)")
    parser.add_argument("--output", default="runs/traffic_ocr")
    parser.add_argument("--device", default="cpu", help="cpu or Ultralytics device such as 0")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold (ignored with --nms-free)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--aux-every", type=int, default=30,
                        help="Run seg/semantic/depth/classify/pose/OBB once per N video frames")
    parser.add_argument("--ocr-every", type=int, default=5,
                        help="Run OCR once per N frames; set 1 for every frame")
    parser.add_argument("--nms-free", action="store_true", help="Use YOLO26 one-to-one NMS-free head")
    parser.add_argument("--plate-model", default=None,
                        help="Optional custom YOLO26 plate-detector checkpoint (.pt)")
    parser.add_argument("--show", action="store_true", help="Display annotated output")
    args = parser.parse_args()

    if args.aux_every < 1 or args.ocr_every < 1:
        parser.error("--aux-every and --ocr-every must be at least 1")

    source = parse_source(args.source)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Each task has its own task-specific YOLO26 checkpoint. Backbone/neck
    # blocks (C3k2, SPPF, C2PSA, FPN/PAN) are inside these models and run
    # automatically; they are not invoked as separate Python functions.
    print("Loading YOLO26 models (first run downloads weights)...")
    detector = YOLO("yolo26n.pt")
    models = {
        "segment": YOLO("yolo26n-seg.pt"),
        "semantic": YOLO("yolo26n-sem.pt"),
        "depth": YOLO("yolo26n-depth.pt"),
        "classify": YOLO("yolo26n-cls.pt"),
        "pose": YOLO("yolo26n-pose.pt"),
        "obb": YOLO("yolo26n-obb.pt"),
    }
    plate_model = YOLO(args.plate_model) if args.plate_model else None

    # PaddleOCR 3.x default OCR pipeline; CPU is selected for broad compatibility.
    # Install a matching PaddlePaddle GPU wheel and change device if using GPU OCR.
    ocr = PaddleOCR(
        lang="en", device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    ext = Path(str(source)).suffix.lower() if isinstance(source, str) else ""
    is_image = ext in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    csv_rows: list[dict] = []

    if is_image:
        frame = cv2.imread(str(source))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {source}")
        annotated = process_frame(frame, 1, detector, ocr, args, False, plate_model, csv_rows)
        cv2.imwrite(str(out_dir / "annotated.jpg"), annotated)
        save_auxiliary(frame, 1, models, out_dir, args.device, args.imgsz)
        if args.show:
            cv2.imshow("YOLO26 Traffic + OCR", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video/camera: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(out_dir / "annotated.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        frame_no = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                annotated = process_frame(
                    frame, frame_no, detector, ocr, args, True, plate_model, csv_rows
                )
                writer.write(annotated)

                # Run all additional YOLO26 tasks periodically; processing all
                # seven networks on every frame is usually too slow for real-time.
                if frame_no == 1 or frame_no % args.aux_every == 0:
                    save_auxiliary(frame, frame_no, models, out_dir, args.device, args.imgsz)

                if args.show:
                    cv2.imshow("YOLO26 Traffic + OCR", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

    # Export object/track/OCR records for downstream review or database ingestion.
    csv_path = out_dir / "detections_ocr.csv"
    fields = ["frame", "track_id", "class", "confidence", "x1", "y1", "x2", "y2",
              "ocr_text", "plate_candidate"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Done. Results saved to: {out_dir.resolve()}")
    print(f"Detection/OCR CSV: {csv_path.resolve()}")
    print("Review OCR plate candidates manually; OCR is not proof of registration identity.")


if __name__ == "__main__":
    main()
