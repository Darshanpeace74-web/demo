#!/usr/bin/env python3
"""
CCTV PERSON-WISE BEST IMAGE SELECTION

✔ Tracks same person using IoU
✔ Temporal smoothing (EMA)
✔ ONE best image per person
✔ Each person saved in separate folder
✔ NO global ranking
"""

from pathlib import Path
import logging
from collections import deque
import shutil

from selector.src.photo_analyzer import PhotoAnalyzer
from selector.src.utils.tracking import iou


# ======================================================
# CCTV-SAFE CONFIG
# ======================================================
TRACK_IOU_THRESHOLD = 0.30      # same person
FRAME_BUFFER_SIZE = 25          # ~1 sec buffer
EMA_ALPHA = 0.3                 # temporal smoothing


# ======================================================
def ema(prev, curr, alpha):
    if prev is None:
        return curr
    return alpha * curr + (1 - alpha) * prev


# ======================================================
def main():
    logging.basicConfig(level=logging.INFO)

    analyzer = PhotoAnalyzer({})

    BASE_DIR = Path(__file__).resolve().parent
    PROJECT_DIR = BASE_DIR.parent

    image_dir = PROJECT_DIR / "input_images"
    output_root = PROJECT_DIR / "output" / "best_images"

    if not image_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {image_dir}")

    output_root.mkdir(parents=True, exist_ok=True)

    prev_face_box = None
    prev_smoothed_score = None

    frame_buffer = deque(maxlen=FRAME_BUFFER_SIZE)
    person_index = 0

    print("\n🎯 SELECTING BEST IMAGE PER PERSON")
    print("=" * 65)

    # ==================================================
    for img_path in sorted(image_dir.rglob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        result = analyzer.analyze_image(img_path)

        if not result.get("face_detected"):
            continue

        face_box = result.get("face_box")
        if face_box is None:
            continue

        raw_score = float(result.get("final_score", 0.0))

        # ----------------------------------------------
        # PERSON CHANGE DETECTION
        # ----------------------------------------------
        if prev_face_box is not None:
            if iou(prev_face_box, face_box) < TRACK_IOU_THRESHOLD:
                # Finalize previous person
                if frame_buffer:
                    save_best_person(frame_buffer, output_root, person_index)
                    person_index += 1
                    frame_buffer.clear()

                prev_smoothed_score = None

        # ----------------------------------------------
        # TEMPORAL SMOOTHING
        # ----------------------------------------------
        smoothed = ema(prev_smoothed_score, raw_score, EMA_ALPHA)
        prev_smoothed_score = smoothed

        result["smoothed_score"] = smoothed
        frame_buffer.append(result)

        prev_face_box = face_box

    # ==================================================
    # FINAL PERSON
    # ==================================================
    if frame_buffer:
        save_best_person(frame_buffer, output_root, person_index)


# ======================================================
def save_best_person(frame_buffer, output_root, person_index):
    """Save ONE best image for ONE person"""

    best = max(frame_buffer, key=lambda x: x["smoothed_score"])

    person_dir = output_root / f"person_{person_index + 1:02d}"
    person_dir.mkdir(parents=True, exist_ok=True)

    src = Path(best["file_path"])
    dst = person_dir / "best.jpg"

    shutil.copy2(src, dst)

    print(
        f"👤 Person {person_index + 1:02d}\n"
        f"   Image  : {src.name}\n"
        f"   Score  : {best['smoothed_score']:.3f}\n"
        f"   Saved  : {dst}\n"
    )


# ======================================================
if __name__ == "__main__":
    main()
