from pathlib import Path
import logging
from collections import deque
import shutil
import numpy as np

from selector.src.photo_analyzer import PhotoAnalyzer
from selector.src.utils.tracking import iou

# --------------------------------------------------
# CONFIG (TUNED FOR REAL CCTV)
# --------------------------------------------------
TRACK_IOU_THRESHOLD = 0.30      # same person threshold
STABILITY_IOU_THRESHOLD = 0.70  # face must be mostly stationary
FRAME_BUFFER_SIZE = 20          # ~0.7 sec @ 30 FPS
EMA_ALPHA = 0.3                 # smoothing factor
OUTPUT_DIR = Path("best_images")

# --------------------------------------------------
def ema(prev, curr, alpha):
    """Exponential Moving Average"""
    if prev is None:
        return curr
    return alpha * curr + (1 - alpha) * prev


# --------------------------------------------------
def main():
    config = {
        "min_final_score": 0.35
    }

    analyzer = PhotoAnalyzer(config)

    image_dir = Path("input_images")
    if not image_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {image_dir}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prev_face_box = None
    prev_smoothed_score = None

    frame_buffer = deque(maxlen=FRAME_BUFFER_SIZE)
    best_images = []

    # --------------------------------------------------
    # PROCESS FRAMES SEQUENTIALLY
    # --------------------------------------------------
    for img_path in sorted(image_dir.rglob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        result = analyzer.analyze_image(img_path)

        if not result.get("face_detected"):
            continue

        face_box = result.get("face_box")
        if face_box is None:
            continue

        raw_score = result["final_score"]

        # ---------------- TRACK PERSON ----------------
        if prev_face_box is not None:
            person_iou = iou(prev_face_box, face_box)

            if person_iou < TRACK_IOU_THRESHOLD:
                # 🚶 Person changed → finalize previous
                if frame_buffer:
                    best = max(frame_buffer, key=lambda x: x["smoothed_score"])
                    best_images.append(best)
                    frame_buffer.clear()

                prev_smoothed_score = None

        # ---------------- TEMPORAL SMOOTHING ----------------
        smoothed_score = ema(prev_smoothed_score, raw_score, EMA_ALPHA)
        prev_smoothed_score = smoothed_score

        result["smoothed_score"] = smoothed_score

        # ---------------- MOTION STABILITY CHECK ----------------
        is_stable = True
        if prev_face_box is not None:
            stability_iou = iou(prev_face_box, face_box)
            is_stable = stability_iou >= STABILITY_IOU_THRESHOLD

        result["is_stable"] = is_stable

        # Only buffer stable frames
        if is_stable:
            frame_buffer.append(result)

        prev_face_box = face_box

    # --------------------------------------------------
    # FINAL PERSON
    # --------------------------------------------------
    if frame_buffer:
        best = max(frame_buffer, key=lambda x: x["smoothed_score"])
        best_images.append(best)

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------
    print("\n🏆 BEST IMAGE PER PERSON (TEMPORALLY SMOOTHED)")
    print("=" * 65)

    for idx, r in enumerate(best_images, 1):
        src = Path(r["file_path"])
        dst = OUTPUT_DIR / f"person_{idx:02d}_{src.name}"

        try:
            shutil.copy(src, dst)
        except Exception as e:
            logging.warning("Failed to save %s: %s", src, e)

        print(
            f"{idx}. {src.name}\n"
            f"   Raw Score     : {r['final_score']:.3f}\n"
            f"   Smoothed Score: {r['smoothed_score']:.3f}\n"
            f"   Saved         : {dst}\n"
        )


# --------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
