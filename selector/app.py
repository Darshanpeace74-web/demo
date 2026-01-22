import streamlit as st
from pathlib import Path
import shutil
import cv2
import numpy as np

from selector.src.photo_analyzer import PhotoAnalyzer
from selector.src.deep.nima_predictor import NIMAPredictor
from selector.src.global_best_selector import select_best_per_person

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
BASE_DIR = Path.cwd()
UPLOAD_DIR = BASE_DIR / "ui_uploads"
OUTPUT_DIR = BASE_DIR / "output" / "best"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

config = {
    "min_final_score": 0.35,
}

photo_analyzer = PhotoAnalyzer(config)
nima = NIMAPredictor()

# -------------------------------------------------
# UI
# -------------------------------------------------
st.set_page_config(page_title="Deep-ML Image Selector", layout="wide")

st.title("📸 Deep-ML Image Selection System")
st.caption("Face-aware • Aesthetic-aware • Human-aligned")

uploaded_files = st.file_uploader(
    "Upload images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    results = []

    for file in uploaded_files:
        path = UPLOAD_DIR / file.name
        with open(path, "wb") as f:
            f.write(file.getbuffer())

        analysis = photo_analyzer.analyze_image(path)
        nima_score = nima.predict_score(path)

        final_score = (
            0.6 * nima_score +
            0.4 * analysis["final_score"]
        )

        analysis["nima_score"] = nima_score
        analysis["final_score"] = final_score

        results.append(analysis)

    # -------------------------------------------------
    # SORT
    # -------------------------------------------------
    results = sorted(results, key=lambda x: x["final_score"], reverse=True)
    best = results[0]

    st.success(f"🏆 Best Image: {best['file_name']}")

    shutil.copy(best["file_path"], OUTPUT_DIR / best["file_name"])

    # -------------------------------------------------
    # DISPLAY
    # -------------------------------------------------
    for r in results:
        col1, col2 = st.columns([1, 2])

        with col1:
            img = cv2.imread(r["file_path"])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(img, use_column_width=True)

        with col2:
            st.subheader(r["file_name"])
            st.metric("Final Score", f"{r['final_score']:.3f}")
            st.metric("NIMA Score", f"{r['nima_score']:.3f}")
            st.metric("Face Quality", f"{r['face_quality']:.3f}")

            if r["rejection_reasons"]:
                st.error(" | ".join(r["rejection_reasons"]))
            else:
                st.success("Accepted")

            with st.expander("🔍 Debug Info"):
                st.json(r["debug_info"])
