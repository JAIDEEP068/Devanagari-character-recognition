import sys
from pathlib import Path

import numpy as np
import cv2
import streamlit as st
import tensorflow as tf
from PIL import Image
from streamlit_drawable_canvas import st_canvas

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, utils
from src.labels import display_label

st.set_page_config(page_title="Devanagari Character Recognizer", layout="centered")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(config.CNN_MODEL_PATH)
    class_names = utils.load_class_names(config.CLASS_NAMES_PATH)
    return model, class_names


def preprocess(rgba):
    g = cv2.cvtColor(rgba.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    ys, xs = np.where(g > 30)
    if len(xs) == 0:
        return None
    g = g[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = g.shape
    s = max(h, w)
    top, left = (s-h)//2, (s-w)//2
    g = cv2.copyMakeBorder(g, top, s-h-top, left, s-w-left, cv2.BORDER_CONSTANT, value=0)
    g = cv2.resize(g, (28, 28), interpolation=cv2.INTER_AREA)
    g = np.pad(g, 2)
    if config.INVERT_DEMO_INPUT:
        g = 255 - g
    return (g.astype("float32") / 255.0).reshape(1, 32, 32, 1)


st.title("Devanagari Handwritten Character Recognition")
st.caption("Draw a Devanagari consonant or digit, then click Predict.")

col1, col2 = st.columns([2, 1])

with col1:
    canvas_result = st_canvas(
        fill_color="white",
        stroke_width=14,
        stroke_color="white",
        background_color="black",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas",
        return_image_data=True,
    )

with col2:
    st.write("If predictions look wrong for clearly drawn characters, set `INVERT_DEMO_INPUT = True` in `src/config.py` to match your training data's pixel polarity.")

if st.button("Predict", type="primary"):
    if canvas_result.image_data is None or not canvas_result.image_data.any():
        st.warning("Draw a character first.")
    elif not config.CNN_MODEL_PATH.exists():
        st.error(f"No trained model found at {config.CNN_MODEL_PATH}. Run train.py first.")
    else:
        model, class_names = load_model()
        arr = preprocess(canvas_result.image_data)
        if arr is None:
            st.warning("Draw a character first.")
            st.stop()
        preds = model.predict(arr, verbose=0)[0]
        top_idx = np.argsort(preds)[::-1][:3]

        st.subheader("Top predictions")
        for idx in top_idx:
            st.write(f"{display_label(class_names[idx])} — {preds[idx] * 100:.1f}%")
