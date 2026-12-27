"""Streamlit demo: upload a photo and get a caption from the LSTM and from the Transformer.

Run from the project folder:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from demo_engine import (  # noqa: E402
    LABELS, MAX_SIDE, MIN_SIDE, DemoEngine, ImageError, attention_figure, load_image_safely,
)

st.set_page_config(page_title="Image Captioning Demo", page_icon="📷", layout="wide")


@st.cache_resource(show_spinner="Loading the two models (only the first time)...")
def get_engine():
    return DemoEngine()


@st.cache_data(show_spinner=False)
def analyse(data: bytes, _engine):
    """Decode the upload and caption it with both models (cached, so ticking a box is instant)."""
    image = load_image_safely(data)
    return image, _engine.run(image)


# ------------------------------------------------------------------ page header
st.title("📷 Image Captioning: LSTM vs Transformer")
st.write("Upload a photo. Two small models, trained on the Flickr8k photo set, each write a short English caption.")

with st.sidebar:
    st.header("About")
    st.write("**Model 1:** ResNet50 + LSTM with soft attention  \n"
             "**Model 2:** ResNet50 + Transformer decoder")
    st.write("Test-set scores (Flickr8k, 810 images):  \n"
             "LSTM: BLEU-4 20.3, CIDEr 53.8  \n"
             "Transformer: BLEU-4 18.5, CIDEr 49.5")
    st.header("Good to know")
    st.write("- The models only know everyday photos of people, dogs and outdoor scenes.\n"
             "- They can be wrong, repeat words, or write **[unknown word]** for rare words.\n"
             f"- Images smaller than {MIN_SIDE} pixels are rejected; images larger than {MAX_SIDE} pixels are shrunk.")

# ------------------------------------------------------------------ load the models
try:
    engine = get_engine()
except FileNotFoundError as err:
    st.error(f"A model file is missing: {err}\n\n"
             "Copy final_lstm_best.pth and final_transformer_best.pth into the 'checkpoints' folder and reload this page.")
    st.stop()

# ------------------------------------------------------------------ upload
uploaded = st.file_uploader("Choose an image (JPG or PNG)", type=["jpg", "jpeg", "png"])
show_attention = st.checkbox("Show attention heat-maps (where each model looks for each word)")

if uploaded is None:
    st.info("Waiting for an image. Drag a photo into the box above.")
    st.stop()

try:
    with st.spinner("Writing captions..."):
        image, results = analyse(uploaded.getvalue(), engine)
except ImageError as err:
    st.error(str(err))
    st.stop()
except Exception as err:                                   # anything unexpected: show it, do not crash the page
    st.error(f"Something went wrong while captioning this image: {err}")
    st.stop()

# ------------------------------------------------------------------ results
left, right = st.columns([1, 1])
with left:
    st.image(image, caption=f"{uploaded.name}  ({image.width} x {image.height} pixels)", width=520)
with right:
    for name, label in LABELS.items():
        r = results[name]
        st.subheader(label)
        st.success(r["caption"])
        st.caption(f"{r['seconds'] * 1000:.0f} ms on {engine.device.type.upper()}")

if show_attention:
    st.subheader("Attention heat-maps")
    st.write("Red = the model looks here while it writes the word. Blue = it ignores this region.")
    tabs = st.tabs(list(LABELS.values()))
    for tab, (name, label) in zip(tabs, LABELS.items()):
        with tab:
            r = results[name]
            if len(r["words"]) == 0:
                st.write("No words were written, so there is nothing to show.")
            else:
                st.pyplot(attention_figure(image, r["words"], r["attention"], label))
