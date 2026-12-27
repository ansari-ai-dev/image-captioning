"""Shared code of the demo app (app/app.py) and the software tests (src/run_tests.py).

    DemoEngine         loads the vocabulary and the two final models once, and captions an image
    load_image_safely  turns uploaded bytes into an RGB image, or raises ImageError with a clear message
    attention_figure   heat-map figure (where a model looks for each word)
"""
import io
import time

import torch
from matplotlib.figure import Figure
from PIL import Image, ImageOps, UnidentifiedImageError

from vocabulary import Vocabulary
from generate import MODEL_REGISTRY, get_device, load_model
from attention_viz import caption_with_attention, heat_overlay, COLS, MAX_WORDS

MIN_SIDE = 32     # smaller images carry too little information to describe
MAX_SIDE = 2000   # larger images are shrunk first (the models only see 224 x 224 pixels anyway)
LABELS = {"final_lstm": "LSTM + soft attention", "final_transformer": "Transformer"}


class ImageError(ValueError):
    """The uploaded file cannot be used. The message is written for the user."""


def load_image_safely(data: bytes) -> Image.Image:
    """Bytes of an uploaded file -> RGB image (or ImageError)."""
    if not data:
        raise ImageError("The file is empty.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ImageError("This file is not a valid image. Please upload a JPG or PNG photo.")

    image = ImageOps.exif_transpose(image)             # phone photos: respect the rotation flag
    if min(image.size) < MIN_SIDE:
        raise ImageError(f"The image is too small ({image.width} x {image.height} pixels). "
                         f"Each side needs at least {MIN_SIDE} pixels.")

    has_alpha = image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info)
    if has_alpha:                                       # transparent PNG: put it on a white background
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, (255, 255, 255))
        image.paste(rgba, mask=rgba.split()[3])
    else:
        image = image.convert("RGB")                    # grey and palette images -> RGB

    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def display_caption(words):
    """Words -> sentence for the screen. <UNK> is shown as [unknown word]."""
    if not words:
        return "(the model wrote no caption)"
    text = " ".join("[unknown word]" if w == "<UNK>" else w for w in words)
    return text[0].upper() + text[1:] + "."


class DemoEngine:
    def __init__(self, device=None):
        self.device = device or get_device()
        self.vocab = Vocabulary()
        self.vocab.load()
        self.models = {}
        for name in MODEL_REGISTRY:                      # final_lstm, final_transformer
            arch, encoder, decoder = load_model(name, self.vocab, self.device)
            self.models[name] = (arch, encoder, decoder)

    def run(self, image):
        """Caption an RGB image with both models.
        -> {model name: {"words": [...], "caption": str, "attention": array [n_words, 49], "seconds": float}}"""
        results = {}
        for name, (arch, encoder, decoder) in self.models.items():
            start = time.perf_counter()
            words, alphas = caption_with_attention(arch, encoder, decoder, self.vocab, image, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            results[name] = {
                "words": words,
                "caption": display_caption(words),
                "attention": alphas,
                "seconds": time.perf_counter() - start,
            }
        return results


def attention_figure(image, words, alphas, title):
    """Matplotlib figure: the original image + one heat-map per word (7 tiles per row)."""
    shown = min(len(words), MAX_WORDS)
    rows = 1 if shown + 1 <= COLS else 2                 # short captions need only one row
    height = 2.1 * rows + 0.7
    fig = Figure(figsize=(1.7 * COLS, height))
    fig.suptitle(title, fontsize=12, fontweight="bold")
    axes = fig.subplots(rows, COLS)
    for k, ax in enumerate(axes.flat):
        if k == 0:
            ax.imshow(image)
            ax.set_title("original", fontsize=10)
        elif k - 1 < shown:
            heat_overlay(ax, image, alphas[k - 1])
            ax.set_title("[unknown]" if words[k - 1] == "<UNK>" else words[k - 1], fontsize=10)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.75 / height, bottom=0.01, wspace=0.05, hspace=0.30)
    return fig
