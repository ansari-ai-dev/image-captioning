"""Phase 8: attention heat-maps for the two final models.

For every generated word, the model looks at some of the 7x7 = 49 image regions.
This script shows those weights as a heat-map on top of the image.
  * LSTM:        the soft-attention weights used to produce each word
  * Transformer: the cross-attention weights of the last position, averaged over heads and layers

Run from the project folder (it needs the two checkpoints in the checkpoints folder):
    python src/attention_viz.py                       # 3 random test images (same random sample as figure 7)
    python src/attention_viz.py --images a.jpg b.jpg  # or choose test images yourself

Saves in the figures folder:
    fig8_lstm_attention.png
    fig9_transformer_attention.png
"""
import argparse
import csv
import math
import random
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config import TEST_CSV, IMAGES_DIR, SEED, FIGURES_DIR, START_TOKEN, END_TOKEN
from vocabulary import Vocabulary
from transforms import eval_transform
from generate import MAX_LEN, MODEL_REGISTRY, get_device, load_model, greedy_lstm, _cut_at_end

COLS = 7            # tiles per row: 1 original image + up to 13 words = 14 tiles = 2 rows x 7
MAX_WORDS = 2 * COLS - 1


@torch.no_grad()
def transformer_attention(encoder_out, decoder, vocab, max_len=MAX_LEN):
    """Same greedy decoding as generate.greedy_transformer, but it also records the
    cross-attention (over the 49 image regions) of the last position at every step."""
    device = encoder_out.device
    batch = encoder_out.size(0)
    start, end = vocab.word2idx[START_TOKEN], vocab.word2idx[END_TOKEN]

    # Ask every cross-attention layer to return its weights (PyTorch normally discards them).
    store = []
    attn_layers = [layer.multihead_attn for layer in decoder.transformer_decoder.layers]

    def make_forward(mha):
        original = mha.forward

        def forward(*args, **kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = True      # average over the heads
            out, weights = original(*args, **kwargs)
            store.append(weights)                      # [B, length so far, 49]
            return out, weights
        return forward

    for mha in attn_layers:
        mha.forward = make_forward(mha)
    try:
        memory = decoder.encoder_proj(encoder_out)
        seq = torch.full((batch, 1), start, dtype=torch.long, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)
        steps = []
        for _ in range(max_len):
            store.clear()
            x = decoder.embedding(seq) * math.sqrt(decoder.d_model)
            x = decoder.pos_encoding(x)
            mask = decoder.generate_causal_mask(seq.size(1), device)
            out = decoder.transformer_decoder(tgt=x, memory=memory, tgt_mask=mask)
            nxt = decoder.fc(out[:, -1, :]).argmax(dim=-1)
            steps.append(torch.stack(store).mean(dim=0)[:, -1, :])   # mean over layers -> [B, 49]
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            done |= (nxt == end)
            if done.all():
                break
    finally:
        for mha in attn_layers:
            del mha.forward                                          # restore the normal behaviour
    alphas = torch.stack(steps, dim=1)                                # [B, steps, 49]
    return _cut_at_end(seq[:, 1:], end), alphas


@torch.no_grad()
def caption_with_attention(arch, encoder, decoder, vocab, image, device):
    """-> (list of words, attention array [n_words, 49])"""
    x = eval_transform(image).unsqueeze(0).to(device)
    encoder_out = encoder(x)
    if arch == "lstm":
        ids, alphas = greedy_lstm(encoder_out, decoder, vocab)
    else:
        ids, alphas = transformer_attention(encoder_out, decoder, vocab)
    ids = ids[0]
    words = [vocab.idx2word.get(i, "<UNK>") for i in ids]
    return words, alphas[0, :len(ids)].cpu().numpy()


def heat_overlay(ax, image, weights):
    """Draw the image and the 7x7 attention weights as a smooth heat-map over it."""
    w, h = image.size
    grid = weights.reshape(7, 7)
    grid = grid / grid.max()
    heat = Image.fromarray((grid * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    ax.imshow(image)
    ax.imshow(np.asarray(heat) / 255.0, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax.axis("off")


def draw_model_figure(title, samples, path):
    """samples: list of (image, words, alphas). One block of 2 rows x 7 tiles per image."""
    n = len(samples)
    fig = plt.figure(figsize=(1.6 * COLS, 4.4 * n + 0.9))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    outer = fig.add_gridspec(n, 1, hspace=0.30, left=0.01, right=0.99,
                             top=0.935 if n > 1 else 0.90, bottom=0.01)
    first_axes = []
    for i, (image, words, alphas) in enumerate(samples):
        inner = outer[i].subgridspec(2, COLS, wspace=0.04, hspace=0.30)
        for k in range(2 * COLS):
            ax = fig.add_subplot(inner[k // COLS, k % COLS])
            if k == 0:
                first_axes.append(ax)
                ax.imshow(image)
                ax.axis("off")
                ax.set_title("original", fontsize=12)
            elif k - 1 < min(len(words), MAX_WORDS):
                heat_overlay(ax, image, alphas[k - 1])
                ax.set_title(words[k - 1], fontsize=12)
            else:
                ax.axis("off")
    for ax, (image, words, alphas) in zip(first_axes, samples):
        pos = ax.get_position()
        text = "Caption: " + " ".join(words[:MAX_WORDS]) + (" ..." if len(words) > MAX_WORDS else "")
        fig.text(pos.x0, pos.y1 + 0.030, text, fontsize=12, va="bottom", ha="left", color="#222222")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", help="test image file names, e.g. 1003163366_44323f5815.jpg")
    parser.add_argument("--n_images", type=int, default=3)
    args = parser.parse_args()

    device = get_device()
    vocab = Vocabulary()
    vocab.load()
    with open(TEST_CSV, "r", encoding="utf-8") as f:
        names = sorted({row["image"] for row in csv.DictReader(f)})

    models = {}
    for name, (arch, _) in MODEL_REGISTRY.items():
        _, encoder, decoder = load_model(name, vocab, device)
        models[name] = (arch, encoder, decoder)

    if args.images:
        chosen = args.images
    else:
        # Same random sample as figure 7 (seed 42), then more random images if needed.
        candidates = random.Random(SEED).sample(names, 6) + random.Random(SEED + 1).sample(names, min(40, len(names)))
        chosen = []
        for name in dict.fromkeys(candidates):
            image = Image.open(IMAGES_DIR / name).convert("RGB")
            ok = all(len(caption_with_attention(a, e, d, vocab, image, device)[0]) <= MAX_WORDS
                     for a, e, d in models.values())          # both captions short enough to draw
            if ok:
                chosen.append(name)
            if len(chosen) == args.n_images:
                break
    if not chosen:
        raise SystemExit("No test image with short captions was found. Choose some with --images file1.jpg file2.jpg")
    print("Images:", chosen)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    titles = {"final_lstm": ("LSTM + soft attention: where the model looks for each word", "fig8_lstm_attention.png"),
              "final_transformer": ("Transformer: cross-attention to the image for each word (mean of heads and layers)",
                                    "fig9_transformer_attention.png")}
    for name, (arch, encoder, decoder) in models.items():
        samples = []
        for img_name in chosen:
            image = Image.open(IMAGES_DIR / img_name).convert("RGB")
            words, alphas = caption_with_attention(arch, encoder, decoder, vocab, image, device)
            print(f"[{name}] {img_name}: {' '.join(words)}")
            samples.append((image, words, alphas))
        title, filename = titles[name]
        print("Saved:", draw_model_figure(title, samples, FIGURES_DIR / filename))


if __name__ == "__main__":
    main()
