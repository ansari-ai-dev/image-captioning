"""Phase 7 figures. Run after evaluate.py:
    python phase7_figures.py

Creates (in RESULTS_DIR/figures):
    fig5_metrics_comparison.png     BLEU-1..4 and CIDEr for all models
    fig6_efficiency_comparison.png  inference speed, decoder size, training time
    fig7_qualitative_examples.png   6 random test images with captions from both final models
"""
import csv
import random
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import METRICS_DIR, FIGURES_DIR, RESULTS_DIR, IMAGES_DIR, SEED

PRED_DIR = RESULTS_DIR / "predictions"

LABELS = {
    "lstm_baseline": "LSTM",
    "lstm_weight_decay": "LSTM + WD",
    "transformer_baseline": "Transformer",
    "transformer_weight_decay": "Transformer + WD",
}
# Training time in minutes, copied from the Phase 6 experiment logs (experiments.csv).
TRAIN_MIN = {
    "lstm_baseline": 102.8,
    "lstm_weight_decay": 102.7,
    "transformer_baseline": 46.0,
    "transformer_weight_decay": 53.1,
}
# Final model of each architecture, chosen in Phase 6 by lowest validation loss.
FINAL_LSTM = "lstm_baseline"
FINAL_TRANSFORMER = "transformer_weight_decay"
COLORS = ["#4C72B0", "#8FA9D3", "#DD8452", "#EDB48E"]


def read_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_metrics(rows):
    metrics = [("bleu1", "BLEU-1"), ("bleu2", "BLEU-2"), ("bleu3", "BLEU-3"),
               ("bleu4", "BLEU-4"), ("cider", "CIDEr")]
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, row in enumerate(rows):
        xs = [i + (k - (len(rows) - 1) / 2) * width for i in range(len(metrics))]
        vals = [float(row[m]) for m, _ in metrics]
        bars = ax.bar(xs, vals, width, label=LABELS[row["model"]], color=COLORS[k % 4])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([n for _, n in metrics])
    ax.set_ylabel("Score (x100)")
    ax.set_title("Test-set caption quality (greedy decoding, higher is better)")
    ax.legend()
    fig.tight_layout()
    path = FIGURES_DIR / "fig5_metrics_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_efficiency(rows):
    labels = [LABELS[r["model"]] for r in rows]
    panels = [
        ("Inference time per image (ms, batched)", [float(r["batch_ms_per_image"]) for r in rows]),
        ("Decoder parameters (millions)", [int(r["decoder_params"]) / 1e6 for r in rows]),
        ("Training time (minutes)", [TRAIN_MIN[r["model"]] for r in rows]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (title, vals) in zip(axes, panels):
        bars = ax.bar(labels, vals, color=COLORS[:len(rows)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    fig.tight_layout()
    path = FIGURES_DIR / "fig6_efficiency_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_qualitative(n_images=6):
    lstm = {r["image"]: r for r in read_csv(PRED_DIR / f"{FINAL_LSTM}_predictions.csv")}
    trans = {r["image"]: r for r in read_csv(PRED_DIR / f"{FINAL_TRANSFORMER}_predictions.csv")}
    chosen = random.Random(SEED).sample(sorted(lstm), n_images)   # random, not cherry-picked

    fig, axes = plt.subplots(n_images, 2, figsize=(11, 2.9 * n_images),
                             gridspec_kw={"width_ratios": [1, 1.7]})
    for row_axes, name in zip(axes, chosen):
        img_ax, txt_ax = row_axes
        img_ax.imshow(Image.open(IMAGES_DIR / name).convert("RGB"))
        img_ax.axis("off")
        wrap = lambda s: textwrap.fill(s, 62)
        text = (f"Reference:\n{wrap(lstm[name]['ref1'])}\n\n"
                f"LSTM:\n{wrap(lstm[name]['generated'])}\n\n"
                f"Transformer:\n{wrap(trans[name]['generated'])}")
        txt_ax.axis("off")
        txt_ax.text(0, 0.5, text, va="center", ha="left", fontsize=9)
    fig.tight_layout()
    path = FIGURES_DIR / "fig7_qualitative_examples.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv(METRICS_DIR / "test_metrics.csv")
    order = list(LABELS)
    rows = sorted(rows, key=lambda r: order.index(r["model"]))
    print("Saved:", fig_metrics(rows))
    print("Saved:", fig_efficiency(rows))
    print("Saved:", fig_qualitative())


if __name__ == "__main__":
    main()
