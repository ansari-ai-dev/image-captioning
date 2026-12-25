"""Phase 7: evaluate the two FINAL trained models on the TEST set (greedy decoding).

Run this ONCE, after all tuning is finished (the test set must stay untouched until now):
    python evaluate.py

Outputs (saved under RESULTS_DIR, which is on Google Drive when you run in Colab):
    metrics/test_metrics.csv                  one row per model (BLEU, CIDEr, speed, size, caption stats)
    predictions/<model>_predictions.csv       generated caption + 5 references + CIDEr for every test image
    predictions/failure_cases.csv             the 10 lowest-CIDEr test images for every model
"""
import argparse
import csv
import time
from collections import Counter, defaultdict

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider

from config import TEST_CSV, IMAGES_DIR, SEED, RESULTS_DIR, METRICS_DIR
from vocabulary import Vocabulary, normalize_caption
from transforms import eval_transform
from generate import (
    MODEL_REGISTRY, MAX_LEN, get_device, load_model, generate_batch, ids_to_text,
)
from experiment_utils import count_parameters

PRED_DIR = RESULTS_DIR / "predictions"


class TestImages(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        image = Image.open(IMAGES_DIR / self.names[i]).convert("RGB")
        return eval_transform(image), i


def load_test_references():
    """image name -> list of reference captions (normalized the same way as in training)."""
    refs = defaultdict(list)
    with open(TEST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs[row["image"]].append(normalize_caption(row["caption"]))
    return dict(refs)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate_all(arch, encoder, decoder, vocab, names, device, batch_size, workers):
    """Caption every test image. Also measures pure generation time (encoder + decoder)."""
    loader = DataLoader(TestImages(names), batch_size=batch_size, shuffle=False, num_workers=workers)

    # Warm-up run, so GPU start-up time is not counted in the speed measurement.
    generate_batch(arch, encoder, decoder, torch.zeros(2, 3, 224, 224, device=device), vocab)
    sync(device)

    hyps, gen_time = {}, 0.0
    for images, idxs in tqdm(loader, desc=f"generate [{arch}]"):
        images = images.to(device)
        sync(device)
        t0 = time.perf_counter()
        ids, _ = generate_batch(arch, encoder, decoder, images, vocab)
        sync(device)
        gen_time += time.perf_counter() - t0
        for i, seq in zip(idxs.tolist(), ids):
            hyps[names[i]] = ids_to_text(seq, vocab)
    return hyps, gen_time


@torch.no_grad()
def single_image_latency_ms(arch, encoder, decoder, vocab, names, device, n):
    """Average time to caption ONE image (batch size 1), like a real demo app."""
    times = []
    for name in names[:n]:
        image = Image.open(IMAGES_DIR / name).convert("RGB")
        x = eval_transform(image).unsqueeze(0).to(device)
        sync(device)
        t0 = time.perf_counter()
        generate_batch(arch, encoder, decoder, x, vocab)
        sync(device)
        times.append(time.perf_counter() - t0)
    return 1000 * sum(times) / len(times)


def compute_metrics(refs, hyps, names):
    gts = {n: refs[n] for n in names}
    res = {n: [hyps[n]] for n in names}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)   # [BLEU-1, BLEU-2, BLEU-3, BLEU-4]
    cider, cider_per_image = Cider().compute_score(gts, res)
    return bleu, cider, [float(s) for s in cider_per_image]


def caption_statistics(hyps):
    """Simple numbers for the error analysis: repetition, generic captions, unknown words."""
    caps = list(hyps.values())
    n = len(caps)
    top_caption, top_count = Counter(caps).most_common(1)[0]

    def has_repeated_bigram(caption):
        words = caption.split()
        bigrams = list(zip(words, words[1:]))
        return len(bigrams) != len(set(bigrams))

    return {
        "avg_caption_len": round(sum(len(c.split()) for c in caps) / n, 2),
        "distinct_captions_pct": round(100 * len(set(caps)) / n, 1),
        "top_caption_share_pct": round(100 * top_count / n, 1),
        "top_caption": top_caption,
        "repeated_bigram_pct": round(100 * sum(has_repeated_bigram(c) for c in caps) / n, 1),
        "unk_caption_pct": round(100 * sum("<UNK>" in c for c in caps) / n, 1),
        "unique_words_used": len({w for c in caps for w in c.split()}),
    }


def save_predictions(model_name, names, refs, hyps, cider_scores):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{model_name}_predictions.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "generated", "cider", "ref1", "ref2", "ref3", "ref4", "ref5"])
        for name, score in zip(names, cider_scores):
            r = (refs[name] + [""] * 5)[:5]
            writer.writerow([name, hyps[name], round(score, 4)] + r)
    return path


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY), choices=list(MODEL_REGISTRY))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--latency_n", type=int, default=50)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = get_device()
    hardware = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({hardware})")

    vocab = Vocabulary()
    vocab.load()
    refs = load_test_references()
    names = sorted(refs)
    print(f"Test images: {len(names)} | references per image: {sorted({len(v) for v in refs.values()})}")

    rows, failures = [], []
    for model_name in args.models:
        print(f"\n=== {model_name} ===")
        arch, encoder, decoder = load_model(model_name, vocab, device)

        hyps, gen_time = generate_all(arch, encoder, decoder, vocab, names, device,
                                      args.batch_size, args.workers)
        bleu, cider, cider_scores = compute_metrics(refs, hyps, names)
        stats = caption_statistics(hyps)
        latency = single_image_latency_ms(arch, encoder, decoder, vocab, names, device, args.latency_n)

        enc_total, _ = count_parameters(encoder)
        dec_total, _ = count_parameters(decoder)
        rows.append({
            "model": model_name,
            "architecture": arch,
            "decoding": "greedy",
            "max_len": MAX_LEN,
            "n_test_images": len(names),
            "bleu1": round(100 * bleu[0], 2),
            "bleu2": round(100 * bleu[1], 2),
            "bleu3": round(100 * bleu[2], 2),
            "bleu4": round(100 * bleu[3], 2),
            "cider": round(100 * cider, 2),
            **stats,
            "decoder_params": dec_total,
            "total_params": enc_total + dec_total,
            "model_size_mb": round((enc_total + dec_total) * 4 / 1e6, 1),
            "batch_ms_per_image": round(1000 * gen_time / len(names), 2),
            "single_image_ms": round(latency, 1),
            "hardware": hardware,
            "seed": SEED,
        })
        save_predictions(model_name, names, refs, hyps, cider_scores)

        worst = sorted(zip(cider_scores, names))[:10]
        for score, name in worst:
            failures.append({
                "model": model_name, "image": name, "cider": round(score, 4),
                "generated": hyps[name], "ref1": refs[name][0], "ref2": refs[name][1],
            })

        r = rows[-1]
        print(f"BLEU-1..4: {r['bleu1']} / {r['bleu2']} / {r['bleu3']} / {r['bleu4']} | CIDEr: {r['cider']}")
        print(f"Speed: {r['batch_ms_per_image']} ms/img (batched), {r['single_image_ms']} ms/img (single)")
        print(f"Example: {names[0]} -> {hyps[names[0]]}")

        del encoder, decoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(METRICS_DIR / "test_metrics.csv", rows)
    write_csv(PRED_DIR / "failure_cases.csv", failures)

    print("\n=== SUMMARY (scores x100, greedy decoding, test set) ===")
    print(f"{'model':26s} {'B1':>6s} {'B2':>6s} {'B3':>6s} {'B4':>6s} {'CIDEr':>7s} {'ms/img':>7s}")
    for r in rows:
        print(f"{r['model']:26s} {r['bleu1']:6.2f} {r['bleu2']:6.2f} {r['bleu3']:6.2f} "
              f"{r['bleu4']:6.2f} {r['cider']:7.2f} {r['batch_ms_per_image']:7.2f}")
    print(f"\nSaved: {METRICS_DIR / 'test_metrics.csv'}")
    print(f"Saved: {PRED_DIR}")


if __name__ == "__main__":
    main()
