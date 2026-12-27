"""Phase 9: automatic software tests. Produces the test table for the report.

Run from the project folder (about 1-3 minutes on a laptop CPU):
    python src/run_tests.py
    python src/run_tests.py --only M G        # only some groups: D = data, M = models, G = generation, R = robustness

Saved in the metrics folder:  software_tests.csv  and  software_tests.md  (the table, ready to paste).
Optional: put your own photos in app/samples/ and they are added to the table as extra rows.
"""
import argparse
import contextlib
import csv
import io
import json
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from config import (
    TRAIN_CSV, VAL_CSV, TEST_CSV, VOCAB_PATH, IMAGES_DIR, CHECKPOINT_DIR, METRICS_DIR, PROJECT_ROOT,
    TRAIN_RATIO, VAL_RATIO, PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN,
)
from vocabulary import Vocabulary
from transforms import eval_transform
from dataset import collate_fn
from generate import MODEL_REGISTRY, MAX_LEN, generate_batch
from demo_engine import DemoEngine, ImageError, load_image_safely, MIN_SIDE, MAX_SIDE

SAMPLES_DIR = PROJECT_ROOT / "app" / "samples"
ROWS = []
_state = {"engine": None, "cache": {}}


# ------------------------------------------------------------------ helpers
def engine():
    if _state["engine"] is None:
        _state["engine"] = DemoEngine()
    return _state["engine"]


def vocab():
    return engine().vocab if _state["engine"] else _load_vocab()


def _load_vocab():
    v = Vocabulary()
    v.load()
    return v


def test_names():
    with open(TEST_CSV, "r", encoding="utf-8") as f:
        return sorted({row["image"] for row in csv.DictReader(f)})


def test_image(name):
    return Image.open(IMAGES_DIR / name).convert("RGB")


def run_cached(name):
    """Caption a test-split image with both models (each image only once)."""
    if name not in _state["cache"]:
        _state["cache"][name] = engine().run(test_image(name))
    return _state["cache"][name]


def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def both(results):
    return (f"LSTM: '{results['final_lstm']['caption']}' | "
            f"Transformer: '{results['final_transformer']['caption']}'")


def check(category, case, expected, fn):
    """Run one test. fn returns (actual text, True/False/None); None means skipped."""
    try:
        actual, ok = fn()
    except Exception as err:                       # a crash is a failed test, not a crashed script
        actual, ok = f"ERROR {type(err).__name__}: {err}", False
    result = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    ROWS.append({"id": f"T{len(ROWS) + 1:02d}", "category": category, "test_case": case,
                 "expected": expected, "actual": actual, "result": result})
    print(f"{ROWS[-1]['id']} {result:4s} {case}")


# ------------------------------------------------------------------ D: data pipeline
def split_counters():
    out = {}
    for name, path in (("train", TRAIN_CSV), ("val", VAL_CSV), ("test", TEST_CSV)):
        with open(path, "r", encoding="utf-8") as f:
            out[name] = Counter(row["image"] for row in csv.DictReader(f))
    return out


def t_split_sizes():
    c = split_counters()
    total = sum(len(v) for v in c.values())
    n_train, n_val = int(total * TRAIN_RATIO), int(total * VAL_RATIO)
    sizes = (len(c["train"]), len(c["val"]), len(c["test"]))
    five = all(set(v.values()) == {5} for v in c.values())
    ok = sizes == (n_train, n_val, total - n_train - n_val) and five
    return f"train / val / test = {sizes[0]} / {sizes[1]} / {sizes[2]} images; 5 captions per image: {five}", ok


def t_no_leakage():
    c = split_counters()
    a, b, t = set(c["train"]), set(c["val"]), set(c["test"])
    overlap = (a & b) | (a & t) | (b & t)
    return f"images found in more than one split: {len(overlap)}", len(overlap) == 0


def t_vocab_train_only():
    v = Vocabulary()
    with contextlib.redirect_stdout(io.StringIO()):
        v.build(TRAIN_CSV)
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        saved = json.load(f)
    same = v.word2idx == saved
    return f"vocabulary rebuilt from train.csv alone: {len(v.word2idx)} tokens; identical to vocab.json: {same}", same


def t_special_tokens():
    w = _load_vocab().word2idx
    ids = [w[PAD_TOKEN], w[START_TOKEN], w[END_TOKEN], w[UNK_TOKEN]]
    return f"<PAD>, <START>, <END>, <UNK> have ids {ids}", ids == [0, 1, 2, 3]


def t_unknown_word():
    v = _load_vocab()
    ids = v.encode("a zzzqqq dog")
    w = v.word2idx
    ok = ids[0] == w[START_TOKEN] and ids[-1] == w[END_TOKEN] and ids[2] == w[UNK_TOKEN] \
        and ids[1] != w[UNK_TOKEN] and ids[3] != w[UNK_TOKEN]
    return f"'a zzzqqq dog' -> ids {ids} (the made-up word became <UNK>)", ok


def t_transform():
    x = eval_transform(Image.new("RGB", (640, 480), (120, 60, 200)))
    ok = tuple(x.shape) == (3, 224, 224) and bool(torch.isfinite(x).all()) and -2.2 <= x.min() and x.max() <= 2.7
    return f"tensor shape {tuple(x.shape)}, values from {x.min():.2f} to {x.max():.2f}", ok


def t_collate():
    img = torch.zeros(3, 224, 224)
    images, padded, lengths = collate_fn([(img, torch.tensor([1, 5, 6, 2])), (img, torch.tensor([1, 7, 2]))])
    ok = tuple(padded.shape) == (2, 4) and padded[1].tolist() == [1, 7, 2, 0] and lengths.tolist() == [4, 3]
    return f"padded captions {padded.tolist()}, lengths {lengths.tolist()}", ok


# ------------------------------------------------------------------ M: models
def t_checkpoints():
    engine()                                        # strict load_state_dict happens inside load_model
    with open(METRICS_DIR / "experiments_all.csv", "r", encoding="utf-8") as f:
        logged = {r["experiment_id"]: float(r["best_val_loss"]) for r in csv.DictReader(f)}
    parts, ok = [], True
    for name, (_, filename) in MODEL_REGISTRY.items():
        stored = float(torch.load(CHECKPOINT_DIR / filename, map_location="cpu")["val_loss"])
        match = name in logged and abs(stored - logged[name]) < 0.001
        ok = ok and match
        parts.append(f"{name}: file {stored:.4f} vs training log {logged.get(name)}")
    return "both load without error; " + "; ".join(parts), ok


def t_padding_loss():
    size = len(vocab())
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 5, size, generator=g)
    targets = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 0, 0, 0]])
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    loss = criterion(logits.reshape(-1, size), targets.reshape(-1))
    keep = targets.reshape(-1) != 0
    manual = F.cross_entropy(logits.reshape(-1, size)[keep], targets.reshape(-1)[keep])
    changed = logits.clone()
    changed[targets == 0] = torch.randn(int((targets == 0).sum()), size, generator=g) * 50   # change logits at <PAD> positions
    loss2 = criterion(changed.reshape(-1, size), targets.reshape(-1))
    ok = abs(loss - manual) < 1e-6 and abs(loss - loss2) < 1e-6
    return f"loss {loss:.4f}; same without the <PAD> positions: {abs(loss - manual) < 1e-6}; unchanged when <PAD> logits change: {abs(loss - loss2) < 1e-6}", ok


def t_causal_mask():
    eng = engine()
    _, _, dec = eng.models["final_transformer"]
    dev = eng.device
    mask = dec.generate_causal_mask(5, dev).cpu()
    mask_ok = bool((mask == torch.triu(torch.ones(5, 5), diagonal=1).bool()).all())
    torch.manual_seed(0)
    enc_out = torch.randn(1, 49, 2048, device=dev)
    a = torch.tensor([[1, 10, 11, 12, 13, 14, 2]], device=dev)
    b = a.clone()
    b[0, 5] = 15                                    # change only the LAST input word
    with torch.no_grad():
        la, _ = dec(enc_out, a)
        lb, _ = dec(enc_out, b)
    earlier_same = torch.allclose(la[:, :5], lb[:, :5], atol=1e-5)
    last_differs = not torch.allclose(la[:, 5], lb[:, 5], atol=1e-5)
    ok = mask_ok and earlier_same and last_differs
    return (f"mask is upper-triangular: {mask_ok}; changing the last word leaves earlier outputs unchanged: "
            f"{earlier_same}; changes only the last output: {last_differs}"), ok


# ------------------------------------------------------------------ G: generation
def t_unseen_images():
    names = test_names()[:3]
    ok = True
    for n in names:
        for r in run_cached(n).values():
            ok = ok and 0 < len(r["words"]) <= MAX_LEN
    return f"{names[0]} -> {both(run_cached(names[0]))}", ok


def t_stop_and_clean():
    names = test_names()[:20]
    longest, bad = 0, 0
    for n in names:
        for r in run_cached(n).values():
            longest = max(longest, len(r["words"]))
            bad += any(w in (PAD_TOKEN, START_TOKEN, END_TOKEN) for w in r["words"])
    return (f"{len(names)} images x 2 models: longest caption {longest} words (limit {MAX_LEN}); "
            f"captions containing <PAD>, <START> or <END>: {bad}"), longest <= MAX_LEN and bad == 0


def t_deterministic():
    img = test_image(test_names()[0])
    first, second = engine().run(img), engine().run(img)
    same = all(first[k]["caption"] == second[k]["caption"] for k in first)
    return f"same image captioned twice gives the same captions: {same}", same


def t_batch_consistency():
    eng = engine()
    imgs = [test_image(n) for n in test_names()[:4]]
    x = torch.stack([eval_transform(i) for i in imgs]).to(eng.device)
    mismatches = 0
    for arch, encoder, decoder in eng.models.values():
        batch_ids, _ = generate_batch(arch, encoder, decoder, x, eng.vocab)
        for i in range(len(imgs)):
            single_ids, _ = generate_batch(arch, encoder, decoder, x[i:i + 1], eng.vocab)
            mismatches += batch_ids[i] != single_ids[0]
    return f"4 images x 2 models, caption in a batch vs alone: {mismatches} differences", mismatches == 0


# ------------------------------------------------------------------ R: robustness and the demo
def t_grayscale():
    img = load_image_safely(png_bytes(Image.new("L", (300, 200), 128)))
    res = engine().run(img)
    return f"grey image accepted, converted to {img.mode}; {both(res)}", img.mode == "RGB"


def t_transparent_png():
    img = load_image_safely(png_bytes(Image.new("RGBA", (300, 200), (255, 0, 0, 0))))
    ok = img.mode == "RGB" and img.getpixel((10, 10)) == (255, 255, 255)
    engine().run(img)
    return f"transparent PNG accepted; transparent area became white: {img.getpixel((10, 10))}", ok


def t_small_image():
    try:
        load_image_safely(png_bytes(Image.new("RGB", (16, 16), (10, 10, 10))))
    except ImageError as err:
        return f"rejected with the message: \"{err}\"", "too small" in str(err)
    return "the image was accepted", False


def t_not_an_image():
    try:
        load_image_safely(b"hello, this is only a text file renamed to photo.jpg")
    except ImageError as err:
        return f"rejected with the message: \"{err}\"", "not a valid image" in str(err)
    return "the file was accepted", False


def t_empty_file():
    try:
        load_image_safely(b"")
    except ImageError as err:
        return f"rejected with the message: \"{err}\"", True
    return "the file was accepted", False


def t_large_image():
    img = load_image_safely(png_bytes(Image.new("RGB", (5000, 4000), (30, 90, 160))))
    res = engine().run(img)
    return f"5000 x 4000 image shrunk to {img.width} x {img.height}; {both(res)}", max(img.size) == MAX_SIDE


def make_ood_images():
    rng = np.random.default_rng(0)
    text = Image.new("RGB", (400, 300), (255, 255, 255))
    ImageDraw.Draw(text).text((120, 140), "HELLO WORLD", fill=(0, 0, 0))
    return [
        ("all-black image", Image.new("RGB", (400, 300), (0, 0, 0))),
        ("all-white image", Image.new("RGB", (400, 300), (255, 255, 255))),
        ("random-noise image", Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))),
        ("picture of text (no photo)", text),
    ]


def make_ood_check(img):
    def fn():
        res = engine().run(img)
        ok = all(isinstance(r["caption"], str) for r in res.values())
        return both(res), ok
    return fn


def sample_check(path):
    def fn():
        img = load_image_safely(path.read_bytes())
        res = engine().run(img)
        return both(res), all(isinstance(r["caption"], str) for r in res.values())
    return fn


# ------------------------------------------------------------------ main
def save_table():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "software_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
        w.writeheader()
        w.writerows(ROWS)

    def cell(text, n=170):
        text = str(text).replace("|", "/").replace("\n", " ")
        return text if len(text) <= n else text[:n - 3] + "..."

    lines = ["| ID | Category | Test case | Expected result | Actual result | Result |",
             "|---|---|---|---|---|---|"]
    for r in ROWS:
        lines.append(f"| {r['id']} | {r['category']} | {cell(r['test_case'])} | {cell(r['expected'])} | "
                     f"{cell(r['actual'])} | {r['result']} |")
    (METRICS_DIR / "software_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=list("DMGR"), default=list("DMGR"))
    args = parser.parse_args()
    D, M, G, R = ("D" in args.only, "M" in args.only, "G" in args.only, "R" in args.only)

    if D:
        c = "Data pipeline"
        check(c, "Split files: sizes and captions per image", "80/10/10 split by image, 5 captions for every image", t_split_sizes)
        check(c, "No image appears in two splits", "0 images in more than one split", t_no_leakage)
        check(c, "Vocabulary is built from training captions only", "rebuilding from train.csv gives exactly vocab.json", t_vocab_train_only)
        check(c, "Special tokens have fixed ids", "<PAD>=0, <START>=1, <END>=2, <UNK>=3", t_special_tokens)
        check(c, "Unknown words become <UNK>", "made-up word is encoded as <UNK>", t_unknown_word)
        check(c, "Image preprocessing", "tensor 3 x 224 x 224, finite, ImageNet-normalised", t_transform)
        check(c, "Padding and collation of captions", "short captions padded with <PAD> (id 0)", t_collate)
    if M:
        c = "Models"
        check(c, "Checkpoints load and match the training log", "both load; stored validation loss equals the logged value", t_checkpoints)
        check(c, "Padding is ignored in the loss", "<PAD> positions do not change the loss", t_padding_loss)
        check(c, "Transformer causal mask", "a word cannot see later words", t_causal_mask)
    if G:
        c = "Generation"
        check(c, "Captions for unseen test images", "non-empty captions, at most 30 words", t_unseen_images)
        check(c, "Generation stops correctly and output is clean", "length limit respected; no special tokens in the text", t_stop_and_clean)
        check(c, "Same image twice", "identical captions (greedy decoding)", t_deterministic)
        check(c, "Batch of images versus one image", "same captions", t_batch_consistency)
    if R:
        c = "Robustness / demo"
        check(c, "Grey-scale image", "accepted and captioned", t_grayscale)
        check(c, "Transparent PNG", "accepted; transparency becomes white", t_transparent_png)
        check(c, f"Very small image (16 x 16 pixels)", f"rejected with a clear message (minimum {MIN_SIDE} pixels)", t_small_image)
        check(c, "Text file renamed to .jpg", "rejected with a clear message", t_not_an_image)
        check(c, "Empty file", "rejected with a clear message", t_empty_file)
        check(c, "Very large image (5000 x 4000 pixels)", f"accepted, shrunk to {MAX_SIDE} pixels, captioned", t_large_image)
        for label, img in make_ood_images():
            check(c, f"Outside the training domain: {label}", "no crash; a caption (may be wrong) is returned", make_ood_check(img))
        photos = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if SAMPLES_DIR.exists() else []
        if photos:
            for p in photos:
                check(c, f"Own photo: {p.name}", "no crash; a caption (may be wrong) is returned", sample_check(p))
        else:
            check(c, "Own photos in app/samples/ (optional)", "extra rows for your own photos",
                  lambda: ("folder app/samples is empty or missing, so this check was skipped", None))

    save_table()
    n_pass = sum(r["result"] == "PASS" for r in ROWS)
    n_fail = sum(r["result"] == "FAIL" for r in ROWS)
    n_skip = sum(r["result"] == "SKIP" for r in ROWS)
    print(f"\n{n_pass} passed, {n_fail} failed, {n_skip} skipped  ({len(ROWS)} tests)")
    print("Saved:", METRICS_DIR / "software_tests.csv", "and", METRICS_DIR / "software_tests.md")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
