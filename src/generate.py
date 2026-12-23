"""Caption generation (greedy decoding) for the LSTM and Transformer models.

Used by evaluate.py (Phase 7), attention_viz.py (Phase 8) and the demo app (Phase 9).

Caption one image from the command line:
    python src/generate.py --image path/to/image.jpg --model transformer_weight_decay
"""
import argparse
import math
from pathlib import Path

import torch
from PIL import Image

from config import (
    CHECKPOINT_DIR, EMBED_DIM, DECODER_DIM, ATTENTION_DIM, ENCODER_DIM,
    D_MODEL, NHEAD, NUM_DECODER_LAYERS, DIM_FEEDFORWARD, TRANSFORMER_DROPOUT,
    PAD_TOKEN, START_TOKEN, END_TOKEN,
)
from vocabulary import Vocabulary
from transforms import eval_transform
from models.encoder import EncoderCNN
from models.lstm_decoder import DecoderLSTM
from models.transformer_decoder import DecoderTransformer

MAX_LEN = 30  # longest caption we allow the model to generate (in words)

# model name -> (architecture, checkpoint file name in CHECKPOINT_DIR)
MODEL_REGISTRY = {
    "lstm_baseline": ("lstm", "lstm_best.pth"),
    "lstm_weight_decay": ("lstm", "lstm_weight_decay_best.pth"),
    "transformer_baseline": ("transformer", "transformer_best.pth"),
    "transformer_weight_decay": ("transformer", "transformer_weight_decay_best.pth"),
}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(name, vocab, device, checkpoint_dir=CHECKPOINT_DIR):
    """Build encoder + decoder, load the saved weights, and put both in eval mode."""
    arch, filename = MODEL_REGISTRY[name]
    ckpt = torch.load(Path(checkpoint_dir) / filename, map_location="cpu")

    encoder = EncoderCNN(fine_tune=False)
    if arch == "lstm":
        decoder = DecoderLSTM(len(vocab), EMBED_DIM, DECODER_DIM, ATTENTION_DIM, ENCODER_DIM)
    else:
        decoder = DecoderTransformer(
            len(vocab), D_MODEL, NHEAD, NUM_DECODER_LAYERS,
            DIM_FEEDFORWARD, TRANSFORMER_DROPOUT, ENCODER_DIM,
        )
    encoder.load_state_dict(ckpt["encoder_state"])
    decoder.load_state_dict(ckpt["decoder_state"])
    encoder.to(device).eval()
    decoder.to(device).eval()
    return arch, encoder, decoder


def _cut_at_end(tokens, end_id):
    """Keep only the words before the first <END> token."""
    out = []
    for row in tokens.tolist():
        out.append(row[:row.index(end_id)] if end_id in row else row)
    return out


@torch.no_grad()
def greedy_lstm(encoder_out, decoder, vocab, max_len=MAX_LEN):
    """At every step, feed the word the model just predicted (no teacher forcing)."""
    device = encoder_out.device
    batch = encoder_out.size(0)
    start, end = vocab.word2idx[START_TOKEN], vocab.word2idx[END_TOKEN]

    h, c = decoder.init_hidden_state(encoder_out)
    prev = torch.full((batch,), start, dtype=torch.long, device=device)
    tokens, alphas = [], []
    for _ in range(max_len):
        emb = decoder.embedding(prev)
        context, alpha = decoder.attention(encoder_out, h)
        h, c = decoder.lstm_cell(torch.cat([emb, context], dim=1), (h, c))
        prev = decoder.fc(h).argmax(dim=1)
        tokens.append(prev)
        alphas.append(alpha)
    tokens = torch.stack(tokens, dim=1)   # [B, max_len]
    alphas = torch.stack(alphas, dim=1)   # [B, max_len, 49] attention over the 7x7 grid
    return _cut_at_end(tokens, end), alphas


@torch.no_grad()
def greedy_transformer(encoder_out, decoder, vocab, max_len=MAX_LEN):
    """Re-run the decoder on the words generated so far, then take the last position."""
    device = encoder_out.device
    batch = encoder_out.size(0)
    start, end = vocab.word2idx[START_TOKEN], vocab.word2idx[END_TOKEN]

    memory = decoder.encoder_proj(encoder_out)
    seq = torch.full((batch, 1), start, dtype=torch.long, device=device)
    done = torch.zeros(batch, dtype=torch.bool, device=device)
    for _ in range(max_len):
        x = decoder.embedding(seq) * math.sqrt(decoder.d_model)
        x = decoder.pos_encoding(x)
        mask = decoder.generate_causal_mask(seq.size(1), device)
        out = decoder.transformer_decoder(tgt=x, memory=memory, tgt_mask=mask)
        nxt = decoder.fc(out[:, -1, :]).argmax(dim=-1)
        seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
        done |= (nxt == end)
        if done.all():
            break
    return _cut_at_end(seq[:, 1:], end), None


@torch.no_grad()
def generate_batch(arch, encoder, decoder, images, vocab):
    """images: [B, 3, 224, 224] -> (list of word-id lists, LSTM attention or None)."""
    encoder_out = encoder(images)
    if arch == "lstm":
        return greedy_lstm(encoder_out, decoder, vocab)
    return greedy_transformer(encoder_out, decoder, vocab)


def ids_to_text(ids, vocab):
    skip = {PAD_TOKEN, START_TOKEN, END_TOKEN}
    words = [vocab.idx2word.get(i, "<UNK>") for i in ids]
    return " ".join(w for w in words if w not in skip)


@torch.no_grad()
def caption_image(image_path, arch, encoder, decoder, vocab, device):
    image = Image.open(image_path).convert("RGB")
    x = eval_transform(image).unsqueeze(0).to(device)
    ids, _ = generate_batch(arch, encoder, decoder, x, vocab)
    return ids_to_text(ids[0], vocab)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="path to any .jpg/.png image")
    parser.add_argument("--model", default="transformer_weight_decay", choices=list(MODEL_REGISTRY))
    args = parser.parse_args()

    device = get_device()
    vocab = Vocabulary()
    vocab.load()
    arch, encoder, decoder = load_model(args.model, vocab, device)
    print(f"[{args.model}] {caption_image(args.image, arch, encoder, decoder, vocab, device)}")
