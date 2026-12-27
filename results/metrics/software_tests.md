| ID | Category | Test case | Expected result | Actual result | Result |
|---|---|---|---|---|---|
| T01 | Data pipeline | Split files: sizes and captions per image | 80/10/10 split by image, 5 captions for every image | train / val / test = 6472 / 809 / 810 images; 5 captions per image: True | PASS |
| T02 | Data pipeline | No image appears in two splits | 0 images in more than one split | images found in more than one split: 0 | PASS |
| T03 | Data pipeline | Vocabulary is built from training captions only | rebuilding from train.csv gives exactly vocab.json | vocabulary rebuilt from train.csv alone: 2658 tokens; identical to vocab.json: True | PASS |
| T04 | Data pipeline | Special tokens have fixed ids | <PAD>=0, <START>=1, <END>=2, <UNK>=3 | <PAD>, <START>, <END>, <UNK> have ids [0, 1, 2, 3] | PASS |
| T05 | Data pipeline | Unknown words become <UNK> | made-up word is encoded as <UNK> | 'a zzzqqq dog' -> ids [1, 12, 3, 661, 2] (the made-up word became <UNK>) | PASS |
| T06 | Data pipeline | Image preprocessing | tensor 3 x 224 x 224, finite, ImageNet-normalised | tensor shape (3, 224, 224), values from -0.99 to 1.68 | PASS |
| T07 | Data pipeline | Padding and collation of captions | short captions padded with <PAD> (id 0) | padded captions [[1, 5, 6, 2], [1, 7, 2, 0]], lengths [4, 3] | PASS |
| T08 | Models | Checkpoints load and match the training log | both load; stored validation loss equals the logged value | both load without error; final_lstm: file 2.6466 vs training log 2.6466; final_transformer: file 2.6284 vs training log 2.6284 | PASS |
| T09 | Models | Padding is ignored in the loss | <PAD> positions do not change the loss | loss 8.3680; same without the <PAD> positions: True; unchanged when <PAD> logits change: True | PASS |
| T10 | Models | Transformer causal mask | a word cannot see later words | mask is upper-triangular: True; changing the last word leaves earlier outputs unchanged: True; changes only the last output: True | PASS |
| T11 | Generation | Captions for unseen test images | non-empty captions, at most 30 words | 1003163366_44323f5815.jpg -> LSTM: 'A woman is sitting on a bench with a small child in a park.' / Transformer: 'A man with a black and white dog is laying on a bench ... | PASS |
| T12 | Generation | Generation stops correctly and output is clean | length limit respected; no special tokens in the text | 20 images x 2 models: longest caption 20 words (limit 30); captions containing <PAD>, <START> or <END>: 0 | PASS |
| T13 | Generation | Same image twice | identical captions (greedy decoding) | same image captioned twice gives the same captions: True | PASS |
| T14 | Generation | Batch of images versus one image | same captions | 4 images x 2 models, caption in a batch vs alone: 0 differences | PASS |
| T15 | Robustness / demo | Grey-scale image | accepted and captioned | grey image accepted, converted to RGB; LSTM: 'A man in a white and blue [unknown word] is [unknown word] a [unknown word].' / Transformer: 'A person is sitting on a [u... | PASS |
| T16 | Robustness / demo | Transparent PNG | accepted; transparency becomes white | transparent PNG accepted; transparent area became white: (255, 255, 255) | PASS |
| T17 | Robustness / demo | Very small image (16 x 16 pixels) | rejected with a clear message (minimum 32 pixels) | rejected with the message: "The image is too small (16 x 16 pixels). Each side needs at least 32 pixels." | PASS |
| T18 | Robustness / demo | Text file renamed to .jpg | rejected with a clear message | rejected with the message: "This file is not a valid image. Please upload a JPG or PNG photo." | PASS |
| T19 | Robustness / demo | Empty file | rejected with a clear message | rejected with the message: "The file is empty." | PASS |
| T20 | Robustness / demo | Very large image (5000 x 4000 pixels) | accepted, shrunk to 2000 pixels, captioned | 5000 x 4000 image shrunk to 2000 x 1600; LSTM: 'A person is [unknown word] a [unknown word] [unknown word].' / Transformer: 'A group of [unknown word] are [unknown wor... | PASS |
| T21 | Robustness / demo | Outside the training domain: all-black image | no crash; a caption (may be wrong) is returned | LSTM: 'A [unknown word] [unknown word] [unknown word] [unknown word] [unknown word].' / Transformer: 'A [unknown word] [unknown word] [unknown word] [unknown word] [un... | PASS |
| T22 | Robustness / demo | Outside the training domain: all-white image | no crash; a caption (may be wrong) is returned | LSTM: 'A person is [unknown word] through a [unknown word].' / Transformer: 'A person is holding a [unknown word] [unknown word].' | PASS |
| T23 | Robustness / demo | Outside the training domain: random-noise image | no crash; a caption (may be wrong) is returned | LSTM: 'A woman in a blue and white shirt is standing on a [unknown word].' / Transformer: 'A group of people stand on a [unknown word].' | PASS |
| T24 | Robustness / demo | Outside the training domain: picture of text (no photo) | no crash; a caption (may be wrong) is returned | LSTM: 'A man is [unknown word] a [unknown word].' / Transformer: 'A [unknown word] [unknown word] [unknown word] [unknown word] [unknown word] [unknown word] [unknown ... | PASS |
| T25 | Robustness / demo | Own photos in app/samples/ (optional) | extra rows for your own photos | folder app/samples is empty or missing, so this check was skipped | SKIP |
