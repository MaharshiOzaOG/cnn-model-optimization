# Lab 2 study guide: Deep Compression

## 1. The big picture
Han et al., *Deep Compression* (2015): shrink a trained network in three stacked steps, each multiplying the savings.

```
trained FP32 model ──prune──▶ sparse model ──fine-tune──▶ ──K-means──▶ 4-bit indices + codebook ──Huffman──▶ variable-length bits
     3.81M weights            85% zeros                     16 shared values/layer               ~3.35 bits avg
```
ratio = (nonzero/total) × (quant_bits/32) × (huffman_len/quant_bits)

## 2. Concepts, in the order you implemented them

### A. Baseline training (Assignment 1)
- `VGG16_half` = VGG-16 with channels halved (32…256). Global average pooling (`feat.mean(3).mean(2)`) replaces flattening, so the classifier is 256→256→256→10.
- SGD + momentum 0.9, weight decay 5e-4, `MultiStepLR` dividing LR by 10 at 50% and 75% of epochs. Augmentation: random crop with padding 4 + horizontal flip.
- Only conv/linear *weights* are counted/compressed; BatchNorm params and biases are ignored.

### B. Magnitude pruning (Assignment 2)
Idea: small weights contribute little → set them to 0 and remember where with a binary `mask`.
- **Percentage**: `threshold = np.percentile(|W|, q)` → every layer loses exactly q%.
- **Std**: `threshold = s · std(W)` → each layer's sparsity adapts to its own distribution.
- Your finding: at the same 73% overall sparsity, std kept 79.8% accuracy vs 50.0% for percentage, because std pruned less in sensitive layers.
- Sweep (no fine-tune): s=0.25→91.6%, 0.5→89.9%, 0.75→79.8%, 1.0→31.1%, 1.25→14.7%. Accuracy falls off a cliff past ~60% sparsity *without retraining*.

### C. Fine-tuning with masks (Assignment 3)
After `loss.backward()`, multiply each weight's `.grad` by its mask so pruned weights get zero updates.
Caveat worth understanding: with **weight decay / momentum**, SGD can still nudge masked weights (decay is added inside `optimizer.step()`, after your grad masking). Since they are exactly 0 here, decay keeps them 0 and momentum buffers start at 0, so it works; a more robust version also re-applies `weight.data *= mask` after `step()`.

**Iterative pruning** (the key to 40×): prune 40% → fine-tune 15 ep → 60% → … → 85%. Each step removes a bit, lets the network recover. Note: `prune_by_percentage` recomputes the percentile over *all* weights including already-zero ones, so q is the cumulative target sparsity.

### D. K-means weight sharing (Assignment 4)
Per layer: take the non-zero weights, cluster them into k = 2^bits centroids, replace each weight with its centroid. Storage becomes a `bits`-bit index per weight + a tiny k-entry FP32 codebook.
- Zeros are excluded so pruned positions stay 0.
- Results: 5-bit 90.49%, 4-bit 90.06% (chosen: lowest bits ≥ 89.5%), 3- and 2-bit collapse (2-bit 20.4%).
- The paper also *fine-tunes the centroids* (trained quantization); this lab skips that — a good extension.

### E. Huffman coding (Assignment 5)
Centroid usage is non-uniform, so frequent ones get short codes. Your implementation: count each centroid's occurrences → min-heap → repeatedly merge the 2 rarest, prefixing '0'/'1' → codes. Average length = Σ freq·len / Σ freq. Lossless (accuracy unchanged), 4 → 3.35 bits.

## 3. Known quirks in the code (good things to fix when you rewrite it)
1. `PrunedConv.__init__`: `self.mask = np.ones_like([out, in, k, k])` makes a length-4 array, not a full mask. Harmless only because pruning overwrites it; should be `np.ones((out, in, k, k))`.
2. Huffman counting uses `np.isclose(weight, c, atol=1e-5)`; two centroids closer than 1e-5 would double-count. Using K-means `labels_` directly is exact.
3. `train()` saves the best epoch to `net_before_pruning.pt` in the CWD, but the notebook saves the *final* epoch to Drive afterward — those can differ.
4. `num_workers=16` is too high for most laptops / Windows; use 2–4.
5. `summary.py` has `"\%"` → SyntaxWarning; use `"%%"` or plain `%`.
6. `huffman_coding()` is called on "the model" but is just analysis — it doesn't change weights; that's why accuracy is identical.

## 4. Running it

### Can it run locally? Yes.
Your HP Victus with an **RTX 3050** (4–6 GB VRAM) is plenty for VGG16_half at batch 128. Rough times: baseline 200 epochs ≈ 2–4 h; iterative pruning 60 epochs ≈ 1 h; quantization/Huffman minutes (CPU K-means). CPU-only also works for *evaluating* the checkpoints, just not for training.

### Setup (Windows, PowerShell)
```
git clone https://github.com/MaharshiOzaOG/cnn-model-optimization.git
cd cnn-model-optimization
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scikit-learn matplotlib jupyter
python -c "import torch; print(torch.cuda.is_available())"
```
CIFAR-10 (~170 MB) downloads automatically to `./data` on first run.

### Notebook changes needed locally
The notebook's first cell mounts Google Drive. Replace it with:
```python
import os, torch, numpy as np
checkpoint_dir = 'ckpts'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```
Also set `num_workers` to 2 in `train_util.py` (Windows).

### Quick check using the saved checkpoints (no training)
```python
from vgg16 import VGG16_half
from train_util import test
from summary import summary
import torch
net = VGG16_half().to(device)
net.load_state_dict(torch.load('ckpts/net_after_quantization.pt', map_location=device))
summary(net); test(net)   # expect ~85% sparsity, ~90.06% accuracy
```
Swap in `net_before_pruning.pt` (≈91.9%) or `net_after_pruning.pt` (≈90.8%).

### Full pipeline order
1. Train baseline → `net_before_pruning.pt`
2. Part (c)/(d)/(e) experiments: reload baseline each time, prune, test, summary
3. Iterative prune + fine-tune `[40,60,75,85]` → `net_after_pruning.pt`
4. Bit sweep `[5,4,3,2]`, then quantize with 4 bits → `net_after_quantization.pt`, `codebook_vgg16.npy`
5. Huffman → `huffman_coding.npy`, `huffman_freq.npy`
6. Compute compression ratio

## 5. Re-implementation checkpoints (do it yourself, verify against the saved files)
- [ ] Write `prune_by_percentage` / `prune_by_std`; on the baseline, s=0.75 should give ≈73% sparsity.
- [ ] Write grad masking; after fine-tuning, `summary` sparsity must stay unchanged.
- [ ] Write K-means quantize; check each layer has ≤16 unique non-zero values at 4 bits (compare `ckpts/codebook_vgg16.npy`).
- [ ] Write Huffman; global average should be ≈3.35 bits (compare `ckpts/huffman_freq.npy`).
- [ ] Compute ratio ≥ 40×.
- [ ] Extensions: fine-tune centroids after quantization; per-layer bit widths; std-based iterative pruning.
