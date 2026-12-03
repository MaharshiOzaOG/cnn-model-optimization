# Section 6 — Compression ratio, and checking the report against the outputs

[⬅ Section 5: Huffman coding](05_huffman_coding.md) · [Index](README.md) · [Notebook map](00_notebook_map.md)

> **Goal of this section:** put the three stages together into the single number the assignment asks for (63.7×), see what that number does and doesn't count, and then check **every claim in `mmoza_project_2_report.pdf`** against the notebook outputs and the checkpoints in `ckpts/`.

**Contents**
- [6.1 The formula, term by term](#s6-1)
- [6.2 Where the 63.7× comes from, stage by stage](#s6-2)
- [6.3 What the formula does not count](#s6-3)
- [6.4 Report check: every claim vs notebook vs checkpoints](#s6-4)
- [6.5 The two report issues, visualised](#s6-5)
- [6.6 Suggested corrected wording](#s6-6)
- [6.7 How this was verified, and what could not be](#s6-7)

---

<a id="s6-1"></a>
## 6.1 The formula, term by term

The assignment (Section 6 of the handout) defines the compression rate as the **fraction of storage left**:

```math
\text{ratio} \;=\;
\underbrace{\frac{\text{nonzero\_params}}{\text{total\_params}}}_{\text{pruning}}
\;\times\;
\underbrace{\frac{\text{quant\_bits}}{32}}_{\text{quantization}}
\;\times\;
\underbrace{\frac{\text{huffman\_length}}{\text{quant\_bits}}}_{\text{Huffman}}
\qquad\qquad
\text{compression} = \frac{1}{\text{ratio}}
```

Each factor is "how much of the previous stage is left". Multiplying them works because each stage shrinks what the previous one left behind.

| | toy 4×4 matrix (Sections [3](03_pruning.md#s3-13)–[5](05_huffman_coding.md#s5-3)) | your VGG16_half |
|---|---|---|
| pruning factor | 10 / 16 = 0.625 | 571,759 / 3,811,680 = **0.1500** |
| quantization factor | 2 / 32 = 0.0625 | 4 / 32 = **0.125** |
| Huffman factor | 1.9 / 2 = 0.95 | 3.3494 / 4 = **0.8374** |
| ratio (product) | 0.0371 | **0.01570** |
| **compression** | **26.9×** | **63.7×** |

Note that the quant_bits cancel: $`\frac{\text{quant\_bits}}{32}\cdot\frac{\text{huffman\_length}}{\text{quant\_bits}} = \frac{\text{huffman\_length}}{32}`$. So the formula is just

```math
\text{compression} = \frac{32 \times \text{total\_params}}{\text{huffman\_length} \times \text{nonzero\_params}}
= \frac{32 \times 3{,}811{,}680}{3.3494 \times 571{,}759} = 63.7
```

that is, **(bits of the dense model) / (Huffman bits of the surviving weights)**.

<a id="n30"></a>
**[N30]** · [`Deepcompression.ipynb` Cell 30 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1694-L1713) · Explained in → [§6.1](#s6-1) (Assignment 6)
```python
total_surviving_parameters = 571759           # from summary() of net_after_pruning.pt (Cell 21)
total_parameters_before_pruning = 3811680
quantized_bits = 4; original_bits = 32
global_average_huffman_length = 3.3494        # from Cell 28
quantized_bits_before_huffman = 4.0
compression_ratio = (571759/3811680) * (4/32) * (3.3494/4.0)    # = 0.0157
compression_multiplier = 1 / compression_ratio                  # = 63.7×
```

Code: [N30](#n30)

---

<a id="s6-2"></a>
## 6.2 Where the 63.7× comes from, stage by stage

![size per stage](figures/c_size_stages.png)

```mermaid
flowchart LR
    A["dense FP32<br/>3,811,680 weights × 32 b<br/><b>14,889 KB</b><br/>acc 91.90%"] -->|"prune 85% (×6.7)"| B["571,759 × 32 b<br/><b>2,233 KB</b><br/>acc 90.81%"]
    B -->|"4-bit K-means (×8)"| C["571,759 × 4 b<br/><b>279 KB</b><br/>acc 90.06%"]
    C -->|"Huffman (×1.19)"| D["571,759 × 3.35 b<br/><b>234 KB</b><br/>acc 90.06%"]
```

| Stage | What shrinks | Factor | Cumulative | Accuracy | Lossy? |
|---|---|---|---|---|---|
| Pruning (Cells 20–21) | **how many** weights | ×6.67 | 6.7× | 90.81% (−1.09) | yes, healed by fine-tuning |
| Quantization (Cell 25) | **bits per** weight: 32 → 4 | ×8 | 53.3× | 90.06% (−0.75) | yes |
| Huffman (Cells 27–28) | **average** bits: 4 → 3.35 | ×1.19 | **63.7×** | 90.06% (±0) | no |

Pruning and quantization do almost all of the work (6.7 × 8 = 53×). Huffman adds the last 19%, and it's free in accuracy.

---

<a id="s6-3"></a>
## 6.3 What the formula does not count

The formula only counts **the values of the surviving weights**. That's the definition the assignment uses, so 63.7× is the correct answer to the assignment. A real compressed file would also need:

| Extra item | Size | Why it's needed |
|---|---|---|
| **where** the non-zeros are (sparse index) | bitmask: 1 bit × 3,811,680 = **465 KB**; or 4-bit relative offsets (the paper's scheme): ≈ **381 KB** | after pruning, a decoder must know which positions the 571,759 values go back into |
| codebooks | 16 layers × 16 centroids × 32 b = **1 KB** | to turn each index back into a float |
| BatchNorm γ/β and biases | 5,770 learnable values ≈ **22.5 KB** in FP32 (plus 5,263 running-statistics entries) | never pruned or quantized in this lab |

**Honest end-to-end estimates** (weights + index + codebooks, computed from your checkpoints):

| Storage scheme | Total | Compression |
|---|---|---|
| lab formula (values only) | 234 KB | **63.7×** |
| + bitmask index + codebooks | 700 KB | **21.3×** |
| + 4-bit relative index (with filler entries for gaps > 16) + codebooks | 615 KB | **24.2×** |

So the index costs more than the weight values themselves. The Deep Compression paper handles this by storing **relative** offsets and Huffman-coding those too. Implementing that is a good extension. It isn't required here, but it's worth one sentence in the report.

---

<a id="s6-4"></a>
## 6.4 Report check: every claim vs notebook vs checkpoints

Legend: ✅ consistent · ⚠️ number or wording should be adjusted · ❌ incorrect

| # | Report says | Notebook output / checkpoint shows | Verdict |
|---|---|---|---|
| A1 | baseline **91.90%**, loss 0.3656 | Cell 6: `Test Loss=0.3656, Test accuracy=0.9190` | ✅ |
| A2c | s = 0.75 → **73.08%** sparse, **1,026,200** non-zeros, **79.84%** | Cell 10 ✓. I also re-computed every layer's sparsity from `ckpts/net_before_pruning.pt` and it matches Cell 10 to 6 decimals | ✅ |
| A2d | s = 0.25 → 44.1%, **91.60%**; s = 1.00 → **31.09%**; s = 1.25 → **14.73%** | Cell 12 ✓ (s = 0.5: 61.6%, 89.89%, not mentioned in the report) | ✅ |
| A2d plot | accuracy drop computed from `baseline_acc = 0.90` | Cell 14 hard-codes 0.90; the real baseline is 0.9190 | ⚠️ every drop is 1.90 points too small, and the first one is negative ([§6.5](#s6-5)) |
| A2d plot | accuracy and sparsity on two y-axes (`twinx`) | Cell 14 | ⚠️ hard to read; plot accuracy vs sparsity on one axis ([§3.13](03_pruning.md#s3-13)) |
| A2e | q = 73.08 → **49.96%**; std is better | Cell 17 ✓ (73.0774% sparse, 1,026,205 non-zeros) | ✅ |
| A2e | "deeper convolutional layers remained ~55% sparse … up to ~88%" | Cell 10: **middle** layers c4–c7 are 55–57%; the **deepest** c12 = 84.9%, c13 = 88.5% | ❌ reversed ([§6.5](#s6-5)) |
| A3 | 571,759 of 3,811,680 (~85%), **90.81%**, loss 0.3419 | Cell 21 ✓; `net_after_pruning.pt` has exactly 571,759 non-zeros (84.9998%) | ✅ |
| A4a | 5-bit → **90.63%**, loss 0.3448 | **Cell 23 (the 5-bit cell that saved the b5 checkpoint) printed 90.49%, loss 0.3436.** 90.63% / 0.3448 is the 5-bit run inside the Cell 24 sweep | ⚠️ cite Cell 23, or say "90.49–90.63% over two runs" |
| A4b | 5/4/3/2 bits → 90.63 / 89.81 / 84.50 / 20.35% | Cell 24 ✓ | ✅ |
| A4b | "4-bit: 89.81% (**Final healed model** achieved 90.06%)" | Cell 25 only **re-runs K-means**: no training or healing happens. The +0.25 comes from a different random K-means start (`n_init=1`, no `random_state`, [§4.7](04_quantization.md#s4-7)) | ❌ wording |
| A4b, A6 | "satisfies the **>90%** target" | handout: **≥ 89.5%** accuracy and **> 40×** | ⚠️ your result passes either way; quote the real target |
| A5a | frequent clusters get "e.g. 1 or 2 bits" | the shortest code in your model is **2 bits** (c11–c13, fc1); no layer has a 1-bit code | ⚠️ nit |
| A5c | original 4.0000 bits; drops in every layer | Cell 27 ✓, all 16 layers < 4 | ✅ |
| A5c | "Layers 11–14 … between **2.9083 and 3.5297**" | layers 11–14 = 3.3949, 2.9083, 2.9433, 3.3962 → **2.9083–3.3962**. 3.5297 is layer 15 (fc2) | ❌ small slip |
| A5c | global "**~3.4** bits" | Cell 28 computed it exactly: **3.3494** | ⚠️ use the exact number |
| A5c | "additional **~15%** (calculated as 3.4 / 4.0)" | 3.4 / 4.0 = 0.85 is what's **left**; the saving is 1 − 3.3494/4 = **16.3%** | ⚠️ formula and number |
| A6 | **90.06%**, loss 0.3551 | Cell 25 and Cell 27 ✓ | ✅ |
| A6 | 85% pruning, 4-bit, Huffman | ✓ | ✅ |
| A6 | "**~62.7×**" | 62.7× is what you get with the rounded 3.4. Cell 30 uses 3.3494 → **63.7×** | ⚠️ use 63.7× |
| A6 | "> 40× target" | 63.7 > 40 | ✅ |
| A6 | "< 2% of the original memory" | 1 / 63.7 = **1.57%** | ✅ |
| A6 | "< 2% of its accuracy" | 91.90 − 90.06 = **1.84 points** | ✅ |
| A6 | all 6 checkpoint files | `ckpts/` has all 6 (+ `experiment_metadata.txt`) | ✅ |
| A6 | iterative pruning beats one-shot | one-shot to 86.6% (no fine-tune) → 14.73%; iterative 85% + fine-tune → 90.81% | ✅, but note one-shot + fine-tune was not tried, so this comparison mixes two effects |

**Summary:** every *measurement* in the report matches a notebook output. The problems are one reversed explanation (A2e), one mislabeled number (A4a uses the Cell 24 run instead of Cell 23), one wrong word ("healed"), three rounded or approximate figures in A5c/A6 (3.4 → 3.3494, 15% → 16.3%, 62.7× → 63.7×), a wrong layer range, and the plot baseline.

---

<a id="s6-5"></a>
## 6.5 The two report issues, visualised

**(1) The accuracy-drop plot (A2d) uses the wrong baseline.**

![accuracy drop fixed](figures/r_acc_drop_fixed.png)

```math
\text{drop}(s) = \text{acc}_{\text{baseline}} - \text{acc}(s): \qquad
0.9190 - 0.9160 = \mathbf{+0.0030} \quad\text{vs}\quad 0.90 - 0.9160 = \mathbf{-0.0160}
```

A negative "drop" would mean pruning 44% of the weights *raised* accuracy. It didn't; the baseline was just entered wrong. Fix: in Cell 14, `baseline_acc = 0.9190`.

**(2) Which layers std pruning spares (A2e).** std pruning removes $`|w| < s\,\sigma`$. How much that removes depends on the **shape** of each layer's weight distribution, not just its width:

```math
\text{Gaussian: } P(|w| < 0.75\,\sigma) = \operatorname{erf}\!\left(\tfrac{0.75}{\sqrt 2}\right) = 54.7\%
```

A layer whose weights are **sharply peaked at 0 with long tails** (high *kurtosis*) has much more than 54.7% of its weights inside ±0.75σ, because the long tails inflate σ.

![std sparsity vs kurtosis](figures/r_std_kurtosis.png)

*Each dot is one layer of `net_before_pruning.pt`. The middle layers c4–c7 are nearly Gaussian (excess kurtosis ≈ 0.6–1.1), so they lose ≈ 55%, right at the Gaussian line. c12 and c13 have kurtosis ≈ 124 and 144 (extremely peaked), so they lose 85–88.5%.*

So it's the **middle** layers that "remained ~55% sparse", and the **deepest** layers are pruned hardest. The report's conclusion (std adapts per layer, and that's why it beats percentage) is right; only the example is reversed.

---

<a id="s6-6"></a>
## 6.6 Suggested corrected wording

Paste-ready replacements for the report:

- **A2e explanation:** "…The std method is adaptive: because each layer's threshold is 0.75σ of *that layer*, near-Gaussian middle layers (c4–c7) lose only ~55% of their weights, while the deepest layers c12–c13, whose weights are sharply peaked around zero, lose 85–88%. The large, redundant deep layers absorb most of the pruning, so the network keeps more of its useful connections than with a uniform 73.08% cut."
- **A2d plot:** re-plot with `baseline_acc = 0.9190`, and put accuracy and sparsity on separate plots (or accuracy vs sparsity on one axis).
- **A4a:** "Applying 5-bit K-means quantization gave a test accuracy of 90.49% (loss 0.3436), compared with 90.81% for the pruned model. A second 5-bit run in the bit-width sweep gave 90.63%; the difference comes from K-means' random initialization."
- **A4b:** "4-bit: 89.81% in the sweep; the final 4-bit model (a separate K-means run, no retraining) achieved 90.06%." Change "> 90% target" to "the ≥ 89.5% accuracy requirement".
- **A5c:** "…In the four largest-saving layers (11–14) the average length is between 2.9083 and 3.3962 bits. The global average, weighted by the number of non-zero weights, is **3.3494 bits** (Cell 28), so Huffman coding removes a further 1 − 3.3494/4 = **16.3%** of the quantized storage."
- **A6:** "…reducing average bit length from 4.0 to 3.3494 bits … compression rate = 0.1500 × 0.125 × 0.8374 = 0.0157, i.e. **63.7×**." Optionally add: "This counts weight values only, as the assignment defines it. Storing the sparse positions as a bitmask would bring the end-to-end ratio to ≈ 21×."

---

<a id="s6-7"></a>
## 6.7 How this was verified, and what could not be

**Recomputed from your checkpoints** (no training; a small NumPy reader for the `.pt` files):

| Quantity | Source | Result |
|---|---|---|
| total / non-zero weights | `net_after_pruning.pt` | 3,811,680 / 571,759 ✓ |
| per-layer std-pruning sparsity at s = 0.75 | `net_before_pruning.pt` + the `prune_by_std` rule | equals Cell 10 for all 16 layers ✓ |
| 16 unique values per layer = codebook | `net_after_quantization.pt` vs `codebook_vgg16.npy` | ✓ all layers |
| zero pattern unchanged by quantization | pruning vs quantization checkpoints | ✓ |
| Huffman counts sum, prefix-free, average lengths | `huffman_freq.npy`, `huffman_coding.npy` + an independent Huffman build | ✓, 3.3494 global |
| compression ratio | the above | 63.69× ✓ |

**Not re-run here:** test-set **accuracy**. That needs the CIFAR-10 download (blocked in this sandbox) and PyTorch (not installable here). All accuracy numbers were checked against the outputs saved inside `Deepcompression.ipynb`, not re-measured. To re-measure them on your machine (GPU or CPU, no training, a few minutes), run from the repo root:

```python
import torch
from vgg16 import VGG16_half
from train_util import test                     # downloads the CIFAR-10 test set on first use (see §2.12)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
for f in ['net_before_pruning.pt', 'net_after_pruning.pt', 'net_after_quantization.pt']:
    net = VGG16_half().to(device)
    net.load_state_dict(torch.load(f'ckpts/{f}', map_location=device))
    print(f); test(net)                         # expect 0.9190, 0.9081, 0.9006
```

[⬅ Section 5: Huffman coding](05_huffman_coding.md) · [Index](README.md) · [Notebook map](00_notebook_map.md)
