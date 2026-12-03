# 📚 Lab 2 study notes

These notes explain the code in this repo from the ground up. They assume you know what a neural network is and roughly how backpropagation works, and nothing else.

| # | Section | Code it covers | Status |
|---|---|---|---|
| 0 | [**Notebook map: what calls what**](00_notebook_map.md) | `Deepcompression.ipynb` (every cell → module) | ✅ |
| 1 | [**The model: VGG16 & VGG16_half**](01_model_vgg16.md) | `vgg16.py` (+ the `forward` of `pruned_layers.py`) | ✅ |
| 2 | [**Training, fine-tuning & testing**](02_training_train_util.md) | `train_util.py` | ✅ |
| 3 | [**Pruning**](03_pruning.md) | `pruned_layers.py`, `prune.py` (+ Cells 8–21) | ✅ |
| 4 | [**Quantization (K-means weight sharing)**](04_quantization.md) | `quantize.py` (+ Cells 23–25) | ✅ |
| 5 | [**Huffman coding**](05_huffman_coding.md) | `huffman_coding.py` (+ Cells 27–28) | ✅ |
| 6 | [**Compression ratio & report check**](06_compression_and_report_check.md) | Cell 30 + `mmoza_project_2_report.pdf` vs outputs | ✅ |

**"The math with numbers" sections.** Every section has a worked example with small numbers you can check by hand, plus the same quantity measured on your real checkpoints:

| Section | Toy example | On your checkpoints |
|---|---|---|
| [§1.13](01_model_vgg16.md#s1-13) | 4×4 convolution; BatchNorm on one channel | first-layer filters; 15 dead channels |
| [§2.15](02_training_train_util.md#s2-15) | softmax → loss → p − y → one SGD step (loss 0.741 → 0.555); momentum; weight decay | per-layer weight scale, init vs trained |
| [§3.13](03_pruning.md#s3-13) | 4×4 matrix pruned at q = 37.5 (t = 0.06875) | c6 histogram, fc1 mask, dead filters |
| [§4.3](04_quantization.md#s4-3) | same matrix, K-means with k = 4, iteration by iteration | c6 codebook, SQNR per layer, bits vs accuracy |
| [§5.3](05_huffman_coding.md#s5-3) | same matrix, Huffman tree and 19-bit stream | per-layer code lengths vs entropy |
| [§6.1](06_compression_and_report_check.md#s6-1) | same matrix: 26.9× | 63.7×, and 21× with the index stored |

The same 4×4 matrix runs through Sections 3 → 4 → 5 → 6, so you can follow one example through the whole pipeline.

> **What was verified, and how:** all structural numbers (sparsity, codebooks, Huffman lengths, compression ratio) were recomputed from the checkpoints in `ckpts/` without any training. Accuracies were checked against the outputs saved in the notebook (CIFAR-10 couldn't be downloaded in the environment used to write these notes). See [§6.7](06_compression_and_report_check.md#s6-7).

## How to read these pages
- Every code excerpt has a tag like **`[M3]`** and a header link **`vgg16.py L74–L76 ↗`**. Click the header link to open those exact lines on GitHub.
- Under each excerpt, **"Explained in →"** jumps to the paragraph that explains it. Each explanation has a **"Code: [M3]"** link that jumps back up to the excerpt.
- 💡 boxes are side questions (Python / PyTorch "why is it written like this?").
- ⚠️ boxes are quirks or small bugs in the code worth knowing about when you re-implement it.
- Links point at commit `e7cdfa5`, so the line numbers always match even if the code changes later.

## Where everything sits

```mermaid
flowchart LR
    NB["Deepcompression.ipynb<br/>(the driver)"] --> V["vgg16.py<br/>VGG16_half model"]
    NB --> T["train_util.py<br/>train / finetune / test"]
    NB --> P["prune.py"] --> PL["pruned_layers.py<br/>PrunedConv / PruneLinear"]
    NB --> Q["quantize.py"]
    NB --> H["huffman_coding.py"]
    NB --> S["summary.py"]
    V --> PL
    T -. uses the masks from .-> PL
```
