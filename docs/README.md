# 📚 Lab 2 study notes

These notes explain the code in this repo from the ground up. They assume you know what a neural network is and roughly how backpropagation works, and nothing else.

| # | Section | Code it covers | Status |
|---|---|---|---|
| 0 | [**Notebook map: what calls what**](00_notebook_map.md) | `Deepcompression.ipynb` (every cell → module) | ✅ |
| 1 | [**The model: VGG16 & VGG16_half**](01_model_vgg16.md) | `vgg16.py` (+ the `forward` of `pruned_layers.py`) | ✅ |
| 2 | [**Training, fine-tuning & testing**](02_training_train_util.md) | `train_util.py` | ✅ |
| 3 | [**Pruning**](03_pruning.md) | `pruned_layers.py`, `prune.py` (+ Cells 8–21) | ✅ |
| 4 | Quantization (K-means weight sharing) | `quantize.py` | ⏳ later |
| 5 | Huffman coding | `huffman_coding.py` | ⏳ later |
| 6 | Compression ratio & wrap-up | `Deepcompression.ipynb` Cells 28–30 | ⏳ later |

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
