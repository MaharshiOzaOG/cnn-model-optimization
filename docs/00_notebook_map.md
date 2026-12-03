# Section 0 — The notebook map: what calls what

[Index](README.md) · [Section 1: Model ➡](01_model_vgg16.md)

`Deepcompression.ipynb` is the **driver**. It contains almost no algorithms of its own. Each cell imports a function from a `.py` module, calls it with the settings for one assignment question, and saves the result. This page lists every code cell, what it calls, and which section of these notes explains it.

> **How to open a cell:** each **`Cell N` ↗** link opens the notebook's *source* view on GitHub with that cell's lines highlighted. "Cell N" is the N-th cell from the top, counting markdown cells too. GitHub's normal notebook view doesn't number cells, so use the first line shown in the table to find it there.

---

## 0.1 The whole pipeline in one picture

```mermaid
flowchart TD
    C2["Cell 2 · setup<br/>checkpoint_dir, device"] --> C3["Cell 3 · imports<br/>vgg16, train_util, prune, quantize, huffman_coding, summary"]
    C3 --> C5["Cell 5 · VGG16_half() + train()<br/>→ net_before_pruning.pt"]
    C5 --> C6["Cell 6 · load + test()<br/>91.90%"]
    C6 --> C8["Cell 8 · load baseline"]
    C8 --> C10["Cell 10 · prune(std, s=0.75)<br/>test + summary"]
    C10 --> C12["Cell 12 · s-sweep<br/>reload → prune(std, s) → test"]
    C12 --> C14["Cell 14 · plot"]
    C14 --> C17["Cell 17 · prune(percentage, q=73.08)"]
    C17 --> C20["Cell 20 · ITERATIVE<br/>prune(percentage, q) + finetune_after_prune()<br/>q = 40, 60, 75, 85 → net_after_pruning.pt"]
    C20 --> C21["Cell 21 · compare before/after<br/>summary + test"]
    C21 --> C23["Cells 23–25 · quantize_whole_model()<br/>→ net_after_quantization.pt, codebook"]
    C23 --> C27["Cells 27–28 · huffman_coding()<br/>→ huffman_coding.npy, huffman_freq.npy"]
    C27 --> C30["Cell 30 · compression ratio ≈ 63.7×"]
```

---

## 0.2 Cell-by-cell table

| Cell | First line | Calls | Module | Assignment | Explained in |
|---|---|---|---|---|---|
| [**Cell 2** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L51-L68) | `from google.colab import drive` | `drive.mount`, sets `checkpoint_dir`, `device` | — (Colab) | setup | [§0.3](#s0-3) |
| [**Cell 3** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L99-L108) | `from vgg16 import VGG16, VGG16_half` | imports | all | setup | [§0.4](#s0-4) |
| [**Cell 5** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L128-L138) | `# Initialize model` | `VGG16_half()`, `train(...)`, `torch.save` | vgg16, train_util | A1 | [§1.12](01_model_vgg16.md#s1-12), [§2.13](02_training_train_util.md#s2-13) |
| [**Cell 6** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L178-L195) | `# Initialize model` | `VGG16_half()`, `load_state_dict`, `test` | vgg16, train_util | A1 | [§2.13](02_training_train_util.md#s2-13) |
| [**Cell 8** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L228-L235) | `# Load the baseline model` | `VGG16_half()`, `load_state_dict` | vgg16 | A2 | [§3.8](03_pruning.md#s3-8) |
| [**Cell 10** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L341-L352) | `print("=== Part (c)` | `prune(net,'std',s=0.75)`, `test`, `summary` | prune → pruned_layers | A2(c) | [§3.8](03_pruning.md#s3-8) |
| [**Cell 12** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L653-L666) | `s_values = [...]` | loop: `load_state_dict` → `prune(std, s)` → `test`, `summary` | prune | A2(d) | [§3.8](03_pruning.md#s3-8) |
| [**Cell 14** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L712-L754) | `import matplotlib.pyplot` | plotting only | — | A2(d) | [§3.8](03_pruning.md#s3-8) |
| [**Cell 17** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L861-L881) | `# Use the sparsity obtained` | `prune(net,'percentage',q=73.08)`, `test`, `summary` | prune | A2(e) | [§3.8](03_pruning.md#s3-8) |
| [**Cell 20** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L916-L949) | `# Initialize model` … `ITERATIVE PRUNING` | loop: `prune(percentage,q)` → `finetune_after_prune` → `test`; `torch.save` | prune, train_util | A3, A6 | [§3.9](03_pruning.md#s3-9), [§2.11](02_training_train_util.md#s2-11) |
| [**Cell 21** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1085-L1111) | `print("=== COMPARING MODELS` | `summary`, `test` on both checkpoints | summary, train_util | A3 | [§3.9](03_pruning.md#s3-9) |
| [**Cell 23** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1172-L1203) | `# Initialize model` … `5-BIT` | `quantize_whole_model(net, bits=5)`, `test` | quantize | A4(a) | [§4.7](04_quantization.md#s4-7) |
| [**Cell 24** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1323-L1357) | `# Initialize model` … `OPTIMAL BIT` | loop bits 5,4,3,2 | quantize | A4(b) | [§4.7](04_quantization.md#s4-7), [§4.8](04_quantization.md#s4-8) |
| [**Cell 25** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1406-L1443) | `# Initialize model` … `optimal_bits = 4` | final 4-bit quantize + save | quantize | A4, A6 | [§4.7](04_quantization.md#s4-7) |
| [**Cell 27** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1550-L1604) | `print("=== STARTING HUFFMAN` | `huffman_coding(net, centers)` + save | huffman_coding | A5 | [§5.7](05_huffman_coding.md#s5-7) |
| [**Cell 28** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1632-L1661) | `import numpy as np` … `GLOBAL HUFFMAN` | average code length | — | A5(c) | [§5.7](05_huffman_coding.md#s5-7) |
| [**Cell 30** ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1694-L1713) | `# Provided values` | compression-ratio formula | — | A6 | [§6.1](06_compression_and_report_check.md#s6-1) |

---

<a id="s0-3"></a>
## 0.3 Cell 2: setup

<a id="n2"></a>
**[N2]** · [`Deepcompression.ipynb` Cell 2 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L51-L68) · Explained in → [§0.3](#s0-3)
```python
from google.colab import drive
import os, torch, numpy as np
drive.mount('/content/drive')
checkpoint_dir = '/content/drive/MyDrive/vgg16_checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

Code: [N2](#n2)

- **Google Drive** is mounted because a Colab machine is wiped when the session ends. Every `.pt` / `.npy` is saved under `checkpoint_dir` so it survives.
- `device` here is the notebook's own variable. Each module (`train_util.py`, `pruned_layers.py`, `quantize.py`, `huffman_coding.py`) also computes its **own** `device` the same way. They agree because they run on the same machine.
- **Running locally:** replace this cell with `checkpoint_dir = 'ckpts'` plus the `device` line. All later cells then read and write the repo's `ckpts/` folder.

---

<a id="s0-4"></a>
## 0.4 Cell 3: imports, i.e. how the notebook reaches the `.py` files

<a id="n3"></a>
**[N3]** · [`Deepcompression.ipynb` Cell 3 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L99-L108) · Explained in → [§0.4](#s0-4)
```python
from vgg16 import VGG16, VGG16_half
from train_util import train, finetune_after_prune, test
from quantize import quantize_whole_model
from huffman_coding import huffman_coding
from summary import summary
from prune import prune
```

Code: [N3](#n3)

`from vgg16 import VGG16_half` tells Python: find `vgg16.py` in the current folder, run it once, and give me its `VGG16_half` class. That's why all `.py` files must sit **next to the notebook** (Colab: uploaded to `/content`; locally: the repo root).

The modules import each other too. Every one of them imports `pruned_layers`, because that's where the layer classes live:

```mermaid
flowchart LR
    NB[Deepcompression.ipynb] --> vgg16.py
    NB --> train_util.py
    NB --> prune.py
    NB --> quantize.py
    NB --> huffman_coding.py
    NB --> summary.py
    vgg16.py --> PL[pruned_layers.py]
    train_util.py --> PL
    prune.py --> PL
    quantize.py --> PL
    huffman_coding.py --> PL
    summary.py --> PL
```

> 💡 **Side question: I edited a `.py` file but the notebook still runs the old code. Why?**
> Python imports a module only **once** per session. After editing, restart the kernel (or use `importlib.reload(module)`) and re-run Cell 3.

---

## 0.5 The checkpoint trail

| File | Written by | Read by | Contains |
|---|---|---|---|
| `net_before_pruning.pt` | Cell 5 (and `train()` itself) | Cells 6, 8, 12, 17, 20, 21 | trained full-precision weights |
| `net_after_pruning.pt` | Cell 20 (and `finetune_after_prune()` itself) | Cells 21, 23, 24, 25 | 85%-sparse weights |
| `net_after_quantization.pt` | Cell 25 | Cell 27 | weights replaced by 16 shared values per layer |
| `codebook_vgg16.npy` | Cell 25 | Cell 27 | the 16 centroids of each layer |
| `huffman_coding.npy`, `huffman_freq.npy` | Cell 27 | Cell 28 | Huffman code and frequency of each centroid |

Every stage **reloads** its input from Drive instead of trusting the variable `net` in memory. That makes each cell runnable on its own after a Colab disconnect.

[Index](README.md) · [Section 1: Model ➡](01_model_vgg16.md)
