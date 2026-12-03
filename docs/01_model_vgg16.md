# Section 1 — The model: `VGG16` and `VGG16_half`

[⬅ Notebook map](00_notebook_map.md) · [Index](README.md) · [Next: Training ➡](02_training_train_util.md)

> **Goal of this section:** by the end you should be able to rewrite `vgg16.py` from a blank file and explain every line: what VGG-16 is, what each layer does to the data, what `nn.Sequential`, `super().__init__()` and `forward` mean, and how the shapes flow from a 32×32 image to 10 class scores.

**Contents**
- [1.1 What VGG-16 is (the big picture)](#s1-1)
- [1.2 The building blocks: Conv, BatchNorm, ReLU, MaxPool, Linear](#s1-2)
- [1.3 The file's imports](#s1-3)
- [1.4 `class VGG16(nn.Module)` and `super().__init__()`](#s1-4)
- [1.5 `self.features = nn.Sequential(...)`: the convolution part](#s1-5)
- [1.6 `self.classifer`: the fully-connected part](#s1-6)
- [1.7 `forward()`: how data actually flows](#s1-7)
- [1.8 `VGG16_half`: the model this lab uses](#s1-8)
- [1.9 Inside `PrunedConv` / `PruneLinear` (only the model part)](#s1-9)
- [1.10 Parameter count, layer by layer](#s1-10)
- [1.11 Re-implementation checklist](#s1-11)
- [1.12 How the notebook uses `vgg16.py`](#s1-12)
- [1.13 The math with numbers: what each layer computes](#s1-13)

---

<a id="s1-1"></a>
## 1.1 What VGG-16 is

VGG-16 (Simonyan & Zisserman, Oxford **V**isual **G**eometry **G**roup, 2014) is a convolutional neural network (CNN) built on one simple rule:

> **Use only small 3×3 convolutions, stack many of them, and every so often halve the image size while increasing the number of channels.**

The "16" counts the layers that have weights: **13 convolution layers + 3 fully-connected layers = 16**. ReLU, BatchNorm and pooling are not counted.

```
                     ┌────────────── "features" (13 conv layers) ──────────────┐  ┌── "classifier" (3 FC) ──┐
image ─▶ [conv conv] pool ─▶ [conv conv] pool ─▶ [conv conv conv] pool ─▶ [conv conv conv] pool ─▶ [conv conv conv] pool ─▶ FC ─▶ FC ─▶ FC ─▶ class scores
          block 1             block 2              block 3                 block 4                  block 5
```

**Original VGG-16 (ImageNet) vs. the versions in this repo**

| | Original VGG-16 (paper) | `VGG16` in this repo | `VGG16_half` (**used in the lab**) |
|---|---|---|---|
| Input | 224×224×3 | 32×32×3 (CIFAR-10) | 32×32×3 |
| Channels per block | 64,128,256,512,512 | 64,128,256,512,512 | **32,64,128,256,256** |
| Classifier | 4096 → 4096 → 1000 | 512 → 512 → 10 | **256 → 256 → 10** |
| BatchNorm | no (added later) | yes | yes |
| Feature → classifier | flatten 7×7×512 | global average | global average |
| Weights | ~138 M | ~15 M | **3,811,680** |

"Half" means a **width multiplier of 0.5**: every layer has half the channels/units. The depth (16 layers) is the same.

![VGG16_half architecture](figures/vgg16_half_architecture.svg)

**Why this shape works (intuition):** early layers see small patches and learn edges and colours. Each pooling step halves height and width, so later 3×3 filters "see" a bigger part of the original image (the *receptive field* grows). Later layers combine edges into textures, parts (ears, wheels), then whole objects. Because the image gets smaller, we can afford more channels (more kinds of features) deeper in the network.

> 💡 **Side question: why stack two 3×3 convs instead of one 5×5?**
> Two 3×3 layers see a 5×5 area (three see 7×7), but use fewer weights (2·9C² = 18C² vs 25C²) and have an extra ReLU in between, so more non-linearity. That is VGG's main idea.

---

<a id="s1-2"></a>
## 1.2 The building blocks

Every line inside `nn.Sequential(...)` is one of these five layer types.

### (a) Convolution: `PrunedConv(in, out, kernel, stride, padding)` → wraps `nn.Conv2d`
A small filter (3×3 here) slides over the image. At each position it multiplies the 3×3 patch (for every input channel) by its weights and sums them into **one number**. Doing that at every position gives one output "feature map". A layer has `out` different filters, so it produces `out` feature maps (channels).

![3x3 convolution](figures/conv_3x3.svg)

| Argument in `PrunedConv(3, 32, 3, 1, 1)` | Meaning |
|---|---|
| `3` = `in_channels` | input has 3 channels (R, G, B) |
| `32` = `out_channels` | learn 32 filters → output has 32 channels |
| `3` = `kernel_size` | each filter is 3×3 |
| `1` = `stride` | move the filter 1 pixel at a time |
| `1` = `padding` | add a 1-pixel border of zeros so the output stays the same height/width |

Weight tensor shape: `[out, in, 3, 3]`. Output size: `(H + 2·padding − kernel)/stride + 1 = (32 + 2 − 3)/1 + 1 = 32`.

### (b) `nn.BatchNorm2d(C)`
For each of the C channels, it takes all the values in the current batch (all images × all pixels), shifts them to mean 0 and scales them to standard deviation 1. Then it applies a learned scale γ and shift β.

![BatchNorm](figures/batchnorm.svg)

Why: without it, the scale of each layer's outputs keeps changing as earlier layers learn, which makes training slow and sensitive to the learning rate. BatchNorm keeps each layer's inputs in a stable range, so you can use a large learning rate (this lab uses 0.1) and train deeper networks reliably.

- `BatchNorm2d` is for 4-D conv outputs `[batch, C, H, W]` (normalises over batch, H, W).
- `BatchNorm1d` is for 2-D FC outputs `[batch, features]` (normalises over the batch).
- It behaves differently in `net.train()` vs `net.eval()`. See [Section 2.9](02_training_train_util.md#s2-9).

### (c) `nn.ReLU(inplace=True)`
`ReLU(x) = max(0, x)`: keeps positives, zeros negatives. This is the non-linearity. Without it, 16 linear layers would collapse into one linear function. `inplace=True` overwrites the input tensor instead of allocating a new one, which saves GPU memory.

### (d) `nn.MaxPool2d(2)`
Splits each feature map into 2×2 squares and keeps the maximum of each. Height and width are halved, channels unchanged. It has **no weights**.

![ReLU and MaxPool](figures/maxpool_relu.svg)

### (e) Fully-connected: `PruneLinear(in, out)` → wraps `nn.Linear`
Every output is a weighted sum of all inputs plus a bias: `y = W·x + b`, with `W` of shape `[out, in]`. This is the classic neural-network layer you already know.

---

<a id="s1-3"></a>
## 1.3 Imports

<a id="m1"></a>
**[M1]** · [`vgg16.py` L1–L7 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/vgg16.py#L1-L7) · Explained in → [§1.3](#s1-3)
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

from pruned_layers import *
```

- `torch`: tensors (GPU-capable arrays) and autograd.
- `torch.nn as nn`: layer classes (`nn.Module`, `nn.Conv2d`, `nn.BatchNorm2d`, …).
- `F`, `math` and `np` are imported but not used in this file.
- `from pruned_layers import *` brings in `PrunedConv` and `PruneLinear`. These are our own layers: a normal conv/linear plus a `mask` that the pruning step uses later. **For the model, treat them as `nn.Conv2d` / `nn.Linear`.** See [§1.9](#s1-9).

---

<a id="s1-4"></a>
## 1.4 `class VGG16(nn.Module)` and `super().__init__()`

<a id="m2"></a>
**[M2]** · [`vgg16.py` L9–L12 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/vgg16.py#L9-L12) · Explained in → [§1.4](#s1-4)
```python
class VGG16(nn.Module):
    def __init__(self):
        super(VGG16, self).__init__()
        self.features = nn.Sequential(
```

Code: [M2](#m2)

**Every PyTorch model is a class that inherits from `nn.Module`.** It must do two things:

| Method | Runs when | Job |
|---|---|---|
| `__init__(self)` | once, at `net = VGG16_half()` | **create** the layers (allocate their weights) and store them as attributes |
| `forward(self, x)` | every time you call `net(x)` | **use** the layers: describe how input becomes output |

`nn.Module` gives your class a lot for free: `.parameters()` (all weights, for the optimizer), `.to(device)` (move to GPU), `.state_dict()` / `.load_state_dict()` (save/load checkpoints), `.train()` / `.eval()`, and `.named_modules()` (used by `prune.py`, `quantize.py` and `summary.py` to find every layer).

> 💡 **Side question: what does `super(VGG16, self).__init__()` do, and why is it needed?**
>
> `VGG16` is a *child* class of `nn.Module`. `super(...).__init__()` runs the **parent's** constructor first. `nn.Module.__init__` creates internal dictionaries (`_parameters`, `_modules`, `_buffers`, …).
>
> After that, whenever you write `self.features = <some nn.Module>`, `nn.Module` intercepts the assignment (via `__setattr__`) and **registers** the sub-module in `_modules`. Registration is what makes its weights appear in `net.parameters()`, get moved by `.to(device)`, and get saved in `state_dict()`.
>
> If you forget `super().__init__()`, the very next line `self.features = nn.Sequential(...)` crashes with:
> `AttributeError: cannot assign module before Module.__init__() call`
>
> `super(VGG16, self).__init__()` is the old Python 2 style. In Python 3 you can just write `super().__init__()`; they do the same thing.

```
            nn.Module  (parent: knows how to register, save, move, train/eval)
                ▲
                │ inherits
    ┌───────────┴───────────┐
  VGG16                VGG16_half        (children: only define WHICH layers and HOW data flows)
```

---

<a id="s1-5"></a>
## 1.5 `self.features = nn.Sequential(...)`: the convolution part

<a id="m3"></a>
**[M3]** · [`vgg16.py` L12–L26 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/vgg16.py#L12-L26) (first two blocks of `VGG16`) · Explained in → [§1.5](#s1-5)
```python
        self.features = nn.Sequential(
            PrunedConv(3, 64, 3, 1, 1),      # block 1, conv 1
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            PrunedConv(64, 64, 3, 1, 1),     # block 1, conv 2
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                 # 32×32 → 16×16
            PrunedConv(64, 128, 3, 1, 1),    # block 2, conv 1
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            PrunedConv(128, 128, 3, 1, 1),   # block 2, conv 2
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                 # 16×16 → 8×8
            # ... blocks 3, 4, 5 follow the same pattern (3 convs each) ...
        )
```

Code: [M3](#m3)

The repeating unit is always **Conv → BatchNorm → ReLU**:

```
x ──▶ PrunedConv ──▶ BatchNorm2d ──▶ ReLU ──▶
       (learn          (stabilise        (non-
        features)       the scale)        linearity)
```

and each block ends with **MaxPool2d(2)**.

Two rules that must always hold when you write this:
1. A conv's `in_channels` must equal the previous conv's `out_channels` (64 → 64, 64 → 128, …).
2. `BatchNorm2d(C)` must use the `C` of the conv right before it.

> 💡 **Side question: what is `nn.Sequential` and why use it?**
>
> `nn.Sequential(a, b, c)` is itself an `nn.Module` that holds a list of layers and, when called, runs them **in order**: `c(b(a(x)))`. It saves you from:
> 1. giving 44 layers 44 separate names (`self.conv1`, `self.bn1`, `self.relu1`, …), and
> 2. writing 44 lines in `forward()`.
>
> The layers are registered with numeric names `0, 1, 2, …`. That's why checkpoint keys look like `features.0.conv.weight` (first `PrunedConv`'s inner conv weight) or `features.1.running_mean` (first BatchNorm).
>
> Use `Sequential` when the data goes straight through. If a model has branches or skip connections (e.g. ResNet), you write those steps by hand in `forward`.
>
> ```python
> # These two are equivalent:
> self.block = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU())
> # vs
> self.conv = nn.Conv2d(3, 32, 3, padding=1); self.relu = nn.ReLU()
> def forward(self, x): return self.relu(self.conv(x))
> ```

> 💡 **Side question: why do the convs have no bias?**
> `PrunedConv`'s default is `bias=False` ([M9](#m9)). A bias added before BatchNorm would be subtracted again by BatchNorm's mean step, so it would be useless. BatchNorm's β does the job of a bias.

---

<a id="s1-6"></a>
## 1.6 `self.classifer`: the fully-connected part

<a id="m4"></a>
**[M4]** · [`vgg16.py` L58–L66 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/vgg16.py#L58-L66) · Explained in → [§1.6](#s1-6)
```python
        self.classifer = nn.Sequential(
            PruneLinear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            PruneLinear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            PruneLinear(512, 10)
        )
```

Code: [M4](#m4)

- Input: a 512-number vector per image (the output of `features` after averaging, see [§1.7](#s1-7)).
- Two hidden FC layers (512 → 512 → 512), each followed by `BatchNorm1d` + `ReLU`.
- Last layer: 512 → **10**, one number per CIFAR-10 class (plane, car, bird, cat, deer, dog, frog, horse, ship, truck).
- **There is no softmax at the end.** The 10 outputs are raw scores called **logits**. `nn.CrossEntropyLoss` applies softmax internally during training ([§2.5](02_training_train_util.md#s2-5)). At test time we only need the index of the largest score (`outputs.max(1)`).

> ⚠️ `classifer` is a typo for `classifier`. It's harmless, but the name is baked into the checkpoint keys (`classifer.0.linear.weight`). If you rename it in your rewrite, your old `.pt` files will no longer load into the new class.

---

<a id="s1-7"></a>
## 1.7 `forward()`: how data actually flows

<a id="m5"></a>
**[M5]** · [`vgg16.py` L68–L72 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/vgg16.py#L68-L72) · Explained in → [§1.7](#s1-7)
```python
    def forward(self, x):
        feat = self.features(x)          # [B, 3, 32, 32]  → [B, 512, 1, 1]
        feat = feat.mean(3).mean(2)      # [B, 512, 1, 1]  → [B, 512]
        out = self.classifer(feat)       # [B, 512]        → [B, 10]
        return out
```

Code: [M5](#m5)

`forward` is **the forward pass** from your backprop lectures written as code: input → layers → output. `B` is the batch size (128 during training).

1. **`self.features(x)`**: runs all 13 conv blocks in order (that's `nn.Sequential`'s job). Five max-pools take 32 → 16 → 8 → 4 → 2 → **1**.
2. **`feat.mean(3).mean(2)`**: **global average pooling**. Dim 3 is width, dim 2 is height. Averaging over both turns each channel's map into one number, so `[B, C, H, W] → [B, C]`. Here H = W = 1 already, so it simply drops the two size-1 dimensions. It is still the right thing to write, because it also works for larger inputs. The original VGG flattened instead (`7·7·512 = 25,088` inputs to the first FC layer), which is a big reason the original has 138 M weights.
3. **`self.classifer(feat)`**: three FC layers → 10 logits.

```
x:   [128, 3, 32, 32]
 │  features (13×(conv→BN→ReLU) + 5×pool)
 ▼
     [128, 512, 1, 1]
 │  .mean(3).mean(2)
 ▼
     [128, 512]
 │  classifer
 ▼
out: [128, 10]      ← one row of 10 scores per image
```

> 💡 **Side question: who calls `forward`? I never see `net.forward(x)` anywhere.**
>
> You call the model like a function: `outputs = net(inputs)` (see [T7](02_training_train_util.md#t7)). `nn.Module` defines `__call__`, which runs some bookkeeping (hooks) and then calls **your** `forward`. Always call `net(x)`, never `net.forward(x)` directly, or you skip the hooks.
>
> ```
> net(inputs) ─▶ nn.Module.__call__ ─▶ VGG16_half.forward(inputs) ─▶ self.features(...) ─▶ Sequential.forward ─▶ each layer's forward ...
> ```
>
> You **don't write a `backward`**. While `forward` runs, PyTorch's *autograd* records every operation in a graph. `loss.backward()` then walks that graph in reverse, applying the chain rule. That's backpropagation, done for you ([§2.6](02_training_train_util.md#s2-6)).

---

<a id="s1-8"></a>
## 1.8 `VGG16_half`: the model this lab uses

<a id="m6"></a>
**[M6]** · [`vgg16.py` L74–L122 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/vgg16.py#L74-L122) · Explained in → [§1.8](#s1-8)
```python
class VGG16_half(nn.Module):
    def __init__(self):
        super(VGG16_half, self).__init__()
        self.features = nn.Sequential(
            PrunedConv(3, 32, 3, 1, 1),   nn.BatchNorm2d(32),  nn.ReLU(inplace=True),   # block 1
            PrunedConv(32, 32, 3, 1, 1),  nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                                          # 32 → 16
            PrunedConv(32, 64, 3, 1, 1),  nn.BatchNorm2d(64),  nn.ReLU(inplace=True),   # block 2
            PrunedConv(64, 64, 3, 1, 1),  nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                                          # 16 → 8
            PrunedConv(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),   # block 3
            PrunedConv(128, 128, 3, 1, 1),nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            PrunedConv(128, 128, 3, 1, 1),nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                                          # 8 → 4
            PrunedConv(128, 256, 3, 1, 1),nn.BatchNorm2d(256), nn.ReLU(inplace=True),   # block 4
            PrunedConv(256, 256, 3, 1, 1),nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            PrunedConv(256, 256, 3, 1, 1),nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                                          # 4 → 2
            PrunedConv(256, 256, 3, 1, 1),nn.BatchNorm2d(256), nn.ReLU(inplace=True),   # block 5
            PrunedConv(256, 256, 3, 1, 1),nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            PrunedConv(256, 256, 3, 1, 1),nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                                          # 2 → 1
        )
```
*(Condensed to three layers per line. In the file each layer is on its own line; same layers, same order.)*

<a id="m7"></a>
**[M7]** · [`vgg16.py` L123–L137 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/vgg16.py#L123-L137) · Explained in → [§1.8](#s1-8)
```python
        self.classifer = nn.Sequential(
            PruneLinear(256, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            PruneLinear(256, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            PruneLinear(256, 10)
        )

    def forward(self, x):
        feat = self.features(x)        # [B, 256, 1, 1]
        feat = feat.mean(3).mean(2)    # [B, 256]
        out = self.classifer(feat)     # [B, 10]
        return out
```

Code: [M6](#m6), [M7](#m7)

It's exactly `VGG16` with every width halved: 64→32, 128→64, 256→128, 512→256 (the last block stays 256, matching the original's 512→512). `forward` is identical; only the sizes printed in the comments change.

**Shape trace for one batch of 128 images**

| Stage | Layers | Output shape |
|---|---|---|
| input | — | `[128, 3, 32, 32]` |
| block 1 | 2 × (conv 32) + pool | `[128, 32, 16, 16]` |
| block 2 | 2 × (conv 64) + pool | `[128, 64, 8, 8]` |
| block 3 | 3 × (conv 128) + pool | `[128, 128, 4, 4]` |
| block 4 | 3 × (conv 256) + pool | `[128, 256, 2, 2]` |
| block 5 | 3 × (conv 256) + pool | `[128, 256, 1, 1]` |
| global avg | `.mean(3).mean(2)` | `[128, 256]` |
| FC 1 | Linear + BN1d + ReLU | `[128, 256]` |
| FC 2 | Linear + BN1d + ReLU | `[128, 256]` |
| FC 3 | Linear | `[128, 10]` |

**Try it yourself.** This checks every shape without any training:
```python
import torch
from vgg16 import VGG16_half
net = VGG16_half()
x = torch.randn(4, 3, 32, 32)          # 4 fake images
for i, layer in enumerate(net.features):
    x = layer(x)
    print(i, type(layer).__name__, tuple(x.shape))
print(net(torch.randn(4, 3, 32, 32)).shape)   # torch.Size([4, 10])
```

> 💡 **Side question: how does `summary.py` / `prune.py` find the layers inside all these `Sequential`s?**
> `net.named_modules()` walks the whole tree recursively: `VGG16_half` → `features` → `0` (`PrunedConv`) → `conv` (`nn.Conv2d`) … The compression code checks `isinstance(m, PrunedConv)` / `isinstance(m, PruneLinear)` to pick out the 16 weight layers. This only works because everything was registered through `nn.Module`, which is another reason `super().__init__()` matters.

---

<a id="s1-9"></a>
## 1.9 Inside `PrunedConv` / `PruneLinear` (only the model part)

The pruning methods in this file are covered in a later section. Here is just what matters for building the model.

<a id="m8"></a>
**[M8]** · [`pruned_layers.py` L9–L25 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L9-L25) · Explained in → [§1.9](#s1-9)
```python
class PruneLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PruneLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)       # the real layer
        self.mask = np.ones([self.out_features, self.in_features])  # 1 = keep, 0 = pruned
        m = self.in_features
        n = self.out_features
        self.sparsity = 1.0
        self.linear.weight.data.normal_(0, math.sqrt(2. / (m+n)))  # weight initialisation

    def forward(self, x):
        out = self.linear(x)
        return out
```

<a id="m9"></a>
**[M9]** · [`pruned_layers.py` L93–L113 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L93-L113) · Explained in → [§1.9](#s1-9)
```python
class PrunedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super(PrunedConv, self).__init__()
        ...
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.mask = np.ones_like([out_channels, in_channels, kernel_size, kernel_size])
        n = self.kernel_size * self.kernel_size * self.out_channels
        m = self.kernel_size * self.kernel_size * self.in_channels
        self.conv.weight.data.normal_(0, math.sqrt(2. / (n+m) ))
        self.sparsity = 1.0

    def forward(self, x):
        out = self.conv(x)
        return out
```

Code: [M8](#m8), [M9](#m9)

- These are **wrappers**: a small `nn.Module` that contains a real `nn.Linear` / `nn.Conv2d` and adds a `mask` and a `sparsity` value. `forward` just calls the inner layer. That's why weights are reached as `m.conv.weight` / `m.linear.weight` elsewhere in the code.
- **Initialisation** `normal_(0, √(2/(fan_in+fan_out)))` is *Xavier/Glorot*-style. It starts the random weights at a scale where signals neither explode nor vanish as they pass through 16 layers.
- `self.mask` is a plain NumPy array, **not** a registered parameter or buffer. So it is **not** saved in `state_dict()` and **not** moved by `.to(device)`. `train_util.py` converts it to a GPU tensor each time it needs it ([§2.11](02_training_train_util.md#s2-11)).

> ⚠️ **Bug in [M9]:** `np.ones_like([out, in, k, k])` makes an array shaped like that *4-element list*, i.e. `[1, 1, 1, 1]`, not a full mask. It only works because pruning overwrites `self.mask` before it is ever used. In your rewrite use `np.ones((out_channels, in_channels, kernel_size, kernel_size))`, or better, `self.register_buffer('mask', torch.ones_like(self.conv.weight))`.

---

<a id="s1-10"></a>
## 1.10 Parameter count, layer by layer

Only conv and linear **weights** are counted (these are what the lab compresses). Conv weights = `out·in·3·3`; linear weights = `out·in`.

| # | Layer | Shape | Weights |
|---|---|---|---|
| 1 | conv 3→32 | 32×3×3×3 | 864 |
| 2 | conv 32→32 | 32×32×3×3 | 9,216 |
| 3 | conv 32→64 | 64×32×3×3 | 18,432 |
| 4 | conv 64→64 | | 36,864 |
| 5 | conv 64→128 | | 73,728 |
| 6–7 | conv 128→128 ×2 | | 147,456 each |
| 8 | conv 128→256 | | 294,912 |
| 9–13 | conv 256→256 ×5 | | 589,824 each |
| 14 | FC 256→256 | 256×256 | 65,536 |
| 15 | FC 256→256 | | 65,536 |
| 16 | FC 256→10 | 10×256 | 2,560 |
| | **Total** | | **3,811,680** |

This matches `Total parameters: 3811680` printed by `summary(net)` in the notebook. Note that **77% of the weights sit in the five 256→256 convs**, the last layers of the network. That's where pruning finds the most to remove.

---

<a id="s1-11"></a>
## 1.11 Re-implementation checklist

Write `my_vgg16.py` from scratch, then tick these off:

- [ ] Class inherits `nn.Module` and calls `super().__init__()` first.
- [ ] `self.features` = `nn.Sequential` with the pattern `[conv → BN2d → ReLU] ×2, pool, ×2, pool, ×3, pool, ×3, pool, ×3, pool` and widths 32/64/128/256/256.
- [ ] `self.classifer` (keep the typo to load the provided checkpoints) = 256→256→256→10 with BN1d + ReLU between, no softmax.
- [ ] `forward`: features → `.mean(3).mean(2)` → classifier.
- [ ] The "Try it yourself" snippet in [§1.8](#s1-8) prints `[4, 10]`.
- [ ] Your class loads the real checkpoint: `net.load_state_dict(torch.load('ckpts/net_before_pruning.pt', map_location='cpu'))` without errors (this proves your layer order and names are identical).
- [ ] Sum of weights over all conv/linear layers = 3,811,680.

---

<a id="s1-12"></a>
## 1.12 How the notebook uses `vgg16.py`

The notebook never edits the model. It only does two things with it: **build** one (`VGG16_half()`) and **fill it** with saved weights (`load_state_dict`). Full cell list: [Notebook map](00_notebook_map.md).

**Cell 3** imports the class ([N3](00_notebook_map.md#n3)): `from vgg16 import VGG16, VGG16_half` (`VGG16` is imported but never used).

<a id="m10"></a>
**[M10]** · [`Deepcompression.ipynb` Cell 5 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L128-L138) · Explained in → [§1.12](#s1-12)
```python
net = VGG16_half()          # runs VGG16_half.__init__ → 13 PrunedConv + 3 PruneLinear, random weights
net = net.to(device)        # moves every registered weight to the GPU
train(net, epochs=200, batch_size=128, lr=0.1, reg=5e-4)    # Section 2
torch.save(net.state_dict(), os.path.join(checkpoint_dir, "net_before_pruning.pt"))
```

<a id="m11"></a>
**[M11]** · [`Deepcompression.ipynb` Cell 6 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L178-L195) (same pattern in Cells [8](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L228-L235), [17](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L861-L881), [20](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L916-L949), [21](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1085-L1111), [23](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1172-L1203), [24](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1323-L1357), [25](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1406-L1443), [27](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1550-L1604)) · Explained in → [§1.12](#s1-12)
```python
net = VGG16_half()                                 # 1. build an EMPTY model of the right shape
net = net.to(device)
net.load_state_dict(torch.load(checkpoint_path))   # 2. overwrite the random weights with saved ones
test(net)                                          # 3. use it: forward() runs inside test()
```

Code: [M10](#m10), [M11](#m11)

```mermaid
flowchart LR
    A["VGG16_half()<br/>__init__ builds layers<br/>(random weights)"] --> B[".to(device)"]
    B --> C{"which cell?"}
    C -- "Cell 5" --> D["train(net)<br/>learns weights"] --> E["torch.save(state_dict)"]
    C -- "Cells 6, 8, 17, 20 …" --> F["load_state_dict(torch.load(.pt))"] --> G["test / prune / quantize / huffman<br/>(all call net(x) → forward)"]
```

Things to notice:
- **Every stage builds a fresh `VGG16_half()` and loads a checkpoint.** A `.pt` file holds only numbers (the `state_dict`), not the class. `vgg16.py` supplies the structure, and the file fills in the values. That's why a rewritten class must keep exactly the same layers, order and attribute names (including `classifer`) to load these checkpoints.
- **`forward` is never called by name in the notebook.** It runs inside `train`, `finetune_after_prune` and `test` whenever they do `outputs = net(inputs)` ([T7](02_training_train_util.md#t7)).
- **The compression code relies on the layer classes, not on `VGG16_half` itself.** `prune.py`, `quantize.py`, `huffman_coding.py` and `summary.py` all walk `net.named_modules()` and pick out `PrunedConv` / `PruneLinear` ([§3.7](03_pruning.md#s3-7)).

---

<a id="s1-13"></a>
## 1.13 The math with numbers: what each layer computes

[§1.2](#s1-2) described the building blocks in words. Here each one is a formula, with small numbers you can check by hand and real numbers from your checkpoint.

### (a) Convolution: a sliding sum of products

For output channel $`o`$ at pixel $`(i, j)`$, with a 3×3 kernel and padding 1:

```math
y[o, i, j] \;=\; b[o] \;+\; \sum_{c=1}^{C_{in}} \sum_{u=0}^{2} \sum_{v=0}^{2} W[o, c, u, v]\; x_{\text{pad}}[c,\; i+u,\; j+v]
```

One channel, one 3×3 kernel, a 4×4 image:

![convolution with numbers](figures/m_conv_numeric.png)

```python
import numpy as np
X = np.array([[1,2,0,1],[0,1,3,1],[2,1,0,2],[1,0,1,1]])
K = np.array([[1,0,-1],[1,0,-1],[1,0,-1]])          # a vertical-edge detector
Xp = np.pad(X, 1)                                     # padding=1 → output stays 4×4
Y = np.array([[np.sum(Xp[i:i+3, j:j+3] * K) for j in range(4)] for i in range(4)])
print(Y)        # [[-3 -2  1  3] [-4  0  0  3] [-2 -1 -2  4] [-1  2 -2  1]]
```

**Size and count formulas used in [§1.10](#s1-10):**

```math
H_{out} = \frac{H_{in} + 2p - k}{s} + 1 = \frac{32 + 2 - 3}{1} + 1 = 32
\qquad
\#W = C_{out}\, C_{in}\, k^2 \;\;(\text{c12: } 256 \cdot 256 \cdot 9 = 589{,}824)
```

**Your real first-layer filters.** c1 has 32 filters of shape 3×3×3 (RGB). Drawn as tiny colour patches (grey = weight is exactly 0):

![real first layer filters](figures/m_first_layer_filters.png)

Each patch is scaled to its own largest weight, so every filter looks colourful in the top row. That hides the magnitudes: 15 of these filters are ≈ 1000× weaker than the others (max |w| ≤ 0.0014 vs a typical 0.39; see (d) below). After pruning (bottom row), 16 of the 32 filters are entirely grey (all zero). The other 16 keep 130 weights between them, about 8 of their 27 each.

### (b) Linear layer: a matrix-vector product

```math
\mathbf{y} = W\mathbf{x} + \mathbf{b}, \qquad y_r = b_r + \sum_{c} W_{rc}\,x_c
```

| layer | W shape | x | y |
|---|---|---|---|
| fc1 | 256 × 256 | 256 features from `.mean(3).mean(2)` | 256 |
| fc2 | 256 × 256 | 256 | 256 |
| fc3 | 10 × 256 | 256 | **10 logits**, one per class |

Row $`r`$ of $`W`$ is "the pattern neuron $`r`$ looks for". $`y_r`$ is large when $`\mathbf x`$ points the same way as that row. Pruning sets entries of $`W`$ to 0, so each output only sums over its surviving inputs ([§3.13](03_pruning.md#s3-13)).

### (c) BatchNorm with your real numbers

For each channel, BatchNorm normalises with the **running** mean/variance (at test time) and then rescales:

```math
\hat x = \frac{x - \mu_{\text{run}}}{\sqrt{\sigma^2_{\text{run}} + \epsilon}}, \qquad y = \gamma\,\hat x + \beta, \qquad \epsilon = 10^{-5}
```

Channel 18 of the first BN layer (`features.1`) in `ckpts/net_before_pruning.pt`:

| γ (`weight`) | β (`bias`) | μ (`running_mean`) | σ² (`running_var`) |
|---|---|---|---|
| 0.1753 | 0.1208 | −0.0051 | 1.3322 |

| conv output x | $`\hat x = (x - μ)/\sqrt{σ^2+ε}`$ | $`y = γ\hat x + β`$ | after ReLU |
|---|---|---|---|
| +1.0 | (1.0 + 0.0051) / 1.1542 = **0.8708** | 0.1753 × 0.8708 + 0.1208 = **0.2735** | 0.2735 |
| −1.0 | (−1.0 + 0.0051) / 1.1542 = **−0.8620** | 0.1753 × (−0.8620) + 0.1208 = **−0.0303** | **0** |

So β shifts where ReLU cuts off. Solving $`γ\hat x + β = 0`$ gives $`\hat x = -0.689`$, i.e. a conv output of x = −0.0051 − 0.689 × 1.1542 ≈ **−0.80**. This channel passes anything above −0.80 and blocks everything below.

### (d) Dead channels: a surprise in your checkpoint

In the same BN layer, **15 of the 32 channels have γ ≈ 0 and β ≈ 0**, and their conv filters are ≈ 0 too:

```math
\gamma \approx 0,\; \beta \approx 0 \;\Rightarrow\; y = \gamma\hat x + \beta \approx 0 \;\Rightarrow\; \text{ReLU}(y) = 0 \text{ for every image}
```

These channels are **dead**: weight decay (`reg=5e-4`, [§2.15](02_training_train_util.md#s2-15)) shrank everything in them to zero during training, and nothing pushed back. The same thing happens in c11 and c12 (about 30 dead channels each). Pruning later finds these filters full of tiny weights and removes them all ([§3.13 (d)](03_pruning.md#s3-13)).

### (e) What the notebook does with these numbers

The notebook never inspects them directly. `load_state_dict` (Cells 6, 8, 20–27) loads exactly these tensors (`features.1.weight` = γ, `features.1.bias` = β, `running_mean`, `running_var`), and `test(net)` calls `net.eval()` so that BN uses the running statistics, as in the table above ([§2.9](02_training_train_util.md#s2-9)). Pruning and quantization only touch conv/linear **weights**. BN numbers like these pass through the whole pipeline unchanged ([§4.10](04_quantization.md#s4-10)).

---

[⬅ Notebook map](00_notebook_map.md) · [Index](README.md) · [Next: Training ➡](02_training_train_util.md)
