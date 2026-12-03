# Section 3 — Pruning: `pruned_layers.py` and `prune.py`

[⬅ Section 2: Training](02_training_train_util.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Quantization ➡](04_quantization.md)

> **Goal of this section:** see exactly **where** pruning happens in the code (which lines compute the threshold, build the mask and zero the weights), do the math by hand on a small example, understand why the `PruneLinear` / `PrunedConv` wrapper classes exist, and follow how the notebook (Cells 8 → 21) and `finetune_after_prune` use them.

**Contents**
- [3.1 Pruning in one minute](#s3-1)
- [3.2 Where the pruning code lives (the call chain)](#s3-2)
- [3.3 Why do `PruneLinear` / `PrunedConv` exist?](#s3-3)
- [3.4 `prune_by_percentage`: line by line, with the math](#s3-4)
- [3.5 `prune_by_std`: line by line, with the math](#s3-5)
- [3.6 The `PrunedConv` versions (4-D weights)](#s3-6)
- [3.7 `prune.py`: the dispatcher](#s3-7)
- [3.8 How the notebook calls it: Assignment 2 (Cells 8, 10, 12, 17)](#s3-8)
- [3.9 Iterative pruning + fine-tuning: Cells 20–21](#s3-9)
- [3.10 Life of a mask, from start to finish](#s3-10)
- [3.11 Quirks and bugs to fix in your rewrite](#s3-11)
- [3.12 Re-implementation checklist](#s3-12)
- [3.13 The math with numbers: a toy matrix, then your real weights](#s3-13)

---

<a id="s3-1"></a>
## 3.1 Pruning in one minute

A trained network has many weights close to zero. They barely change the output, so we **remove** them: set them to exactly 0 and remember which ones they were. In a sparse storage format, only the non-zero weights (plus their positions) need storing.

![magnitude pruning](figures/pruning_threshold.svg)

**Magnitude pruning**, which is what this lab does, has three steps per layer:

```
1. pick a threshold t                (the two methods differ only here)
2. mask = 1 where |w| ≥ t, else 0    (remember the pattern)
3. w    = w × mask                   (zero the small weights)
```

| Method | Threshold | Effect |
|---|---|---|
| **percentage** (`q`) | t = q-th percentile of \|W\| in this layer | every layer loses exactly q% |
| **std** (`s`) | t = s × std(W) of this layer | each layer loses a different %, depending on its weight distribution |

Pruning alone lowers accuracy. **Fine-tuning** with the mask held fixed ([§2.11](02_training_train_util.md#s2-11)) recovers it, and doing prune → fine-tune in several small steps (**iterative pruning**, [§3.9](#s3-9)) lets you go much further: 85% sparse at 90.81% here.

---

<a id="s3-2"></a>
## 3.2 Where the pruning code lives

**The core implementation of pruning is 3 lines, repeated in 4 methods.** Everything else is plumbing.

```
threshold = np.percentile(abs_weights, q)      ← or: np.std(weights_np) * s
self.mask = (abs_weights >= threshold).astype(float)
self.<layer>.weight.data.mul_(mask_tensor)
```

| Method | Lines (PruneLinear) | Lines (PrunedConv) |
|---|---|---|
| `prune_by_percentage` | [L27–L56 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L27-L56), core [L46–L53](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L46-L53) | [L115–L145 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L115-L145), core [L135–L142](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L135-L142) |
| `prune_by_std` | [L59–L91 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L59-L91), core [L80–L88](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L80-L88) | [L147–L179 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L147-L179), core [L168–L176](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L168-L176) |

**The call chain**, from a notebook cell down to the weights:

```mermaid
flowchart TD
    NB["Notebook Cell 10 / 12 / 17 / 20<br/>prune(net, method, q, s)"] --> PR["prune.py · prune()<br/>loops over net.named_modules()"]
    PR -->|"isinstance PrunedConv / PruneLinear"| D{"method?"}
    D -->|"'percentage'"| PP["m.prune_by_percentage(q)"]
    D -->|"'std'"| PS["m.prune_by_std(s)"]
    PP --> CORE["threshold → self.mask → weight.data.mul_(mask)<br/>self.sparsity"]
    PS --> CORE
    CORE -->|"mask stays on the layer object"| FT["train_util.finetune_after_prune()<br/>grad.mul_(mask) every step"]
    CORE -->|"zeros in the weights"| SUM["summary(net): counts weight != 0"]
    CORE -->|"zeros in the weights"| Q["quantize: clusters only weight != 0"]
```

---

<a id="s3-3"></a>
## 3.3 Why do `PruneLinear` / `PrunedConv` exist?

<a id="p1"></a>
**[P1]** · [`pruned_layers.py` L9–L24 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L9-L24) · Explained in → [§3.3](#s3-3)
```python
class PruneLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PruneLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)          # ← the real layer (weights live here)
        self.mask = np.ones([self.out_features, self.in_features])  # ← pruning state: 1 = keep
        m = self.in_features
        n = self.out_features
        self.sparsity = 1.0                                         # ← pruning state: filled in by prune_*
        # Initailization
        self.linear.weight.data.normal_(0, math.sqrt(2. / (m+n)))

    def forward(self, x):
        out = self.linear(x)
        return out
```

<a id="p2"></a>
**[P2]** · [`pruned_layers.py` L93–L113 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L93-L113) · Explained in → [§3.3](#s3-3)
```python
class PrunedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super(PrunedConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.mask = np.ones_like([out_channels, in_channels, kernel_size, kernel_size])   # ⚠️ see §3.11
        n = self.kernel_size * self.kernel_size * self.out_channels
        m = self.kernel_size * self.kernel_size * self.in_channels
        self.conv.weight.data.normal_(0, math.sqrt(2. / (n+m) ))
        self.sparsity = 1.0

    def forward(self, x):
        out = self.conv(x)
        return out
```

Code: [P1](#p1), [P2](#p2)

A plain `nn.Linear` only knows its weights and how to compute `W·x + b`. Pruning needs **more** attached to each layer:

| Need | Provided by the wrapper |
|---|---|
| remember **which** weights were pruned, so fine-tuning can keep them at 0 | `self.mask` |
| record **how much** was pruned | `self.sparsity` |
| a way to prune **this** layer | methods `prune_by_percentage`, `prune_by_std` |
| let other code **find** the prunable layers and skip BatchNorm, ReLU, pooling | the class type itself: `isinstance(m, PruneLinear)` |

So the wrapper is a standard layer plus pruning state plus pruning methods, packaged together. This is **composition**: it *has* an `nn.Linear` (`self.linear`) rather than *being* one. That's why every other file reaches the weights as `m.linear.weight` / `m.conv.weight`.

The constructor (`__init__`) does four things:
1. `super().__init__()`: register with PyTorch ([§1.4](01_model_vgg16.md#s1-4)).
2. Store the layer sizes (`in_features`, `out_features`, …) for later reference.
3. Build the real layer (`nn.Linear` / `nn.Conv2d`). Because it's assigned to `self.linear` / `self.conv`, its weights are registered and appear in `net.parameters()` and `state_dict()` (as `….linear.weight`).
4. Create the pruning state: `mask` = all ones (nothing pruned yet), `sparsity`. It also re-initialises the weights with a Xavier-style normal distribution ([§1.9](01_model_vgg16.md#s1-9)).

`forward` just calls the inner layer, so **during inference the wrapper adds nothing**. Pruned weights are simply zeros inside a normal dense matrix.

> 💡 **Side question: if the weights are still a full dense matrix, where is the memory saving?**
> In this lab, nowhere *at runtime*: a 589,824-entry tensor with 85% zeros still takes 589,824 × 4 bytes, and your `.pt` files are all ~15 MB. The saving is **counted** (the compression-ratio formula uses non-zero count / total). A real deployment would store only the non-zeros in a sparse format (e.g. CSR: values + indices), as the Deep Compression paper does.

> 💡 **Side question: `self.mask` is a NumPy array. Why not a tensor?**
> It's how the lab template was written. A NumPy attribute is **invisible to PyTorch**: not saved in `state_dict()`, not moved by `.to(device)`. So it's converted to a GPU tensor each time it's used (`torch.from_numpy(self.mask).to(device).float()`), and after you reload a checkpoint, the masks are back to their initial value. A cleaner design is `self.register_buffer('mask', torch.ones_like(self.linear.weight))`: saved, moved to GPU automatically, but not trained.

---

<a id="s3-4"></a>
## 3.4 `prune_by_percentage(q)`

<a id="p3"></a>
**[P3]** · [`pruned_layers.py` L27–L56 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L27-L56) · Explained in → [§3.4](#s3-4)
```python
    def prune_by_percentage(self, q=5.0):
        # 1. Get the absolute weights as a numpy array
        weights_np = self.linear.weight.data.cpu().numpy()
        abs_weights = np.abs(weights_np)

        # 2. Calculate the threshold value at the q-th percentile
        threshold = np.percentile(abs_weights, q)

        # 3. Create a binary mask (1 if >= threshold, 0 if < threshold)
        self.mask = (abs_weights >= threshold).astype(float)

        # 4. Apply the mask to the PyTorch weights to zero them out
        mask_tensor = torch.from_numpy(self.mask).to(device).float()
        self.linear.weight.data.mul_(mask_tensor)

        # 5. Calculate and store the sparsity
        self.sparsity = 1.0 - (np.sum(self.mask) / self.mask.size)
```

Code: [P3](#p3)

### Line by line

| Step | Code | What it does | Shape (fc1 of VGG16_half) |
|---|---|---|---|
| 1 | `self.linear.weight.data.cpu().numpy()` | `.data`: the raw tensor, outside autograd. `.cpu()`: copy from GPU to CPU. `.numpy()`: view it as a NumPy array | `[256, 256]` |
| 1 | `np.abs(...)` | magnitude only; −0.6 and +0.6 are equally important | `[256, 256]` |
| 2 | `np.percentile(abs_weights, q)` | flattens all 65,536 values and returns the value below which q% of them fall | scalar |
| 3 | `abs_weights >= threshold` | boolean matrix: True = keep | `[256, 256]` |
| 3 | `.astype(float)` | True/False → 1.0/0.0 (float64) | `[256, 256]` |
| 4 | `torch.from_numpy(...).to(device).float()` | mask → float32 tensor on the same device as the weights | `[256, 256]` |
| 4 | `weight.data.mul_(mask_tensor)` | element-wise **in-place** multiply: **this is the moment weights become 0** | `[256, 256]` |
| 5 | `1 − Σmask / mask.size` | fraction of zeros | scalar |

### Worked example (do it by hand)

A tiny 3×4 layer:

```
W = [[ 0.42, -0.03,  0.11, -0.27],
     [ 0.05, -0.61,  0.19,  0.01],
     [-0.08,  0.33, -0.14,  0.02]]
```

`prune_by_percentage(q=50)`:

1. |W| sorted (12 values): `0.01 0.02 0.03 0.05 0.08 0.11 │ 0.14 0.19 0.27 0.33 0.42 0.61`
2. **50th percentile.** NumPy places it at rank (n−1)·q/100 = 11 × 0.5 = **5.5**, i.e. halfway between sorted[5] = 0.11 and sorted[6] = 0.14 → **t = 0.125**.
3. mask = |W| ≥ 0.125:
   ```
   mask = [[1, 0, 0, 1],          W·mask = [[ 0.42,  0,     0,    -0.27],
           [0, 1, 1, 0],                    [ 0,    -0.61,  0.19,  0   ],
           [0, 1, 1, 0]]                    [ 0,     0.33, -0.14,  0   ]]
   ```
4. sparsity = 1 − 6/12 = **0.50** ✔

You can check it:
```python
import numpy as np
W = np.array([[0.42,-0.03,0.11,-0.27],[0.05,-0.61,0.19,0.01],[-0.08,0.33,-0.14,0.02]])
t = np.percentile(np.abs(W), 50); print(t)            # 0.125
print((np.abs(W) >= t).astype(float))
```

### Two subtle consequences

- **The percentile is computed per layer.** So `q=73.08` gives every layer 73.08% sparsity (Cell 17 output: every row reads 0.7307…). Easy to control, but it ignores that some layers are more sensitive than others.
- **Zeros already in the layer count toward the percentile.** When pruning again with a higher q, the threshold is computed over *all* weights, including those already at 0. So q is the **total** target sparsity, not "q% more". That's why the iterative schedule is `[40, 60, 75, 85]` and ends exactly at 85% ([§3.9](#s3-9)).

---

<a id="s3-5"></a>
## 3.5 `prune_by_std(s)`

<a id="p4"></a>
**[P4]** · [`pruned_layers.py` L59–L91 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L59-L91) · Explained in → [§3.5](#s3-5)
```python
    def prune_by_std(self, s=0.25):
        # 1. Get the absolute weights as a numpy array
        weights_np = self.linear.weight.data.cpu().numpy()
        abs_weights = np.abs(weights_np)

        # 2. Calculate the standard deviation and the threshold
        std_dev = np.std(weights_np)          # std of the SIGNED weights
        threshold = std_dev * s

        # 3. Create the binary mask
        self.mask = (abs_weights >= threshold).astype(float)

        # 4. Apply the mask to the PyTorch weights
        mask_tensor = torch.from_numpy(self.mask).to(device).float()
        self.linear.weight.data.mul_(mask_tensor)

        # 5. Calculate and store the sparsity
        self.sparsity = 1.0 - (np.sum(self.mask) / self.mask.size)
```

Code: [P4](#p4)

**Identical to [P3] except step 2.** The threshold is `s × σ`, where σ is the standard deviation of the layer's weights:

```
σ = sqrt( (1/N) · Σ (w_i − mean)² )        (np.std, population std)
t = s · σ
```

### Same worked example, `s = 0.75`

1. mean(W) ≈ 0 → σ = sqrt(mean(w²)) = sqrt(0.8084 / 12) = **0.2596**
2. t = 0.75 × 0.2596 = **0.1947**
3. Keep |w| ≥ 0.1947 → keeps 0.42, −0.27, −0.61, 0.33. Note that **0.19 is pruned** here (it was kept at q=50):
   ```
   mask = [[1, 0, 0, 1],
           [0, 1, 0, 0],
           [0, 1, 0, 0]]
   ```
4. sparsity = 1 − 4/12 = **0.667**

```python
print(np.std(W), np.std(W)*0.75)       # 0.2596  0.1947
```

### Why std pruning is "adaptive", with real numbers

Because σ is measured **per layer**, the threshold scales with each layer's weights. How *much* gets pruned depends on the **shape** of the distribution:

| If a layer's weights were… | fraction with \|w\| < s·σ |
|---|---|
| Gaussian | erf(s / √2) |
| Laplacian (sharper peak, heavier tails) | 1 − exp(−s·√2) |

| s | Gaussian | Laplacian | **Your network (Cell 12)** |
|---|---|---|---|
| 0.25 | 19.7% | 29.8% | **44.1%** |
| 0.50 | 38.3% | 50.7% | **61.6%** |
| 0.75 | 54.7% | 65.4% | **73.1%** |
| 1.00 | 68.3% | 75.7% | **81.0%** |
| 1.25 | 78.9% | 82.9% | **86.6%** |

Your trained weights are **even more peaked at 0** than a Laplacian. Weight decay pushes most weights toward 0, while a few important ones stay large. So the same `s` prunes much more than a bell curve would suggest, and it prunes most in the layers whose weights are most concentrated near zero.

The result at the same total sparsity (73.1%):

![per layer sparsity](figures/p_per_layer_sparsity.png)

Why the std bars have this shape: the more sharply a layer's weights peak at zero (high *kurtosis*), the more of them fall inside ±0.75σ. Each dot below is one layer of your baseline:

![std sparsity vs kurtosis](figures/r_std_kurtosis.png)

| | std, s = 0.75 (Cell 10) | percentage, q = 73.08 (Cell 17) |
|---|---|---|
| total sparsity | 73.08% | 73.08% |
| per layer | 55% (c6) … 89% (c13) | 73.08% everywhere |
| accuracy, no fine-tuning | **79.84%** | 49.96% |

std pruning spares the **middle convs (c3–c9, 55–64%)** and prunes the **large last convs (c11–c13, 76–89%)** hardest. Those last layers hold 77% of all weights and are the most redundant, which is why std wins at equal sparsity.

> ⚠️ Your notebook's markdown under Cell 17 says the "deeper convolutional layers remained ~55% sparse". The Cell 10 output shows the opposite: the *middle* layers are ~55% and the *deepest* are the most pruned (85–89%). Worth correcting in your report notes.

---

<a id="s3-6"></a>
## 3.6 The `PrunedConv` versions (4-D weights)

<a id="p5"></a>
**[P5]** · [`pruned_layers.py` L115–L145 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L115-L145) (`prune_by_percentage`) and [L147–L179 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/pruned_layers.py#L147-L179) (`prune_by_std`) · Explained in → [§3.6](#s3-6)
```python
        weights_np = self.conv.weight.data.cpu().numpy()       # ← .conv instead of .linear
        abs_weights = np.abs(weights_np)
        threshold = np.percentile(abs_weights, q)              # or: np.std(weights_np) * s
        self.mask = (abs_weights >= threshold).astype(float)
        mask_tensor = torch.from_numpy(self.mask).to(device).float()
        self.conv.weight.data.mul_(mask_tensor)
        self.sparsity = 1.0 - (np.sum(self.mask) / self.mask.size)
```

Code: [P5](#p5)

Line for line the same as the linear versions. The only difference is `self.conv` and that the weight is **4-D**: `[out_channels, in_channels, 3, 3]`, e.g. `[256, 256, 3, 3]` = 589,824 values.

- `np.percentile` and `np.std` flatten all four dimensions, so **one threshold per layer** covers every filter.
- The mask has the same 4-D shape. Each of the 589,824 kernel weights is kept or pruned **individually**. This is called **unstructured** (fine-grained) pruning: zeros end up scattered inside filters.

```
one filter of a pruned conv (3×3 slice):      structured pruning (not used here) would
   [ 0.12   0     -0.31 ]                      instead remove whole filters / channels:
   [ 0      0.44   0    ]                         [0 0 0] [0 0 0] [0 0 0]  ← entire filter gone
   [-0.09   0      0    ]
```

---

<a id="s3-7"></a>
## 3.7 `prune.py`: the dispatcher

<a id="p6"></a>
**[P6]** · [`prune.py` L7–L15 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/prune.py#L7-L15) · Explained in → [§3.7](#s3-7)
```python
def prune(net, method='std', q=5.0, s=0.25):
    # Before training started, please generate the mask
    assert isinstance(net, nn.Module)
    for n, m in net.named_modules():
        if isinstance(m, PrunedConv) or isinstance(m, PruneLinear):
            if method == 'percentage':
                m.prune_by_percentage(q)
            elif method == 'std':
                m.prune_by_std(s)
```

Code: [P6](#p6)

It applies one method to **every** prunable layer:
- `net.named_modules()` yields `(name, module)` for every module in the tree, e.g. `("features.0", PrunedConv)`, `("features.0.conv", Conv2d)`, `("features.1", BatchNorm2d)`, …
- `isinstance(...)` keeps only the 13 `PrunedConv` + 3 `PruneLinear`. It skips their inner `Conv2d` / `Linear` (otherwise they'd be visited twice) and BatchNorm/ReLU/MaxPool, which have no `prune_*` methods.
- Only `q` **or** `s` is used, depending on `method`. That's why Cell 10's `prune(net, method='std', q=45.0, s=0.75)` ignores the 45.

So the actual work happens in [P3]–[P5], and `prune()` is just a loop.

> ⚠️ A typo like `method='percent'` matches neither branch, so **nothing happens and there is no error**. In a rewrite, add `else: raise ValueError(method)`. (`from sklearn.cluster import KMeans` in this file is unused.)

---

<a id="s3-8"></a>
## 3.8 How the notebook calls it: Assignment 2

### Cell 8: load the trained model
<a id="n8"></a>
**[N8]** · [`Deepcompression.ipynb` Cell 8 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L228-L235) · Explained in → [§3.8](#s3-8)
```python
net = VGG16_half().to(device)
checkpoint_path = os.path.join(checkpoint_dir, "net_before_pruning.pt")
net.load_state_dict(torch.load(checkpoint_path))
```
A fresh `VGG16_half()` builds 16 wrapper layers with **all-ones masks** ([P1](#p1), [P2](#p2)), then `load_state_dict` overwrites the weights with the trained ones (91.90%). Masks are not in the checkpoint, so they stay at their initial value until `prune()` runs.

### Cell 10 (A2c): std pruning, s = 0.75
<a id="n10"></a>
**[N10]** · [`Deepcompression.ipynb` Cell 10 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L341-L352) · Explained in → [§3.8](#s3-8)
```python
prune(net, method='std', q=45.0, s=0.75)     # q is ignored for 'std'
test(net)                                     # → 79.84%
summary(net)                                  # → total sparsity 0.7308
```

### Cell 12 (A2d): sweep s
<a id="n12"></a>
**[N12]** · [`Deepcompression.ipynb` Cell 12 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L653-L666) · Explained in → [§3.8](#s3-8)
```python
for s in [0.25, 0.50, 0.75, 1.00, 1.25]:
    net.load_state_dict(torch.load(checkpoint_path))   # ← reload: undo the previous pruning
    prune(net, method='std', q=0.0, s=s)
    test(net); summary(net)
```

The **reload inside the loop** matters. Without it, s=0.5 would prune an already-pruned model and the results wouldn't be comparable. `load_state_dict` restores the dense weights, and the next `prune()` replaces the mask.

| s | sparsity | accuracy (no fine-tune) | drop vs 91.90% |
|---|---|---|---|
| 0.25 | 44.1% | 91.60% | 0.3 |
| 0.50 | 61.6% | 89.89% | 2.0 |
| 0.75 | 73.1% | 79.84% | 12.1 |
| 1.00 | 81.0% | 31.09% | 60.8 |
| 1.25 | 86.6% | 14.73% | 77.2 |

Up to ~60% sparsity is almost free. Past ~75%, accuracy **collapses**. That's what Cell 14 plots, and it's why one-shot pruning to 85% doesn't work and iterative pruning is needed.

### Cell 17 (A2e): percentage at the same sparsity
<a id="n17"></a>
**[N17]** · [`Deepcompression.ipynb` Cell 17 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L861-L881) · Explained in → [§3.8](#s3-8)
```python
sparsity_target = 0.730775
q_target = sparsity_target * 100                     # 73.08
net = VGG16_half().to(device); net.load_state_dict(torch.load(checkpoint_path))
prune(net, method='percentage', q=q_target, s=0.0)   # s ignored
test(net)                                            # → 49.96%
```
Comparison and explanation: [§3.5](#s3-5).

Code: [N8](#n8), [N10](#n10), [N12](#n12), [N17](#n17)

---

<a id="s3-9"></a>
## 3.9 Iterative pruning + fine-tuning: Cells 20–21

<a id="n20"></a>
**[N20]** · [`Deepcompression.ipynb` Cell 20 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L916-L949) · Explained in → [§3.9](#s3-9)
```python
net = VGG16_half().to(device)
net.load_state_dict(torch.load(checkpoint_path))         # start from the 91.90% baseline

pruning_schedule = [40.0, 60.0, 75.0, 85.0]
for q in pruning_schedule:
    prune(net, method='percentage', q=q, s=0.0)                          # ① set mask, zero weights
    finetune_after_prune(net, epochs=15, batch_size=128, lr=0.001, reg=5e-5)  # ② retrain with mask
    test(net)                                                            # ③ check

torch.save(net.state_dict(), os.path.join(checkpoint_dir, "net_after_pruning.pt"))
```

Code: [N20](#n20)

This is where **pruning and fine-tuning connect**:

```mermaid
sequenceDiagram
    participant NB as Cell 20
    participant P as prune()
    participant L as each PrunedConv / PruneLinear
    participant F as finetune_after_prune()
    loop q = 40, 60, 75, 85
        NB->>P: prune(net, 'percentage', q)
        P->>L: prune_by_percentage(q)
        Note over L: threshold = percentile(|W|, q)<br/>self.mask = |W| ≥ t<br/>W ← W × mask
        NB->>F: finetune_after_prune(net, 15 epochs, lr=0.001)
        loop every batch (391 × 15)
            F->>F: forward, loss, backward
            F->>L: read module.mask
            Note over F: grad ← grad × mask   (T13)
            F->>F: optimizer.step(): pruned weights stay 0
        end
    end
```

- `prune_*` **writes** `self.mask` onto each layer object.
- `finetune_after_prune` **reads** it back with `hasattr(module, 'mask')` → `module.conv.weight.grad.mul_(mask)` ([T13](02_training_train_util.md#t13)).
- The mask is the only link between the two files. It works because the *same* `net` object is passed to both.

**Why the schedule ends at exactly 85%.** As noted in [§3.4](#s3-4), the percentile counts existing zeros:

```
stage q=40: 0% zeros  → threshold at 40th pct → 40% zeros → fine-tune (zeros stay 0)
stage q=60: 40% zeros → 60th pct is above all those zeros → mask drops 20% more → 60% total
stage q=75: … → 75% total
stage q=85: … → 85% total          ✔ Cell 21: every layer 0.8499…
```

A newly computed mask always re-includes the old zeros (|0| < t), so **a pruned weight never comes back**.

**Why iterative beats one-shot:** removing ~85% in one shot leaves the model near random guessing (Cell 12: 86.6% sparse → 14.73%), and fine-tuning from there is hard. Removing 15–20% at a time keeps the network close to a good solution, so 15 epochs of fine-tuning at a small learning rate can repair it each time.

<a id="n21"></a>
**[N21]** · [`Deepcompression.ipynb` Cell 21 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1085-L1111) · Explained in → [§3.9](#s3-9)
```python
net_before.load_state_dict(torch.load(before_path)); summary(net_before); test(net_before)
net_after.load_state_dict(torch.load(after_path));   summary(net_after);  test(net_after)
```

Code: [N21](#n21)

| | Non-zero weights | Sparsity | Accuracy |
|---|---|---|---|
| before (`net_before_pruning.pt`) | 3,811,680 | 0% | 91.90% |
| after (`net_after_pruning.pt`) | 571,759 | **85.0%** | **90.81%** |

**6.67× fewer weights for −1.09% accuracy.** `summary()` counts `weight != 0` directly (it doesn't read the masks, which aren't in the checkpoint), so this proves the zeros really are in the saved weights.

---

<a id="s3-10"></a>
## 3.10 Life of a mask, from start to finish

```
VGG16_half()           mask = ones                         (P1/P2 __init__)
load_state_dict()      mask unchanged (not in checkpoint)  (Cell 8/20)
prune(...)             mask = |W| ≥ t;  W ← W·mask         (P3–P6)
finetune_after_prune   grad ← grad·mask every step         (T13)  → zeros preserved
torch.save             saves W (with zeros), NOT the mask
—— later, new session ——
VGG16_half() + load    mask = ones again, but W still has the zeros
quantize_whole_model   uses W != 0, not the mask           (Section 4)
summary                uses W != 0                          (Cell 21)
```

**Takeaway:** after fine-tuning, **the zeros in the weights are the real record of the pruning.** The mask is only needed while training.

---

<a id="s3-11"></a>
## 3.11 Quirks and bugs to fix in your rewrite

| # | Where | Issue | Fix |
|---|---|---|---|
| 1 | `PrunedConv.__init__` (L103) | `np.ones_like([out,in,k,k])` → array `[1,1,1,1]`, not a full mask | `np.ones((out,in,k,k))` or a registered buffer |
| 2 | all `prune_*` | mask is NumPy, lost on save/load, converted to GPU every fine-tune step | `register_buffer('mask', ...)` as a torch tensor |
| 3 | `prune.py` | unknown `method` silently does nothing | `raise ValueError` |
| 4 | `PrunedConv.prune_by_percentage` docstring | says "standard deviation" (copy-paste) | fix the docstring |
| 5 | `prune_by_std` | σ includes already-pruned zeros when re-pruning, which shrinks σ | for iterative std pruning, use `np.std(W[W != 0])` |
| 6 | biases | `PruneLinear` biases are never pruned (only 522 values, negligible) and aren't counted | fine, just be aware |
| 7 | `>=` vs `>` | with many tied values at t, sparsity can come out slightly below q | negligible for real weights |

---

<a id="s3-12"></a>
## 3.12 Re-implementation checklist

- [ ] `PruneLinear` / `PrunedConv`: wrapper with `self.linear` / `self.conv`, `mask`, `sparsity`, `forward` that only calls the inner layer.
- [ ] `prune_by_percentage(q)`: `|W|` → `np.percentile` → mask → `weight.data.mul_` → sparsity.
- [ ] `prune_by_std(s)`: same, with `t = s · np.std(W)`.
- [ ] Unit test on the 3×4 example: q=50 → t=0.125, sparsity 0.5; s=0.75 → t≈0.1947, sparsity 0.667.
- [ ] `prune(net, method, q, s)`: loop `named_modules()`, `isinstance` filter, dispatch.
- [ ] Reproduce Cell 10 from `ckpts/net_before_pruning.pt`: sparsity 0.7308, accuracy ≈ 79.8%.
- [ ] Reproduce Cell 17: every layer ≈ 0.7308, accuracy ≈ 50%.
- [ ] Iterative `[40, 60, 75, 85]` + `finetune_after_prune`: after each stage `summary()` shows exactly q% per layer, and fine-tuning never lowers it.
- [ ] Final check: `summary` on `ckpts/net_after_pruning.pt` → 571,759 non-zero, test ≈ 90.81%.

---

<a id="s3-13"></a>
## 3.13 The math with numbers: a toy matrix, then your real weights

### (a) Percentage pruning by hand on a 4×4 matrix

This 4×4 matrix is the **running example** that Sections [4](04_quantization.md#s4-3) and [5](05_huffman_coding.md#s5-3) keep compressing.

![toy pruning](figures/p_toy_matrix.png)

**Step 1, sort |W|** (16 values):

```
index:  0    1    2    3    4    5    6    7    8    9    10   11   12   13   14   15
|w| :  0.01 0.02 0.03 0.04 0.04 0.05 0.08 0.09 0.11 0.12 0.23 0.29 0.34 0.45 0.47 0.52
```

**Step 2, the q-th percentile** (NumPy's default *linear* interpolation). For n values, the percentile sits at position $`r = \frac{q}{100}(n-1)`$ in the sorted list:

```math
q = 37.5:\quad r = 0.375 \times 15 = 5.625
\quad\Rightarrow\quad
t = |w|_{(5)} + 0.625\,\big(|w|_{(6)} - |w|_{(5)}\big) = 0.05 + 0.625 \times 0.03 = \mathbf{0.06875}
```

**Step 3, mask and multiply:** $`M_{ij} = [\,|W_{ij}| \ge t\,]`$, $`W' = W \odot M`$. The 6 entries below 0.06875 become 0, the 10 others are untouched. Sparsity = 6/16 = **37.5% = q**, as promised.

**The std method on the same matrix:** $`\sigma = \text{np.std}(W) = 0.2485`$, so $`t = 0.75\sigma = 0.1863`$. That prunes 10 of 16 (62.5%), much more than percentage at q = 37.5, because this toy matrix has a few large weights that inflate σ. That's the same effect that makes std prune c12/c13 hardest in your network ([§6.5](06_compression_and_report_check.md#s6-5)).

```python
import numpy as np
W = np.array([[0.03,-0.52,0.01,0.11],[0.23,-0.04,-0.09,0.02],[-0.05,0.47,-0.34,0.08],[-0.12,0.04,-0.45,0.29]])
t = np.percentile(np.abs(W), 37.5)          # 0.06875
M = (np.abs(W) >= t).astype(float)          # exactly what prune_by_percentage stores in self.mask
print(t, 1 - M.mean())                      # 0.06875 0.375
print(0.75 * np.std(W), np.mean(np.abs(W) < 0.75 * np.std(W)))   # 0.1863 0.625
```

### (b) The same thing on your real layer c6

![c6 histogram](figures/p_hist_real.png)

*Top: all 147,456 weights of c6 in `ckpts/net_before_pruning.pt`. Each threshold prunes everything between its two vertical lines. Bottom: the 22,119 survivors in `ckpts/net_after_pruning.pt` (the 125,337 zeros are not drawn).*

| | std, s = 0.75 (Cell 10) | percentage, q = 85 (final stage of Cell 20) |
|---|---|---|
| threshold t on the baseline weights | 0.75 × 0.0275 = **0.0207** | 85th percentile of \|W\| = **0.0394** |
| fraction of c6 pruned | 54.85% | 85% |

**Reading the bottom plot:** the survivors form two humps around ±0.05 with an empty gap in the middle. That's what magnitude pruning looks like. But the gap is not a clean cut at ±0.0394: the smallest survivor is |w| = 0.0072. The reason is that the threshold is applied at each of the 4 stages on the **fine-tuned** weights, and fine-tuning keeps moving the survivors afterwards ([§2.15](02_training_train_util.md#s2-15)). Only the pruned ones are frozen at 0.

### (c) What a real mask looks like

![fc1 mask](figures/p_mask_real.png)

fc1's mask keeps **9,831 of 65,536 = 15.0%**. The kept entries are scattered, not in blocks. That's **unstructured** pruning: the matrix keeps its 256×256 shape and only individual entries are zero. A few whole rows and columns did empty out: 2 of the 256 output neurons and 59 of the 256 input features have no surviving weight at all.

### (d) Whole filters that died

For a conv layer, an "all-zero filter" means a whole output channel produces only its bias. Counting them in `net_after_pruning.pt`, and comparing with the BatchNorm scale γ of the same channel in `net_before_pruning.pt`:

| layer | channels | all-zero filters after pruning | of those, already "dead" in the baseline (\|γ\| < 0.001) |
|---|---|---|---|
| c1 | 32 | **16** | **15** |
| c3 | 64 | 1 | 1 |
| c7 | 128 | 1 | 1 |
| c8, c9 | 256 | 1 each | 0 |
| c10 | 256 | 20 | 4 |
| c11 | 256 | **40** | **25** |
| c12 | 256 | **40** | **28** |
| other layers | | 0 | 0 |

**What this means:** during the original 200-epoch training, weight decay had already switched off many channels. Their conv weights and their BN γ, β all shrank to ≈ 0, so after ReLU they output 0 for every image ([§1.13](01_model_vgg16.md#s1-13)). Pruning then simply removed them. In c1 the network was effectively using only 17 of its 32 channels **before** any pruning. This is one reason 85% pruning costs only ~1 point of accuracy.

### (e) Accuracy vs sparsity, as one chart

![accuracy vs sparsity](figures/p_acc_vs_sparsity.png)

Single-axis version of the Assignment 2(d) plot (Cells 12 and 17). One-shot std pruning holds accuracy up to ~60% sparsity and then collapses. At the same 73% sparsity, percentage pruning is 30 points worse. Iterative pruning with fine-tuning ([§3.9](#s3-9)) reaches 85% at 90.81%, which is far beyond this curve.

---

[⬅ Section 2: Training](02_training_train_util.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Quantization ➡](04_quantization.md)
