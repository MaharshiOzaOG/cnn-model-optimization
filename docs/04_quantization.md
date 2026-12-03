# Section 4 — Quantization (K-means weight sharing): `quantize.py`

[⬅ Section 3: Pruning](03_pruning.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Huffman coding ➡](05_huffman_coding.md)

> **Goal of this section:** understand quantization as math (an optimisation problem), work it by hand on a 4×4 matrix, see what it did to your real weights, read `quantize.py` line by line, and connect it to notebook Cells 23–25.

**Contents**
- [4.1 The idea in one picture](#s4-1)
- [4.2 The math: K-means as an optimisation problem](#s4-2)
- [4.3 Worked example: the 4×4 running matrix, by hand](#s4-3)
- [4.4 What is actually stored: index matrix + codebook](#s4-4)
- [4.5 What it did to your real weights](#s4-5)
- [4.6 `quantize.py` line by line](#s4-6)
- [4.7 How the notebook calls it: Cells 23, 24, 25](#s4-7)
- [4.8 How many bits? Error vs bits, mathematically](#s4-8)
- [4.9 What this lab does *not* do: trained quantization](#s4-9)
- [4.10 Verified against your checkpoints](#s4-10)
- [4.11 Quirks and re-implementation checklist](#s4-11)

---

<a id="s4-1"></a>
## 4.1 The idea in one picture

After pruning, layer c6 still has 22,119 non-zero weights, each a different 32-bit float. **Quantization by weight sharing** says: let every weight in the layer pick from only **k = 2^bits shared values** (the *centroids*), and store, per weight, just the **index** of its value.

![real histogram before and after quantization](figures/q_hist_real.png)

*Top: your real c6 weights after pruning (`ckpts/net_after_pruning.pt`). Orange lines are the 16 centroids K-means found. Bottom: after quantization (`ckpts/net_after_quantization.pt`), every weight has been moved onto its nearest centroid, so only 16 distinct values remain. Note there's no centroid near 0, because the pruned zeros were excluded from clustering ([§4.6](#s4-6)).*

```
before:  w = 0.05312, 0.04987, -0.06110, 0.05090, ...      (32 bits each)
after :  w = c₉,      c₉,      c₂,       c₉,      ...      (4 bits each: "1001", "1001", "0010", ...)
         codebook c₀…c₁₅ = 16 floats per layer             (16 × 32 bits, stored once)
```

---

<a id="s4-2"></a>
## 4.2 The math: K-means as an optimisation problem

Take the $`n`$ non-zero weights of one layer, $`w_1,\dots,w_n`$. Choose $`k`$ centroids $`c_1,\dots,c_k`$ and an assignment $`a(i)\in\{1..k\}`$ for each weight, to **minimise the total squared error** of replacing each weight by its centroid:

```math
\min_{c,\;a}\; J(c,a) \;=\; \sum_{i=1}^{n} \big(w_i - c_{a(i)}\big)^2
```

There's no closed-form answer, so **Lloyd's algorithm** (what `sklearn.cluster.KMeans` runs) alternates two easy steps, each of which can only lower $`J`$:

| Step | Formula | Meaning |
|---|---|---|
| **Assign** (fix $`c`$, choose $`a`$) | $`a(i) = \arg\min_j \lvert w_i - c_j\rvert`$ | each weight joins its **nearest** centroid |
| **Update** (fix $`a`$, choose $`c`$) | $`c_j = \dfrac{1}{\lvert S_j\rvert}\sum_{i\in S_j} w_i`$, where $`S_j=\{i: a(i)=j\}`$ | each centroid moves to the **mean** of its weights (setting $`\partial J/\partial c_j = -2\sum_{i\in S_j}(w_i-c_j)=0`$) |

Repeat until assignments stop changing (or `max_iter=50`). It always converges, but only to a **local** minimum, which depends on the starting centroids.

**In 1-D (our case) every cluster is an interval.** The assign step splits the number line at the **midpoints** between neighbouring centroids, $`b_j=(c_j+c_{j+1})/2`$. So each weight is rounded to its nearest centroid, and the error for any weight is at most half the gap to the neighbouring centroid.

**Initialisation.** The code uses `init='k-means++'`: the first centroid is a random weight, and each next one is picked at random with probability proportional to $`D(w)^2`$, the squared distance to the nearest centroid chosen so far. That spreads the starting centroids out. The Deep Compression paper instead uses **linear** initialisation (evenly spaced between min and max), which keeps a few centroids out in the tails for the rare large weights. The toy example below uses linear initialisation because it's easy to follow by hand.

---

<a id="s4-3"></a>
## 4.3 Worked example: the 4×4 running matrix, by hand

This is the same matrix pruned in [§3.13](03_pruning.md#s3-13) (q = 37.5 → 10 non-zeros left). Now quantize it with **bits = 2 → k = 4 centroids**.

![pruning the toy matrix](figures/p_toy_matrix.png)

Non-zero weights, sorted: `−0.52, −0.45, −0.34, −0.12, −0.09, 0.08, 0.11, 0.23, 0.29, 0.47`

![K-means on the toy weights](figures/q_kmeans_toy.png)

| Iteration | Centroids $`c_0,c_1,c_2,c_3`$ | Boundaries (midpoints) | Clusters |
|---|---|---|---|
| 0 (init: linear from −0.52 to 0.47) | −0.52, −0.19, 0.14, 0.47 | −0.355, −0.025, 0.305 | {−0.52, −0.45} {−0.34, −0.12, −0.09} {0.08, 0.11, 0.23, 0.29} {0.47} |
| 1 (update = means) | **−0.485**, **−0.1833**, **0.1775**, 0.47 | −0.334, −0.003, 0.324 | **−0.34 < −0.334 → moves to cluster 0** |
| 2 (update) | **−0.4367**, **−0.105**, 0.1775, 0.47 | −0.271, 0.036, 0.324 | nothing changes → **converged** |

Check one update by hand: $`c_0 = (-0.52-0.45-0.34)/3 = -0.4367`$; $`c_1 = (-0.12-0.09)/2 = -0.105`$; $`c_2 = (0.08+0.11+0.23+0.29)/4 = 0.1775`$.

**Error of the result:**

| w | → centroid | error w − c | error² |
|---|---|---|---|
| −0.52 | −0.4367 | −0.0833 | 0.00694 |
| −0.45 | −0.4367 | −0.0133 | 0.00018 |
| −0.34 | −0.4367 | +0.0967 | 0.00934 |
| −0.12 | −0.105 | −0.015 | 0.00023 |
| −0.09 | −0.105 | +0.015 | 0.00023 |
| 0.08 | 0.1775 | −0.0975 | 0.00951 |
| 0.11 | 0.1775 | −0.0675 | 0.00456 |
| 0.23 | 0.1775 | +0.0525 | 0.00276 |
| 0.29 | 0.1775 | +0.1125 | 0.01266 |
| 0.47 | 0.47 | 0 | 0 |
| | | **MSE** | **0.00464** |

Reproduce it:
```python
import numpy as np
from sklearn.cluster import KMeans
w = np.array([-0.52,-0.45,-0.34,-0.12,-0.09,0.08,0.11,0.23,0.29,0.47]).reshape(-1,1)
km = KMeans(n_clusters=4, init=np.array([[-0.52],[-0.19],[0.14],[0.47]]), n_init=1).fit(w)
print(km.cluster_centers_.ravel())    # [-0.4367 -0.105  0.1775  0.47 ]
print(km.labels_)                     # [0 0 0 1 1 2 2 2 2 3]
```

---

<a id="s4-4"></a>
## 4.4 What is actually stored: index matrix + codebook

![codebook toy](figures/q_codebook_toy.png)

Each weight is now **"which centroid?"**, a number from 0 to k−1, so it needs only $`\log_2 k`$ = `bits` bits. The real values live once in a small table, the **codebook**.

```math
\underbrace{W}_{\text{float32}} \;\approx\; \text{codebook}\big[\,\underbrace{I}_{\text{bits-bit indices}}\,\big]
```

**Storage per layer**, with n non-zeros, b bits and k = 2^b:

```math
\text{before: } 32\,n \text{ bits} \qquad\qquad \text{after: } \underbrace{b\,n}_{\text{indices}} + \underbrace{32\,k}_{\text{codebook}} \text{ bits}
\qquad\Rightarrow\qquad \text{ratio} = \frac{32\,n}{b\,n + 32\,k}
```

| | toy (n=10, b=2) | your c6 (n=22,119, b=4) | your c12 (n=88,474, b=4) |
|---|---|---|---|
| before | 320 bits | 707,808 bits | 2,831,168 bits |
| indices | 20 bits | 88,476 bits | 353,896 bits |
| codebook | 128 bits | 512 bits | 512 bits |
| ratio | 2.2× (codebook dominates) | **7.95×** | **7.99×** |

For real layers the codebook is negligible, and the ratio approaches 32/b = **8× for 4 bits**. That's the `quant_bits / 32` factor in the lab's formula ([Section 6](06_compression_and_report_check.md)).

---

<a id="s4-5"></a>
## 4.5 What it did to your real weights

**c6 codebook** (the 16 centroids, from `ckpts/codebook_vgg16.npy`, layer index 5):

```
negative: −0.0922 −0.0749 −0.0636 −0.0548 −0.0476 −0.0407 −0.0321
positive:  0.0269  0.0366  0.0441  0.0514  0.0594  0.0693  0.0817  0.0996  0.1301
```

- The centroids are **dense where the weights are dense** (around ±0.05) and sparse in the tails. That's K-means minimising squared error.
- 7 negative and 9 positive centroids: K-means spends more centroids on the side with more weight mass and a longer tail.
- **No centroid in (−0.027, +0.027)**: that range was emptied by pruning, so no weight sits there.

**How much error did 4 bits cause?** Signal-to-quantization-noise ratio, $`\text{SQNR} = 10\log_{10}\big(\operatorname{Var}(w)/\text{MSE}\big)`$, computed per layer from your checkpoints:

| layer | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | c10 | c11 | c12 | c13 | fc1 | fc2 | fc3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SQNR (dB) | 25.6 | 22.3 | 23.8 | 24.8 | 24.8 | 25.2 | 25.5 | 23.7 | 22.0 | 21.7 | 20.9 | **17.1** | **17.4** | 21.7 | 22.8 | 26.1 |

20 dB means the error's power is 1% of the weights' power. c12 and c13 have the lowest SQNR (most distortion). Their weights are extremely peaked near zero (see [§5.5](05_huffman_coding.md#s5-5)), so a few centroids must cover long, thin tails.

---

<a id="s4-6"></a>
## 4.6 `quantize.py` line by line

<a id="q1"></a>
**[Q1]** · [`quantize.py` L9–L18 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/quantize.py#L9-L18) · Explained in → [§4.6](#s4-6)
```python
def quantize_whole_model(net, bits=8):
    cluster_centers = []                 # will hold one codebook (array of k floats) per layer
    assert isinstance(net, nn.Module)
    layer_ind = 0
    k = 2 ** bits                        # bits=4 → k=16 shared values per layer
```

<a id="q2"></a>
**[Q2]** · [`quantize.py` L20–L32 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/quantize.py#L20-L32) · Explained in → [§4.6](#s4-6)
```python
    for n, m in net.named_modules():
        if isinstance(m, PrunedConv):
            weight_tensor = m.conv.weight
            weight_np = weight_tensor.data.cpu().numpy()          # [out, in, 3, 3] copy on CPU
            non_zero_mask = weight_np != 0                          # True where the weight survived pruning
            non_zero_weights = weight_np[non_zero_mask].reshape(-1, 1)   # n×1 column (sklearn wants 2-D)
```

<a id="q3"></a>
**[Q3]** · [`quantize.py` L36–L39 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/quantize.py#L36-L39) · Explained in → [§4.6](#s4-6)
```python
            n_unique = len(np.unique(non_zero_weights))
            current_k = min(k, n_unique)          # can't make 16 clusters from 10 distinct values
```

<a id="q4"></a>
**[Q4]** · [`quantize.py` L42–L47 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/quantize.py#L42-L47) · Explained in → [§4.6](#s4-6)
```python
            kmeans = KMeans(n_clusters=current_k, init='k-means++', n_init=1, max_iter=50)
            kmeans.fit(non_zero_weights)                         # Lloyd: assign ↔ update, ≤ 50 rounds
            centroids = kmeans.cluster_centers_.astype(np.float32)   # shape [k, 1]
            labels = kmeans.labels_                              # shape [n], values 0..k-1  (= the index matrix)
```

<a id="q5"></a>
**[Q5]** · [`quantize.py` L50–L51 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/quantize.py#L50-L51) · Explained in → [§4.6](#s4-6)
```python
            weight_np[non_zero_mask] = centroids[labels].reshape(-1)      # w_i ← c_{a(i)}  (decode)
            weight_tensor.data.copy_(torch.from_numpy(weight_np).to(device))  # write back into the model
```

<a id="q6"></a>
**[Q6]** · [`quantize.py` L54–L57 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/quantize.py#L54-L57) · Explained in → [§4.6](#s4-6)
```python
            cluster_centers.append(centroids.reshape(-1))    # this layer's codebook (k floats)
            layer_ind += 1
            print("Complete %d layers quantization..." %layer_ind)
```

<a id="q7"></a>
**[Q7]** · [`quantize.py` L58–L93 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/quantize.py#L58-L93) · Explained in → [§4.6](#s4-6)
```python
        elif isinstance(m, PruneLinear):
            weight_tensor = m.linear.weight          # ← the only difference: .linear instead of .conv
            ...                                      # identical steps 1–5
    return np.array(cluster_centers, dtype=object)  # 16 codebooks, one per layer
```

Code: [Q1](#q1), [Q2](#q2), [Q3](#q3), [Q4](#q4), [Q5](#q5), [Q6](#q6), [Q7](#q7)

**Mapping the code to the math in [§4.2](#s4-2):**

| Math | Code |
|---|---|
| the n non-zero weights $`w_i`$ | `non_zero_weights` ([Q2]) |
| $`k = 2^{b}`$ | `k = 2 ** bits` ([Q1]) |
| minimise $`J`$ by Lloyd's algorithm | `KMeans(...).fit(...)` ([Q4]) |
| centroids $`c_j`$ = codebook | `kmeans.cluster_centers_` ([Q4]) |
| assignment $`a(i)`$ = index matrix | `kmeans.labels_` ([Q4]) |
| $`w_i \leftarrow c_{a(i)}`$ | `centroids[labels]` written into `weight_np[non_zero_mask]` ([Q5]) |

**Data flow for one layer (c6), with shapes:**

```
m.conv.weight  [128,128,3,3] float32 (GPU)
   │ .data.cpu().numpy()
weight_np      [128,128,3,3]  ── != 0 ──▶ non_zero_mask [128,128,3,3] bool (22,119 True)
   │ [non_zero_mask].reshape(-1,1)
non_zero_weights [22119, 1]
   │ KMeans(16).fit
centroids [16,1]   labels [22119]  (values 0..15)
   │ centroids[labels].reshape(-1)            (each weight → its centroid value)
weight_np[non_zero_mask] = …   (zeros untouched)
   │ torch.from_numpy(…).to(device) → weight_tensor.data.copy_
m.conv.weight  now holds only 16 distinct non-zero values
```

Why each detail matters:
- **`weight_np != 0` instead of `m.mask`.** After reloading a checkpoint, the masks are back to all-ones ([§3.10](03_pruning.md#s3-10)), so the code reads the pruning pattern from the zeros. Excluding zeros means (1) pruned weights stay exactly 0, and (2) no centroid is wasted on the zero spike, which would hold 85% of all entries.
- **`.reshape(-1, 1)`.** sklearn expects a 2-D array `[samples, features]`. Here each sample is one weight with one feature, its value.
- **`centroids[labels]`.** NumPy *fancy indexing*: `labels` is an array of indices, so `centroids[labels]` builds an array where entry i is `centroids[labels[i]]`. This is the decode step `codebook[index]`, done for all weights in one line.
- **`.data.copy_`.** Overwrites the parameter's values in place without autograd tracking. The tensor object stays the same, so the optimizer or anything else holding a reference still sees it.
- **`np.array(cluster_centers, dtype=object)`.** A list of 16 arrays saved as an "array of arrays". Loading it needs `allow_pickle=True` (Cell 27).

---

<a id="s4-7"></a>
## 4.7 How the notebook calls it: Cells 23, 24, 25

<a id="n23"></a>
**[N23]** · [`Deepcompression.ipynb` Cell 23 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1172-L1203) · Explained in → [§4.7](#s4-7) (Assignment 4a)
```python
net = VGG16_half().to(device)
net.load_state_dict(torch.load(".../net_after_pruning.pt"))     # start from the pruned model (90.81%)
centers = quantize_whole_model(net, bits=5)                      # 32 centroids per layer
test(net)                                                        # → 90.49%
torch.save(net.state_dict(), ".../net_after_quantization_b5.pt")
np.save(".../codebook_vgg16_b5.npy", np.array(centers, dtype=object))
```

<a id="n24"></a>
**[N24]** · [`Deepcompression.ipynb` Cell 24 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1323-L1357) · Explained in → [§4.7](#s4-7) (Assignment 4b)
```python
for b in [5, 4, 3, 2]:
    net.load_state_dict(torch.load(".../net_after_pruning.pt"))   # ← reload: quantize the PRUNED model each time
    quantize_whole_model(net, bits=b)
    test(net)      # 5→90.63%  4→89.81%  3→84.50%  2→20.35%
```

<a id="n25"></a>
**[N25]** · [`Deepcompression.ipynb` Cell 25 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1406-L1443) · Explained in → [§4.7](#s4-7) (Assignment 6)
```python
optimal_bits = 4
net.load_state_dict(torch.load(".../net_after_pruning.pt"))
centers = quantize_whole_model(net, bits=optimal_bits)    # a NEW random K-means run
test(net)                                                 # → 90.06%
torch.save(net.state_dict(), ".../net_after_quantization.pt")        # submitted checkpoint
np.save(".../codebook_vgg16.npy", np.array(centers, dtype=object))   # submitted codebook
```

Code: [N23](#n23), [N24](#n24), [N25](#n25)

![bits vs accuracy](figures/q_bits_vs_acc.png)

```mermaid
flowchart LR
    P[("net_after_pruning.pt<br/>90.81%")] -->|"Cell 23: bits=5"| A["90.49%"]
    P -->|"Cell 24: bits=5,4,3,2"| B["90.63 / 89.81 / 84.50 / 20.35%"]
    P -->|"Cell 25: bits=4"| C["90.06%"] --> S[("net_after_quantization.pt<br/>codebook_vgg16.npy")]
```

**Why does 4-bit give 89.81% in Cell 24 but 90.06% in Cell 25?** Nothing was retrained. `KMeans(init='k-means++', n_init=1)` has **no `random_state`**, so every call starts from different random centroids and can converge to a different local minimum ([§4.2](#s4-2)). Different centroids mean slightly different weights and a different accuracy. Same for 5-bit: 90.63% (Cell 24) vs 90.49% (Cell 23). The run-to-run spread (~0.25 points) is about the same size as the 4-bit vs 5-bit difference, so a single run isn't enough to rank bit widths precisely.

**Why 2 bits collapses.** With k = 4 there are roughly 2 centroids per sign, so every weight in a layer becomes one of ~4 values. Re-running K-means on your pruned weights gives these SQNRs ([§4.8](#s4-8)):

| bits | most layers | c12 / c13 | accuracy (Cell 24) |
|---|---|---|---|
| 5 | 26–33 dB | 23 dB | 90.63% |
| 4 | 21–26 dB | 17 dB | 89.81% |
| 3 | 15–20 dB | 12 dB | 84.50% |
| 2 | 10–16 dB | **6 dB** | **20.35%** |

At 6 dB the error's power is 1/4 of the weights' power, so the typical error is half the typical weight. Errors from all 16 layers stack up through the network, and at 2 bits that is too much.

---

<a id="s4-8"></a>
## 4.8 How many bits? Error vs bits, mathematically

![SQNR vs bits](figures/q_sqnr_vs_bits.png)

*Computed here by re-running K-means on your pruned weights for 1–6 bits.*

**Rule of thumb.** If k centroids split the weight range into cells of width Δ, rounding error is roughly uniform in [−Δ/2, Δ/2], so

```math
\text{MSE} \approx \frac{\Delta^2}{12}, \qquad \Delta \propto \frac{1}{k} = 2^{-b}
\quad\Rightarrow\quad \text{MSE} \propto 4^{-b}
\quad\Rightarrow\quad \text{SQNR} \approx 6.02\,b + \text{const (dB)}
```

**Each extra bit halves the error's amplitude: ≈ +6 dB.** Your layers follow this closely, with c12 going 6.1 → 11.6 → 17.0 → 22.9 dB for 2 → 3 → 4 → 5 bits.

So accuracy vs bits has a "knee": while the error is far below what the network tolerates (≥ 4 bits here), extra bits buy almost nothing. Below it (3 → 2 bits) accuracy collapses. **4 bits is the smallest width above the knee**, the cheapest that keeps ≥ 89.5%. That's the justification for `optimal_bits = 4`.

---

<a id="s4-9"></a>
## 4.9 What this lab does *not* do: trained quantization

In the Deep Compression paper, after clustering, the **centroids are fine-tuned** with backprop. All weights sharing centroid $`c_j`$ are the same parameter, so its gradient is the sum of theirs:

```math
\frac{\partial L}{\partial c_j} \;=\; \sum_{i\,:\,a(i)=j} \frac{\partial L}{\partial w_i},
\qquad c_j \leftarrow c_j - \eta\,\frac{\partial L}{\partial c_j}
```

```
gradient of each weight (4×4)     group by index        sum per group      update codebook
[[ .  -0.02  .   0.01],          00: -0.02 -0.01 -0.03  →  -0.06      c₀ ← c₀ − η·(−0.06)
 [0.03  .  -0.01  .  ],          01: -0.01  0.02        →   0.01      c₁ ← c₁ − η·( 0.01)
 [ .   0.04 -0.01 0.02],   ──▶   10:  0.01  0.03 0.02 0.00 → 0.06     c₂ ← c₂ − η·( 0.06)
 [0.02  .  -0.03 0.00]]          11:  0.04              →   0.04      c₃ ← c₃ − η·( 0.04)
```

This lab's `quantize.py` only clusters (one-shot). The small accuracy drop 90.81% → 90.06% is the cost of that. Adding centroid fine-tuning is a good extension for your rewrite: it usually recovers most of the drop and may let 3 bits work.

---

<a id="s4-10"></a>
## 4.10 Verified against your checkpoints

I loaded `ckpts/net_after_pruning.pt`, `ckpts/net_after_quantization.pt` and `ckpts/codebook_vgg16.npy` (with a NumPy reader, no training) and checked every layer:

| Check | Result |
|---|---|
| distinct non-zero values per layer in `net_after_quantization.pt` | **16 in all 16 layers** |
| those values equal `codebook_vgg16.npy[layer]` | **yes, all 16 layers** (to 1e-6) |
| zero pattern identical before and after quantization | **yes, all 16 layers** (quantization never re-grows or removes a weight) |
| BatchNorm parameters and biases unchanged by quantization | **yes** (only conv/linear weights are quantized) |
| non-zeros | 571,759, the same as after pruning |

---

<a id="s4-11"></a>
## 4.11 Quirks and re-implementation checklist

| # | Where | Issue | Fix |
|---|---|---|---|
| 1 | [Q4] | no `random_state` → results differ every run (89.81 vs 90.06%) | `random_state=0`, or `n_init=10` to keep the best of 10 starts |
| 2 | [Q4] | `max_iter=50`, `n_init=1` may stop at a poorer local minimum | more inits, or the paper's linear init |
| 3 | L22 | a leftover `pass` before the docstring (harmless) | delete |
| 4 | [Q2]/[Q7] | conv and linear branches are copy-pasted | one helper `quantize_layer(weight)` |
| 5 | [Q3] | `np.unique` on every layer is O(n log n), fine here | — |
| 6 | — | no centroid fine-tuning ([§4.9](#s4-9)) | extension |
| 7 | — | labels aren't returned, so Huffman coding has to re-discover them with `np.isclose` ([§5.6](05_huffman_coding.md#s5-6)) | also return `labels` per layer |

**Checklist**
- [ ] For each `PrunedConv` / `PruneLinear`: take non-zeros → KMeans(k=2^bits) → replace with `centroids[labels]` → write back → keep the codebook.
- [ ] Toy test: the 10 toy weights with linear init → centroids `[-0.4367, -0.105, 0.1775, 0.47]`, MSE 0.00464.
- [ ] On `ckpts/net_after_pruning.pt` at 4 bits: every layer has ≤ 16 unique non-zeros, and the non-zero count stays 571,759.
- [ ] Test accuracy ≈ 90% (it'll vary by run, roughly 89.8–90.1%).
- [ ] Extension: `random_state`, linear init, centroid fine-tuning.

[⬅ Section 3: Pruning](03_pruning.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Huffman coding ➡](05_huffman_coding.md)
