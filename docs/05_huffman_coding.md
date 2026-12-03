# Section 5 — Huffman coding: `huffman_coding.py`

[⬅ Section 4: Quantization](04_quantization.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Compression ratio & report check ➡](06_compression_and_report_check.md)

> **Goal of this section:** see why "4 bits per weight" can become 3.35 bits *without changing a single weight*. You'll get the math (entropy, prefix codes), a hand-worked tree on the 4×4 running example, a bit-by-bit encode/decode, your real per-layer numbers, and `huffman_coding.py` line by line, linked to notebook Cells 27–28.

**Contents**
- [5.1 The idea in one picture](#s5-1)
- [5.2 The math: prefix codes, average length, entropy](#s5-2)
- [5.3 Worked example: the 4×4 running matrix, by hand](#s5-3)
- [5.4 Encode and decode a real bitstream (19 bits vs 20)](#s5-4)
- [5.5 Your real layers](#s5-5)
- [5.6 `huffman_coding.py` line by line](#s5-6)
- [5.7 How the notebook calls it: Cells 27 and 28](#s5-7)
- [5.8 Why accuracy cannot change](#s5-8)
- [5.9 Verified against your checkpoints](#s5-9)
- [5.10 Quirks and re-implementation checklist](#s5-10)

---

<a id="s5-1"></a>
## 5.1 The idea in one picture

After 4-bit quantization ([Section 4](04_quantization.md)), each non-zero weight is one of 16 centroids, so a fixed-length code spends **4 bits on every weight**. But the 16 centroids are **not equally common**. In c12, the two centroids nearest zero (±0.0017) cover **50%** of all weights, and the outermost ones appear fewer than 100 times out of 88,474.

**Huffman's idea:** give **short codes to common values** and **long codes to rare ones**, like Morse code (E = `·`, Q = `−−·−`).

![per-centroid frequency with code lengths](figures/h_freq_real.png)

*Bar height = how often each centroid is used (from `ckpts/huffman_freq.npy`); number on top = its Huffman code length in bits (from `ckpts/huffman_coding.npy`). c1 (left) is fairly flat, so it gets codes of 3–6 bits and saves only a little. c12 (right) is sharply peaked, so its two tallest bars get 2-bit codes, and it saves 27%.*

---

<a id="s5-2"></a>
## 5.2 The math: prefix codes, average length, entropy

Let a layer use symbols (centroids) $`s_1..s_k`$ with counts $`n_j`$ and probabilities $`p_j = n_j / n`$. A code assigns each symbol a bit string of length $`\ell_j`$.

**1. Average code length** (what `compute_average_bits` returns):

```math
L \;=\; \sum_j p_j\,\ell_j \;=\; \frac{\sum_j n_j\,\ell_j}{\sum_j n_j}\quad\text{bits per weight}
```

**2. Prefix-free.** No codeword is the start of another (`0`, `10`, `110`, `111` ✓; `0`, `01` ✗). Then a bitstream can be decoded left-to-right with **no separators**: as soon as the bits read so far match a codeword, that symbol is done. Prefix codes are exactly the codes that fit as leaves of a binary tree, where the codeword is the path from root to leaf (left = 0, right = 1).

**3. Kraft inequality.** Any prefix code satisfies $`\sum_j 2^{-\ell_j} \le 1`$. (A 1-bit code uses half the "code space", a 2-bit code a quarter, and so on.) A Huffman tree is full (every internal node has 2 children), so equality holds: $`\sum_j 2^{-\ell_j} = 1`$.

**4. Entropy = the lower limit** (Shannon):

```math
H \;=\; -\sum_j p_j \log_2 p_j \qquad\qquad H \;\le\; L_{\text{Huffman}} \;<\; H + 1
```

No lossless code can average fewer than $`H`$ bits per symbol. **Huffman's algorithm gives the best possible prefix code** for the given frequencies, never more than 1 bit above $`H`$. In your layers it's only 0.016–0.038 bits above ([§5.5](#s5-5)).

| Distribution of the 16 centroids | Entropy H | What Huffman gives |
|---|---|---|
| perfectly uniform ($`p_j = 1/16`$) | 4.0 bits | 4 bits each: **no saving** |
| your c1 (fairly flat) | 3.70 bits | 3.73 bits (−6.7%) |
| your c12 (peaked) | 2.89 bits | 2.91 bits (−27.3%) |
| one centroid only | 0 bits | 1 bit (the code's edge case, [H2](#h2)) |

**Huffman's algorithm (greedy):**
1. Make one leaf per symbol, weighted by its count. Put them all in a min-heap.
2. Pop the **two smallest**. Join them under a new node whose weight is their sum. The first one popped gets bit `0`, the second gets `1`. Push the new node back.
3. Repeat until one node (the root) is left. Each symbol's code is its root-to-leaf path.

Why greedy works: the two rarest symbols should be the deepest leaves (siblings), because putting a frequent symbol deep would cost more. Merging them reduces the problem to k−1 symbols, and the same argument applies again.

---

<a id="s5-3"></a>
## 5.3 Worked example: the 4×4 running matrix, by hand

Continuing from [§4.3](04_quantization.md#s4-3): the 10 non-zero weights became 4 centroids with counts

| centroid | −0.4367 | −0.105 | 0.1775 | 0.47 |
|---|---|---|---|---|
| count $`n_j`$ | 3 | 2 | **4** | 1 |
| $`p_j`$ | 0.3 | 0.2 | 0.4 | 0.1 |
| fixed 2-bit index | `00` | `01` | `10` | `11` |

**Heap trace.** This is exactly what [H3](#h3)–[H4](#h4) do. Each heap entry is `[count, [symbol, code-so-far], ...]`:

| step | popped `lo` (gets `0`) | popped `hi` (gets `1`) | pushed back | codes so far |
|---|---|---|---|---|
| start | | | `[1,0.47] [2,−0.105] [3,−0.4367] [4,0.1775]` | all `""` |
| 1 | `[1, 0.47]` | `[2, −0.105]` | `[3, 0.47, −0.105]` | 0.47=`0`, −0.105=`1` |
| 2 | `[3, −0.4367]` ⚠ tie | `[3, 0.47, −0.105]` | `[6, −0.4367, 0.47, −0.105]` | −0.4367=`0`, 0.47=`10`, −0.105=`11` |
| 3 | `[4, 0.1775]` | `[6, ...]` | `[10, all]` = root | **0.1775=`0`, −0.4367=`10`, 0.47=`110`, −0.105=`111`** |

⚠ **The tie at step 2:** both entries have count 3, so Python compares the next list element, `['-0.4367', '']` vs `['0.47', '0']`. That's a **string** comparison, and `'-'` < `'0'`, so `−0.4367` pops first. Ties don't change the average length (every Huffman tree is optimal), but they can change which symbol gets which code.

Notice the codes are built **backwards**: each merge *prepends* a bit (`'0' + pair[1]`). The last merge decides the first bit.

![Huffman trees](figures/h_tree_toy.png)

*Left: this toy layer. Right: a bigger 8-symbol example with counts 40/25/12/10/6/4/2/1. There the common symbol gets 1 bit, the rarest gets 6 bits, the average is 2.40 bits vs 3 fixed, and the entropy is 2.34.*

**The numbers:**

```math
L = 0.4(1) + 0.3(2) + 0.1(3) + 0.2(3) = 1.9\ \text{bits}
\qquad
H = -\big(0.4\log_2 0.4 + 0.3\log_2 0.3 + 0.2\log_2 0.2 + 0.1\log_2 0.1\big) = 1.846\ \text{bits}
```

```math
\text{Kraft: } 2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1 \quad ✓ \qquad\qquad 1.846 \le 1.9 < 2.846 \quad ✓
```

---

<a id="s5-4"></a>
## 5.4 Encode and decode a real bitstream (19 bits vs 20)

The 10 quantized non-zeros of the toy matrix, read row by row:

```
value :  −0.4367  0.1775  0.1775  −0.105  0.47  −0.4367  0.1775  −0.105  −0.4367  0.1775
fixed :    00      10      10      01     11     00      10      01      00      10     → 20 bits
huffman:   10      0       0       111    110    10      0       111     10      0      → 19 bits
```

Huffman bitstream: **`1000111110100111100`** (19 bits, no separators needed).

**Decoding** walks the tree from the root, one bit at a time, and outputs a symbol whenever it reaches a leaf:

```
bits read   1 → 0          ⇒ leaf "10"  = −0.4367   (restart at root)
            0              ⇒ leaf "0"   =  0.1775
            0              ⇒ leaf "0"   =  0.1775
            1 → 1 → 1      ⇒ leaf "111" = −0.105
            1 → 1 → 0      ⇒ leaf "110" =  0.47
            ...            (every value comes back exactly)
```

```python
codes = {'0.1775': '0', '-0.4367': '10', '0.47': '110', '-0.105': '111'}
inv = {v: k for k, v in codes.items()}
bits, out, cur = "1000111110100111100", [], ""
for b in bits:
    cur += b
    if cur in inv:            # prefix-free ⇒ the first match is the right one
        out.append(inv[cur]); cur = ""
print(out)   # ['-0.4367', '0.1775', '0.1775', '-0.105', '0.47', '-0.4367', '0.1775', '-0.105', '-0.4367', '0.1775']
```

Saving here is 1 bit of 20 (5%). On a real layer the saving depends on how uneven the frequencies are ([§5.5](#s5-5)).

---

<a id="s5-5"></a>
## 5.5 Your real layers

Computed from `ckpts/huffman_freq.npy` and `ckpts/huffman_coding.npy`. The "Huffman avg L" column matches the Cell 27 printout to 4 decimals.

| layer | non-zeros n | entropy H | Huffman avg L | L − H | shortest / longest code | fixed 4-bit size | Huffman size | saved |
|---|---|---|---|---|---|---|---|---|
| c1 | 130 | 3.704 | 3.7308 | 0.027 | 3 / 6 | 520 b | 485 b | 6.7% |
| c2 | 1,383 | 3.663 | 3.6891 | 0.026 | 3 / 7 | 5,532 b | 5,102 b | 7.8% |
| c3 | 2,765 | 3.573 | 3.5971 | 0.024 | 3 / 8 | 11,060 b | 9,946 b | 10.1% |
| c4 | 5,530 | 3.677 | 3.7074 | 0.030 | 3 / 7 | 22,120 b | 20,502 b | 7.3% |
| c5 | 11,060 | 3.495 | 3.5140 | 0.019 | 3 / 9 | 44,240 b | 38,865 b | 12.1% |
| c6 | 22,119 | 3.636 | 3.6718 | 0.036 | 3 / 6 | 88,476 b | 81,217 b | 8.2% |
| c7 | 22,119 | 3.676 | 3.7120 | 0.036 | 3 / 7 | 88,476 b | 82,106 b | 7.2% |
| c8 | 44,237 | 3.602 | 3.6222 | 0.021 | 3 / 8 | 176,948 b | 160,237 b | 9.4% |
| c9 | 88,474 | 3.524 | 3.5492 | 0.025 | 3 / 8 | 353,896 b | 314,015 b | 11.3% |
| c10 | 88,474 | 3.525 | 3.5603 | 0.035 | 3 / 8 | 353,896 b | 314,992 b | 11.0% |
| c11 | 88,474 | 3.357 | 3.3949 | 0.038 | 2 / 9 | 353,896 b | 300,360 b | 15.1% |
| **c12** | 88,474 | 2.893 | **2.9083** | 0.016 | 2 / 11 | 353,896 b | 257,306 b | **27.3%** |
| **c13** | 88,474 | 2.923 | **2.9433** | 0.021 | 2 / 10 | 353,896 b | 260,408 b | **26.4%** |
| fc1 | 9,831 | 3.363 | 3.3962 | 0.034 | 2 / 8 | 39,324 b | 33,388 b | 15.1% |
| fc2 | 9,831 | 3.505 | 3.5297 | 0.024 | 3 / 9 | 39,324 b | 34,700 b | 11.8% |
| fc3 | 384 | 3.738 | 3.7734 | 0.035 | 3 / 7 | 1,536 b | 1,449 b | 5.7% |
| **all** | **571,759** | 3.322 | **3.3494** | 0.027 | 2 / 11 | 2,287,036 b | 1,915,078 b | **16.3%** |

![bits per layer](figures/h_bits_per_layer.png)

**Reading it:**
- **Every bar is below 4 and just above its orange dot (the entropy).** Huffman is within 0.04 bits of the theoretical best everywhere.
- **The global 3.3494 is a weighted average**, $`\sum n_\ell L_\ell / \sum n_\ell`$, not the plain mean of the 16 numbers (that would be 3.52). The big layers c9–c13 (88,474 weights each) dominate it, and c12/c13 pull it down.
- **Why c12 and c13 compress best:** their weights are very concentrated near zero (σ ≈ 0.0016 for c12, see [§2.15](02_training_train_util.md#s2-15)). K-means puts two centroids at ±0.0017 that catch 50% of the weights, so they get 2-bit codes:

| c12 centroid | count | p | code | length |
|---|---|---|---|---|
| +0.00166 | 23,107 | 0.261 | `10` | 2 |
| −0.00169 | 20,808 | 0.235 | `01` | 2 |
| +0.00275 | 12,777 | 0.144 | `111` | 3 |
| −0.00287 | 10,464 | 0.118 | `001` | 3 |
| … 8 more … | | | | 4–9 |
| +0.03295 | 70 | 0.0008 | `1100010101` | 10 |
| −0.03496 | 41 | 0.0005 | `11000101001` | 11 |
| +0.05687 | 18 | 0.0002 | `11000101000` | 11 |

A common symbol saves 2 bits each time it's used (23,107 times). A rare one costs 7 extra bits but is used only 18 times. Net: 88,474 × (4 − 2.908) = **96,590 bits saved** in this one layer.

---

<a id="s5-6"></a>
## 5.6 `huffman_coding.py` line by line

```mermaid
flowchart TD
    NB["Cell 27<br/>huffman_coding(net, centers)"] --> HC
    subgraph HC["huffman_coding (L97–134) — loops over the 16 layers"]
      direction TB
      W["weight = m.conv/linear.weight → numpy"] --> PL["_huffman_coding_per_layer(weight, center)"]
      PL --> AV["compute_average_bits(enc, freq)"]
    end
    subgraph PLs["_huffman_coding_per_layer (L11–73)"]
      direction TB
      F["H1 count each centroid<br/>np.isclose(weight, c)"] --> E1{"H2 only 1 symbol?"}
      E1 -- yes --> R1["code '0'"]
      E1 -- no --> HP["H3 heap of [count,[sym,'']]"] --> MG["H4 pop 2, prepend 0/1, push sum<br/>until 1 node"] --> EX["H5 read codes from root"]
    end
    PL -.-> PLs
    HC --> OUT["freq_map, encodings_map<br/>(lists of 16 dicts) → saved as .npy"]
```

<a id="h1"></a>
**[H1]** · [`huffman_coding.py` L32–L39 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/huffman_coding.py#L32-L39) · Explained in → [§5.6](#s5-6)
```python
    frequency = {}
    for c in centers:                                             # the 16 centroids of this layer
        count = np.count_nonzero(np.isclose(weight, c, atol=1e-5))  # how many weights equal c
        if count > 0:
            frequency[str(c)] = int(count)                         # key = the value as a STRING
```
- `np.isclose(weight, c)` compares the whole weight tensor (e.g. `[256,256,3,3]`) to one number and gives a boolean tensor of the same shape. `count_nonzero` counts the `True`s. That's $`n_j`$.
- It doesn't use `==` because the centroids were stored as float32 and written back through PyTorch. `isclose` tolerates tiny rounding differences.
- **The pruned zeros are never counted**, because no centroid is near 0 ([§4.5](04_quantization.md#s4-5)). So the counts add up to exactly the non-zero count (checked: 571,759 in total).
- Cost: 16 full passes over the tensor per layer. Fine at this size.

<a id="h2"></a>
**[H2]** · [`huffman_coding.py` L41–L44 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/huffman_coding.py#L41-L44) · Explained in → [§5.6](#s5-6)
```python
    if len(frequency) == 1:                       # a tree with one leaf has no edges → code would be ""
        encodings = {list(frequency.keys())[0]: '0'}
        return encodings, frequency
```
Without this, the only code would be the empty string `""` and the average length would be 0 bits, which isn't storable. This never triggers in your model, since every layer uses all 16 centroids.

<a id="h3"></a>
**[H3]** · [`huffman_coding.py` L46–L49 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/huffman_coding.py#L46-L49) · Explained in → [§5.6](#s5-6)
```python
    heap = [[wt, [sym, ""]] for sym, wt in frequency.items()]   # [[3, ['-0.4367', '']], [2, ['-0.105', '']], ...]
    heapq.heapify(heap)                                          # O(k): smallest count at heap[0]
```
**Node format:** `[total_count, [sym_a, code_a], [sym_b, code_b], ...]`. Instead of a real tree with pointers, each node is a flat list of **all the leaves under it**, each with the code built so far. That's all the algorithm needs, because a merge only has to prepend one bit to every leaf below.

<a id="h4"></a>
**[H4]** · [`huffman_coding.py` L51–L65 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/huffman_coding.py#L51-L65) · Explained in → [§5.6](#s5-6), trace in [§5.3](#s5-3)
```python
    while len(heap) > 1:
        lo = heapq.heappop(heap)              # smallest count
        hi = heapq.heappop(heap)              # 2nd smallest
        for pair in lo[1:]:
            pair[1] = '0' + pair[1]           # every leaf under lo: prepend 0
        for pair in hi[1:]:
            pair[1] = '1' + pair[1]           # every leaf under hi: prepend 1
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])   # new parent node
```
- With k = 16 symbols the loop runs **k − 1 = 15 times** (each merge removes one heap entry).
- `lo[1:]` skips the count and gives the leaf pairs. `pair[1] = ...` mutates the inner list in place, so the update carries along into the merged node.
- A leaf's code length = how many merges it took part in = its depth in the tree. Rare symbols get merged early and often, so their codes are long.

<a id="h5"></a>
**[H5]** · [`huffman_coding.py` L67–L73 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/huffman_coding.py#L67-L73) · Explained in → [§5.6](#s5-6)
```python
    encodings = {}
    if heap:
        for pair in heap[0][1:]:              # the root lists every leaf with its finished code
            encodings[pair[0]] = pair[1]      # {'0.1775': '0', '-0.4367': '10', ...}
    return encodings, frequency
```

<a id="h6"></a>
**[H6]** · [`huffman_coding.py` L76–L95 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/huffman_coding.py#L76-L95) · Explained in → [§5.2](#s5-2)
```python
def compute_average_bits(encodings, frequency):
    total = 0; total_bits = 0
    for key in frequency.keys():
        total      += frequency[key]                          # Σ n_j
        total_bits += frequency[key] * len(encodings[key])    # Σ n_j · ℓ_j
    return total_bits / total                                 # L = Σ n_j ℓ_j / Σ n_j
```
This is formula 1 of [§5.2](#s5-2), word for word.

<a id="h7"></a>
**[H7]** · [`huffman_coding.py` L97–L134 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/huffman_coding.py#L97-L134) · Explained in → [§5.6](#s5-6)
```python
def huffman_coding(net, centers):
    layer_ind = 0; freq_map = []; encodings_map = []
    for n, m in net.named_modules():                 # same traversal order as quantize_whole_model
        if isinstance(m, PrunedConv):
            weight = m.conv.weight.data.cpu().numpy()
            center = centers[layer_ind]               # ← codebook i must belong to layer i
            orginal_avg_bits = round(np.log2(len(center)))      # log2(16) = 4 → "4.0000 bits"
            encodings, frequency = _huffman_coding_per_layer(weight, center)
            freq_map.append(frequency); encodings_map.append(encodings)
            huffman_avg_bits = compute_average_bits(encodings, frequency)   # e.g. 3.7308
            layer_ind += 1
        elif isinstance(m, PruneLinear):             # same, with m.linear.weight
            ...
    return freq_map, encodings_map                   # 16 dicts each
```
- **Order matters.** `centers[layer_ind]` relies on `named_modules()` visiting layers in the same order here as in `quantize_whole_model`. It does, because both loop over the same model class.
- **It only reads the weights and never writes them**, so the model is exactly the same afterwards ([§5.8](#s5-8)).

Code: [H1](#h1), [H2](#h2), [H3](#h3), [H4](#h4), [H5](#h5), [H6](#h6), [H7](#h7)

---

<a id="s5-7"></a>
## 5.7 How the notebook calls it: Cells 27 and 28

<a id="n27"></a>
**[N27]** · [`Deepcompression.ipynb` Cell 27 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1550-L1604) · Explained in → [§5.7](#s5-7) (Assignment 5)
```python
net = VGG16_half().to(device)
net.load_state_dict(torch.load(".../net_after_quantization.pt"))        # 4-bit model from Cell 25
centers = np.load(".../codebook_vgg16.npy", allow_pickle=True)          # its 16 codebooks
freq_map, encodings_map = huffman_coding(net, centers)                  # prints 16 × (4.0000 → L bits)
test(net)                                                               # → 90.06% (unchanged)
np.save(".../huffman_coding.npy", encodings_map)
np.save(".../huffman_freq.npy", freq_map)
```

<a id="n28"></a>
**[N28]** · [`Deepcompression.ipynb` Cell 28 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1632-L1661) · Explained in → [§5.7](#s5-7) (Assignment 5c)
```python
freq_map = np.load(".../huffman_freq.npy", allow_pickle=True)
encodings_map = np.load(".../huffman_coding.npy", allow_pickle=True)
for layer_freq, layer_enc in zip(freq_map, encodings_map):
    for val, count in layer_freq.items():
        total_elements += count                       # → 571,759
        total_bits += count * len(layer_enc[val])     # → 1,915,078
global_huffman_length = total_bits / total_elements   # → 3.3494 bits
```

Code: [N27](#n27), [N28](#n28)

```mermaid
flowchart LR
    Q[("net_after_quantization.pt<br/>codebook_vgg16.npy")] -->|Cell 27| H["huffman_coding()"]
    H --> F[("huffman_freq.npy<br/>16 dicts: value → count")]
    H --> E[("huffman_coding.npy<br/>16 dicts: value → bit string")]
    H --> T["test(net) → 90.06%"]
    F & E -->|Cell 28| G["global avg 3.3494 bits"] -->|Cell 30| R["compression ratio 63.7×"]
```

Cell 28 is the same weighted average as [H6], taken over all layers at once. That's why it gives 3.3494 and not the plain mean of the 16 printed numbers.

---

<a id="s5-8"></a>
## 5.8 Why accuracy cannot change

Huffman coding is **lossless**: decoding gives back exactly the same centroid values ([§5.4](#s5-4)). And in this lab the code doesn't even replace the weights with bitstreams. It only **computes** the codes and the average length ([H7] never writes to the model). So `test(net)` in Cell 27 gives **90.06%, identical to Cell 25**.

| Stage | Changes weights? | Lossy? | Accuracy |
|---|---|---|---|
| Pruning | sets 85% to 0 (then fine-tunes) | yes | 91.90 → 90.81% |
| Quantization | rounds to 16 values/layer | yes | 90.81 → 90.06% |
| **Huffman** | **no** | **no** | **90.06 → 90.06%** |

---

<a id="s5-9"></a>
## 5.9 Verified against your checkpoints

| Check | Result |
|---|---|
| frequency counts per layer sum to that layer's non-zeros | **yes, all 16** (total 571,759) |
| every centroid used in every layer | yes (16 codes per layer) |
| codes are prefix-free | **yes, all 16 layers** |
| Kraft sum $`\sum 2^{-\ell}`$ | = 1 (full tree) |
| my own independent Huffman build gives the same average | **yes, identical in all 16 layers** |
| per-layer averages = Cell 27 printout | yes (to 4 decimals) |
| global average | **3.3494** bits = Cell 28 |
| Huffman − entropy | 0.016 to 0.038 bits (theory: < 1) |

---

<a id="s5-10"></a>
## 5.10 Quirks and re-implementation checklist

| # | Where | Issue | Effect / fix |
|---|---|---|---|
| 1 | [H1] | keys are `str(float)` (e.g. `'0.0016635830979794264'`), so decoding needs the exact same string | use the centroid **index** 0..15 as the key |
| 2 | [H1] | `isclose(atol=1e-5)`: if two centroids were closer than 1e-5, weights would be double-counted; if one were within 1e-5 of 0, pruned zeros would be counted | safe here (counts sum exactly to the non-zeros); better: have `quantize_whole_model` return `labels` and use `np.bincount(labels)` |
| 3 | [H4] | ties are broken by comparing symbol *strings* | harmless (same average); add a counter as tie-breaker for determinism |
| 4 | [H7] | conv and linear branches duplicated | one helper |
| 5 | [H7] | `orginal_avg_bits` is misspelled and uses `round(log2(16))` | cosmetic |
| 6 | — | the bitstream is never actually built or stored, only its length | fine for the lab; a real deployment would also store the sparse positions ([§6.3](06_compression_and_report_check.md#s6-3)) |
| 7 | — | `compute_average_bits` divides by zero if a layer had no non-zeros | guard `if total == 0` |

**Checklist**
- [ ] Count how often each centroid occurs (non-zeros only).
- [ ] Heap of `[count, [sym, ""]]` → pop 2, prepend `0`/`1`, push the sum → until 1 left → read the codes.
- [ ] Toy test: counts {0.1775: 4, −0.4367: 3, −0.105: 2, 0.47: 1} → lengths {1, 2, 3, 3}, avg 1.9.
- [ ] 8-symbol test: counts 40/25/12/10/6/4/2/1 → avg 2.40, entropy 2.34.
- [ ] On `ckpts/net_after_quantization.pt`: per-layer averages from 3.7308 (c1) … 2.9083 (c12), global 3.3494.
- [ ] Extension: actually build the bitstream and decode it, and check you get the weights back bit-exactly.

[⬅ Section 4: Quantization](04_quantization.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Compression ratio & report check ➡](06_compression_and_report_check.md)
