# Section 2 — Training, fine-tuning and testing: `train_util.py`

[⬅ Section 1: Model](01_model_vgg16.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Pruning ➡](03_pruning.md)

> **Goal of this section:** understand how the backpropagation you know from lectures turns into ~20 lines of PyTorch. This covers data preprocessing and augmentation, `DataLoader`s, the loss, the optimizer, the **epoch loop** and **batch loop**, evaluation, checkpointing, how `finetune_after_prune` keeps pruned weights at zero, and `test()`.

`train_util.py` has three functions:

| Function | Used for (in the notebook) | Saves |
|---|---|---|
| [`train`](#s2-2) | Assignment 1: train the full model from random weights | `net_before_pruning.pt` |
| [`finetune_after_prune`](#s2-11) | Assignment 3 / 6: retrain after pruning without bringing pruned weights back | `net_after_pruning.pt` |
| [`test`](#s2-12) | everywhere: measure test accuracy | nothing |

**Contents**
- [2.1 The big picture: one training run](#s2-1)
- [2.2 The function signature and hyper-parameters](#s2-2)
- [2.3 Preprocessing and augmentation: `transforms`](#s2-3)
- [2.4 Datasets and `DataLoader`s](#s2-4)
- [2.5 Loss, optimizer, learning-rate schedule](#s2-5)
- [2.6 The epoch loop and the batch loop: backprop in code](#s2-6)
- [2.7 Tracking training accuracy and logging](#s2-7)
- [2.8 `scheduler.step()`](#s2-8)
- [2.9 The evaluation phase: `net.eval()` and `torch.no_grad()`](#s2-9)
- [2.10 Saving the best checkpoint](#s2-10)
- [2.11 `finetune_after_prune`: training with masks](#s2-11)
- [2.12 `test()`](#s2-12)
- [2.13 How the notebook calls `train_util.py`](#s2-13)
- [2.14 Re-implementation checklist](#s2-14)
- [2.15 The math with numbers: one training step, by hand](#s2-15)

---

<a id="s2-1"></a>
## 2.1 The big picture

```mermaid
flowchart TD
    A["Build transforms<br/>(augmentation + normalisation)"] --> B["CIFAR-10 datasets<br/>train 50,000 · test 10,000"]
    B --> C["DataLoaders<br/>batches of 128 / 100"]
    C --> D["criterion = CrossEntropyLoss<br/>optimizer = SGD<br/>scheduler = MultiStepLR"]
    D --> E{"for epoch in range(epochs)"}
    E --> F["net.train()"]
    F --> G{"for each batch in trainloader<br/>(391 batches)"}
    G --> H["zero_grad → forward → loss → backward → step"]
    H --> G
    G -- "epoch done" --> I["scheduler.step()"]
    I --> J["net.eval() + no_grad<br/>loop over testloader → accuracy"]
    J --> K{"best so far?"}
    K -- yes --> L["torch.save(state_dict)"]
    K -- no --> E
    L --> E
```

Vocabulary:
- **Batch (mini-batch):** a group of images processed together (128 here). One forward/backward/update per batch.
- **Step / iteration:** one batch processed = one weight update.
- **Epoch:** one full pass over all 50,000 training images = ⌈50,000 / 128⌉ = **391 steps**.
- Training for 200 epochs therefore means 200 × 391 ≈ **78,200 weight updates**.

---

<a id="s2-2"></a>
## 2.2 The function signature

<a id="t1"></a>
**[T1]** · [`train_util.py` L13 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L13) · Explained in → [§2.2](#s2-2)
```python
def train(net, epochs=100, batch_size=128, lr=0.01, reg=5e-4):
```

Code: [T1](#t1)

| Argument | Meaning | Notebook value |
|---|---|---|
| `net` | the model object (already `.to(device)`) | `VGG16_half()` |
| `epochs` | passes over the training set | **200** |
| `batch_size` | images per step | 128 |
| `lr` | learning rate: step size of each update | **0.1** |
| `reg` | weight decay (L2 regularisation) strength | 5e-4 |

At the top of the file, `device = 'cuda' if torch.cuda.is_available() else 'cpu'` picks the GPU if there is one. Every batch is moved there with `.to(device)`.

> 💡 **Side question: `net` is passed in and nothing is returned. How does the caller get the trained model?**
> Python passes objects by reference. `train` modifies the **same** `net` object's weights in place, so after `train(net, ...)` returns, the caller's `net` is trained. The function also saves a file.

---

<a id="s2-3"></a>
## 2.3 Preprocessing and augmentation: `transforms`

<a id="t2"></a>
**[T2]** · [`train_util.py` L21–L32 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L21-L32) · Explained in → [§2.3](#s2-3)
```python
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
```

Code: [T2](#t2)

A **transform** is a function applied to **each image individually, at the moment it is loaded**. `transforms.Compose([...])` chains several into one function that applies them in list order, the same idea as `nn.Sequential` but for data.

![augmentation pipeline](figures/augmentation.svg)

| Step | What it does | Why |
|---|---|---|
| `RandomCrop(32, padding=4)` | pads the 32×32 image with 4 black pixels on every side (→ 40×40), then cuts out a **random** 32×32 window | the object shifts by up to ±4 px, so the network learns that position doesn't matter |
| `RandomHorizontalFlip()` | mirrors left↔right with probability 0.5 | a cat facing left is still a cat |
| `ToTensor()` | PIL image (H×W×C, ints 0–255) → tensor `[C, H, W]`, floats 0.0–1.0 | PyTorch needs tensors, channels-first |
| `Normalize(mean, std)` | for each channel: `x = (x − mean_c) / std_c` | inputs centred around 0 with unit spread make optimisation easier (same reason as BatchNorm) |

**Key point: the augmentation is *random every time*.** In epoch 1 image #17 may be shifted left; in epoch 2 it may be flipped and shifted down. Over 200 epochs the network never sees exactly the same picture twice. This is how augmentation fights **overfitting** (memorising the 50,000 training images instead of learning general features). It acts as a much larger dataset at no cost. Without it, VGG on CIFAR-10 typically ends around 85–87% instead of 91–92%.

The numbers `(0.4914, 0.4822, 0.4465)` are the mean R, G, B values over the CIFAR-10 training set. The second tuple is commonly used as the per-channel std; these exact values are a widely copied convention, and small differences don't matter.

**The test transform has no randomness.** We want to measure accuracy on the real test images, the same way every time. But it **must** use the same `Normalize`, because the network was trained on normalised inputs.

> 💡 **Side question: is the data augmented *before* training, creating new files?**
> No. Nothing is written to disk. The dataset stores the 50,000 original images, and the transform runs on the fly each time the `DataLoader` asks for an image ([§2.4](#s2-4)). That's why the same image looks different each epoch.

---

<a id="s2-4"></a>
## 2.4 Datasets and `DataLoader`s

<a id="t3"></a>
**[T3]** · [`train_util.py` L34–L40 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L34-L40) · Explained in → [§2.4](#s2-4)
```python
    best_acc = 0  # best test accuracy
    start_epoch = 0  # start from epoch 0 or last checkpoint epoch
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=16)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
```

Code: [T3](#t3)

**Dataset** = "how to get item *i*". `CIFAR10(...)`:
- downloads ~170 MB to `./data` the first time (`download=True`), then reuses it;
- `train=True` gives the 50,000 training images, `train=False` the 10,000 test images (10 classes, balanced);
- `trainset[i]` returns `(transformed_image_tensor, label)`, where the label is an int 0–9.

**DataLoader** = "turn a dataset into batches":

```
trainset[0..49999]  ──shuffle──▶  [idx 3121, 88, 40017, ...]  ──group by 128──▶  batch 0, batch 1, … batch 390
                                                                                  │
                                         each batch: inputs  [128, 3, 32, 32]  (float images)
                                                     targets [128]             (int labels)
```

| Option | Value | Why |
|---|---|---|
| `batch_size` | 128 (train), 100 (test) | how many images per step; 10,000/100 = exactly 100 test batches |
| `shuffle=True` (train) | new random order every epoch | so batches differ each epoch, which helps SGD generalise |
| `shuffle=False` (test) | fixed order | evaluation doesn't need randomness |
| `num_workers` | 16 / 2 | background CPU processes that load and augment images while the GPU trains |

> ⚠️ `num_workers=16` was fine on Colab. On a laptop (especially Windows) use 2–4, or loading can fail or slow down. On Windows, if you run this from a `.py` script rather than a notebook, the code must sit inside `if __name__ == "__main__":`.

> ⚠️ `start_epoch` is always 0 here. It's a placeholder for resuming from a checkpoint, which this code doesn't implement.

---

<a id="s2-5"></a>
## 2.5 Loss, optimizer, learning-rate schedule

<a id="t4"></a>
**[T4]** · [`train_util.py` L42–L45 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L42-L45) · Explained in → [§2.5](#s2-5)
```python
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=reg, nesterov=False)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(epochs*0.5), int(epochs*0.75)], gamma=0.1)
```

Code: [T4](#t4)

### `criterion = nn.CrossEntropyLoss()`: "how wrong are we?"
For one image with logits `z` (10 numbers from the model) and true class `y`:

```
softmax:     p_k = exp(z_k) / Σ_j exp(z_j)            ← turns scores into probabilities that sum to 1
loss:        L   = −log( p_y )                          ← small if the true class has high probability
batch loss:  mean of L over the 128 images
```

| p(true class) | loss |
|---|---|
| 0.99 | 0.01 |
| 0.50 | 0.69 |
| 0.10 (= random guess) | 2.30 |
| 0.01 | 4.6 |

This is why the model has no softmax layer ([§1.6](01_model_vgg16.md#s1-6)): `CrossEntropyLoss` does softmax + log together, which is also more numerically stable.

### `optimizer = optim.SGD(...)`: "how do we change the weights?"
`net.parameters()` hands the optimizer every learnable tensor (conv/linear weights, biases, BatchNorm γ/β), possible only because of the `nn.Module` registration explained in [§1.4](01_model_vgg16.md#s1-4).

PyTorch's SGD update for each weight `w` with gradient `g`:

```
g ← g + reg · w          (weight decay: pulls weights toward 0 → simpler model, less overfitting)
v ← 0.9 · v + g          (momentum: running average of past gradients → smoother, faster descent)
w ← w − lr · v           (the actual gradient-descent step)
```

Plain gradient descent from lectures is the last line with `v = g`. Momentum is like a ball rolling downhill: it builds up speed in consistent directions and damps zig-zagging.

### `scheduler = MultiStepLR(...)`: "when do we take smaller steps?"
With `epochs=200`, `milestones=[100, 150]`, `gamma=0.1`:

```
lr
0.1   ┤████████████████████████████████████████████████
0.01  ┤                                                ████████████████████████
0.001 ┤                                                                        ████████████████████████
      └──────────────────────────────────────────────────────────────────────────────────────────────── epoch
      0                                               100                     150                     200
```

Big steps early (explore, escape bad regions fast) → small steps late (settle precisely into a good minimum). You'll usually see test accuracy **jump** right after epoch 100 and again after 150.

---

<a id="s2-6"></a>
## 2.6 The epoch loop and the batch loop: backprop in code

<a id="t5"></a>
**[T5]** · [`train_util.py` L47–L59 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L47-L59) · Explained in → [§2.6](#s2-6)
```python
    global_steps = 0
    start = time.time()

    for epoch in range(start_epoch, epochs):          # OUTER loop: 0, 1, 2, …, 199
        print('\nEpoch: %d' % epoch)
        net.train()                                    # put BatchNorm in training mode (§2.9)
        train_loss = 0                                 # per-epoch counters, reset every epoch
        correct = 0
        total = 0
        for batch_idx, (inputs, targets) in enumerate(trainloader):   # INNER loop: 391 batches
```

<a id="t6"></a>
**[T6]** · [`train_util.py` L60–L61 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L60-L61) · Explained in → [§2.6](#s2-6)
```python
            inputs, targets = inputs.to(device), targets.to(device)   # ① move batch to GPU
            optimizer.zero_grad()                                     # ② clear old gradients
```

<a id="t7"></a>
**[T7]** · [`train_util.py` L62–L66 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L62-L66) · Explained in → [§2.6](#s2-6)
```python
            outputs = net(inputs)                 # ③ FORWARD pass   → [128, 10] logits (calls VGG16_half.forward)
            loss = criterion(outputs, targets)    # ④ LOSS           → one number
            loss.backward()                       # ⑤ BACKWARD pass  → fills w.grad for every weight

            optimizer.step()                      # ⑥ UPDATE         → w ← w − lr·(…)
```

Code: [T5](#t5), [T6](#t6), [T7](#t7)

### The two nested loops

```
for epoch in range(0, 200):                       ← 200 times
│   net.train(); reset counters
│   for batch_idx, (inputs, targets) in enumerate(trainloader):   ← 391 times per epoch
│   │   ① to(device)  ② zero_grad  ③ forward  ④ loss  ⑤ backward  ⑥ step
│   │   accumulate stats, maybe print
│   scheduler.step()
│   evaluate on test set; save if best
```

- `range(start_epoch, epochs)` = `range(0, 200)` gives `0, 1, …, 199`.
- `enumerate(trainloader)` yields `(batch_idx, batch)` pairs: `batch_idx` counts 0, 1, 2, … and `batch` is the `(inputs, targets)` tuple the `DataLoader` built ([§2.4](#s2-4)). Every new `for` over `trainloader` reshuffles, so each epoch gets new batches with new random augmentations.

### The six lines are backpropagation

| Lecture concept | Code | What really happens |
|---|---|---|
| — | ① `.to(device)` | copy the batch from CPU RAM to GPU memory, where the model lives |
| reset ∂L/∂w | ② `optimizer.zero_grad()` | set every `w.grad` to zero |
| forward pass: compute activations layer by layer | ③ `outputs = net(inputs)` | runs `VGG16_half.forward` ([M5](01_model_vgg16.md#m5)); **autograd records every operation** into a graph |
| compute the loss | ④ `criterion(outputs, targets)` | softmax + cross-entropy, averaged over 128 images |
| backward pass: chain rule from the output back to every weight, ∂L/∂w | ⑤ `loss.backward()` | autograd walks the recorded graph in reverse and **stores ∂L/∂w in `w.grad`** for every parameter |
| gradient descent: w ← w − η·∂L/∂w | ⑥ `optimizer.step()` | applies the SGD + momentum + weight-decay rule from [§2.5](#s2-5) using each `w.grad` |

```mermaid
sequenceDiagram
    participant D as DataLoader
    participant N as net (VGG16_half)
    participant L as CrossEntropyLoss
    participant A as autograd
    participant O as SGD optimizer
    D->>N: inputs [128,3,32,32]
    Note over O: ② zero_grad(): all w.grad = 0
    N->>L: ③ outputs [128,10] (graph recorded)
    L->>A: ④ loss (scalar)
    A->>N: ⑤ backward(): chain rule, writes w.grad
    O->>N: ⑥ step(): w ← w − lr·v
```

> 💡 **Side question: why do we need `zero_grad()` at all?**
> PyTorch **adds** new gradients to whatever is already in `w.grad` (this is useful for some tricks, like accumulating over several small batches). If you don't clear it, batch 2's update would use batch 1's + batch 2's gradients, and so on. They pile up and training diverges.
> The order can be `zero_grad` → forward → backward → step, or forward → `zero_grad` → backward → step. Either works, as long as it happens before `backward()`.

> 💡 **Side question: where is the chain rule? I never wrote any derivative.**
> Every PyTorch operation (conv, BatchNorm, ReLU, mean, linear, log-softmax) knows its own local derivative. Because the forward pass recorded which operation fed which, `backward()` can multiply the local derivatives along the graph, from the loss back to each weight. That's exactly the chain rule from your backprop lectures, automated. This is called **automatic differentiation (autograd)**.

---

<a id="s2-7"></a>
## 2.7 Tracking training accuracy and logging

<a id="t8"></a>
**[T8]** · [`train_util.py` L67–L78 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L67-L78) · Explained in → [§2.7](#s2-7)
```python
            train_loss += loss.item()                  # .item(): GPU tensor → plain Python float
            _, predicted = outputs.max(1)              # index of the largest logit per row = predicted class
            total += targets.size(0)                   # +128 images
            correct += predicted.eq(targets).sum().item()   # how many predictions match labels
            global_steps += 1

            if global_steps % 16 == 0:                 # every 16 steps, print progress
                end = time.time()
                num_examples_per_second = 16 * batch_size / (end - start)
                print("[Step=%d]\tLoss=%.4f\tacc=%.4f\t%.1f examples/second"
                      % (global_steps, train_loss / (batch_idx + 1), (correct / total), num_examples_per_second))
                start = time.time()
```

Code: [T8](#t8)

`outputs.max(1)` takes the max along dimension 1 (the 10 classes) and returns **two** tensors: `(max_values, max_indices)`. We only need the indices, so the values go into `_`.

```
outputs (3 images shown)                           max(1) →  values   indices = predicted
[[ 2.1, -0.3, 0.5, 7.9, …],  # largest at idx 3              7.9      3  (cat)
 [ 0.2,  6.0, 1.1, 0.0, …],  # largest at idx 1              6.0      1  (car)
 [ 4.4,  0.1, 3.9, 0.7, …]]  # largest at idx 0              4.4      0  (plane)
targets = [3, 1, 2]   → predicted.eq(targets) = [True, True, False] → sum = 2 correct
```

- `train_loss / (batch_idx + 1)` = average loss over the batches so far this epoch.
- `correct / total` = running **training** accuracy this epoch. It's measured on augmented images while weights are changing, so it's only a rough guide.
- `global_steps` never resets (unlike `batch_idx`), so it counts steps across all epochs. It's only used for the "print every 16 steps" check and the speed estimate.

---

<a id="s2-8"></a>
## 2.8 `scheduler.step()`

<a id="t9"></a>
**[T9]** · [`train_util.py` L80 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L80) · Explained in → [§2.8](#s2-8)
```python
        scheduler.step()
```

Code: [T9](#t9)

Called **once per epoch**, after the batch loop (notice the indentation: it's inside the epoch loop but outside the batch loop). It increments the scheduler's epoch counter, and when the counter hits 100 or 150 it multiplies the optimizer's `lr` by 0.1 ([§2.5](#s2-5)). Don't confuse it with `optimizer.step()`, which runs every batch and updates weights.

---

<a id="s2-9"></a>
## 2.9 The evaluation phase: `net.eval()` and `torch.no_grad()`

<a id="t10"></a>
**[T10]** · [`train_util.py` L85–L101 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L85-L101) · Explained in → [§2.9](#s2-9)
```python
        net.eval()
        test_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(testloader):   # 100 batches of 100
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = net(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        num_val_steps = len(testloader)
        val_acc = correct / total
        print("Test Loss=%.4f, Test acc=%.4f" % (test_loss / (num_val_steps), val_acc))
```

Code: [T10](#t10)

At the end of **every epoch** the model is measured on the 10,000 test images. Compared with the training loop there is **no `zero_grad`, no `backward`, no `step`**: we only measure, never learn.

**`net.train()` vs `net.eval()`** switch the behaviour of BatchNorm (and Dropout, which this model doesn't have):

| | `net.train()` | `net.eval()` |
|---|---|---|
| BatchNorm normalises with | the **current batch's** mean/var | the **running averages** stored during training |
| BatchNorm running stats | updated every batch | frozen |
| Why | needed to learn | a prediction for one image shouldn't depend on the other images in its batch; deterministic results |

Forgetting `net.eval()` before testing is a classic bug: accuracy is lower and changes from run to run. Forgetting `net.train()` before training freezes BatchNorm statistics. That's why it's called at the top of every epoch, since the previous epoch ended in eval mode.

**`with torch.no_grad():`** tells autograd **not** to record the graph. That saves memory and time, since no backward pass will happen.

`val_acc = correct / total` is the number printed as e.g. `Test acc=0.9190`.

---

<a id="s2-10"></a>
## 2.10 Saving the best checkpoint

<a id="t11"></a>
**[T11]** · [`train_util.py` L103–L106 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L103-L106) · Explained in → [§2.10](#s2-10)
```python
        if val_acc > best_acc:
            best_acc = val_acc
            print("Saving...")
            torch.save(net.state_dict(), "net_before_pruning.pt")
```

Code: [T11](#t11)

- `net.state_dict()` is an ordered dict `{name: tensor}` of all weights, biases and BatchNorm running stats, e.g. `features.0.conv.weight`, `features.1.running_mean`, `classifer.6.linear.bias`. Masks are **not** included (they're plain NumPy attributes, see [§1.9](01_model_vgg16.md#s1-9)).
- `torch.save` writes it to the **current working directory**. Loading later: `net = VGG16_half(); net.load_state_dict(torch.load(path))`. The class must have the same layer structure and names.
- It only saves when the epoch beats the best so far, so the file holds the **best** epoch.

> ⚠️ **Two things to know:**
> 1. The notebook *also* does `torch.save(net.state_dict(), <Drive>/net_before_pruning.pt)` **after** `train` returns. That saves the **last** epoch (not necessarily the best) to Google Drive. Your submitted checkpoint is the Drive one.
> 2. Choosing the "best epoch" by test accuracy technically uses the test set for a decision. Strictly, you'd hold out a validation split from the training data. It's common practice in course labs, but worth knowing.

---

<a id="s2-11"></a>
## 2.11 `finetune_after_prune`: training with masks

After pruning, the zeroed weights are recorded in each layer's `mask` (1 = keep, 0 = pruned). Accuracy drops, so we **retrain** to let the surviving weights compensate. But a normal training step would give the zero weights a non-zero gradient and bring them back, undoing the pruning.

<a id="t12"></a>
**[T12]** · [`train_util.py` L110–L137 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L110-L137) · Explained in → [§2.11](#s2-11)
```python
def finetune_after_prune(net, epochs=100, batch_size=128, lr=0.01, reg=5e-4):
    # ... same transforms, datasets, DataLoaders as train() ...
    net = net.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=reg, nesterov=False)
    # (no scheduler: constant learning rate)
```

<a id="t13"></a>
**[T13]** · [`train_util.py` L151–L179 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L151-L179) · Explained in → [§2.11](#s2-11)
```python
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()                                  # gradients exist for ALL weights, incl. pruned ones

            for module in net.modules():                     # visit every layer in the network
                # For Convolutional layers
                if hasattr(module, 'conv') and hasattr(module, 'mask'):      # → a PrunedConv
                    mask_tensor = torch.from_numpy(module.mask).to(device).float()
                    if module.conv.weight.grad is not None:
                        module.conv.weight.grad.mul_(mask_tensor)            # grad = grad × mask
                # For Linear (Fully Connected) layers
                elif hasattr(module, 'linear') and hasattr(module, 'mask'):  # → a PruneLinear
                    mask_tensor = torch.from_numpy(module.mask).to(device).float()
                    if module.linear.weight.grad is not None:
                        module.linear.weight.grad.mul_(mask_tensor)

            optimizer.step()                                 # pruned weights get 0 update
```

Code: [T12](#t12), [T13](#t13)

![gradient masking](figures/grad_mask.svg)

**It's the same six-step loop as [§2.6](#s2-6), with one extra step between `backward()` and `step()`:**

```
② zero_grad → ③ forward → ④ loss → ⑤ backward → ⑤½ grad ×= mask → ⑥ step
```

Walking through the inner `for module in net.modules()` loop:
- `net.modules()` yields every module in the tree: `VGG16_half`, `features`, each `PrunedConv`, its inner `Conv2d`, each `BatchNorm`, `ReLU`, …
- `hasattr(module, 'conv') and hasattr(module, 'mask')` is true only for `PrunedConv` objects (they have both a `.conv` and a `.mask`). Same idea with `'linear'` for `PruneLinear`. This is "duck typing"; `isinstance(module, PrunedConv)` would be the cleaner equivalent.
- `torch.from_numpy(module.mask).to(device).float()`: the mask is a NumPy array of float64, so it's converted to a float32 GPU tensor of the same shape as the weight.
- `.grad.mul_(mask_tensor)`: element-wise multiply **in place** (the trailing `_` means in-place in PyTorch). Gradient entries where mask = 0 become 0.

**Why this keeps pruned weights at exactly 0** (with SGD + momentum + weight decay from [§2.5](#s2-5)):
```
pruned weight: w = 0, masked grad g = 0
g ← g + reg·w = 0 + reg·0 = 0
v ← 0.9·v + 0 = 0        (v starts at 0: a fresh optimizer is created every call)
w ← 0 − lr·0 = 0  ✔
```

**Differences from `train()`:**

| | `train` | `finetune_after_prune` |
|---|---|---|
| starts from | random weights | an already-trained, pruned model |
| learning rate | 0.1 with step decay | small constant (**0.001** in the notebook) |
| weight decay | 5e-4 | 5e-5 in the notebook |
| epochs | 200 | 15 per pruning stage |
| gradient masking | no | **yes** |
| saves to | `net_before_pruning.pt` | `net_after_pruning.pt` |

The small learning rate matters: the model is already good, and we only want to nudge the survivors. A large lr would wreck what it learned.

**Iterative pruning in the notebook** calls this four times:

```mermaid
flowchart LR
    B["baseline<br/>91.9%"] --> P1["prune 40%"] --> F1["fine-tune 15 ep"] --> P2["prune 60%"] --> F2["fine-tune 15 ep"] --> P3["prune 75%"] --> F3["fine-tune 15 ep"] --> P4["prune 85%"] --> F4["fine-tune 15 ep"] --> R["85% sparse<br/>90.81%"]
```

> ⚠️ **Re-implementation notes:**
> - The mask is rebuilt from NumPy and copied to the GPU **every step for every layer** (391 × 16 times per epoch). It works but is slow. Better: store the mask once as a GPU buffer (`register_buffer`).
> - A belt-and-braces version also does `weight.data.mul_(mask)` right after `optimizer.step()`. That protects against optimizers (like Adam) or settings where a zero gradient doesn't guarantee a zero update.

---

<a id="s2-12"></a>
## 2.12 `test()`

<a id="t14"></a>
**[T14]** · [`train_util.py` L218–L248 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/train_util.py#L218-L248) · Explained in → [§2.12](#s2-12)
```python
def test(net):
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    criterion = nn.CrossEntropyLoss()

    net.eval()
    test_loss = 0; correct = 0; total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    num_val_steps = len(testloader)
    val_acc = correct / total
    print("Test Loss=%.4f, Test accuracy=%.4f" % (test_loss / (num_val_steps), val_acc))
```

Code: [T14](#t14)

A standalone copy of the evaluation phase from [§2.9](#s2-9): build the test loader, `eval()`, `no_grad()`, loop over the 100 test batches, count correct predictions. The notebook calls it after every compression step to see the effect. `classes` is defined but unused (handy if you want to print class names).

> ⚠️ `test()` **prints** the accuracy but doesn't **return** it. That's why the notebook's s-sweep and bit-sweep cells had you copy accuracies by hand. In your rewrite, add `return val_acc`.

---

<a id="s2-13"></a>
## 2.13 How the notebook calls `train_util.py`

Cell 3 imports all three functions: `from train_util import train, finetune_after_prune, test` ([N3](00_notebook_map.md#n3)).

| Function | Called in | With | Result |
|---|---|---|---|
| `train` | [Cell 5 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L128-L138) | `epochs=200, batch_size=128, lr=0.1, reg=5e-4` | 91.90% baseline |
| `finetune_after_prune` | [Cell 20 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L916-L949), once per pruning stage | `epochs=15, batch_size=128, lr=0.001, reg=5e-5` | 90.81% at 85% sparsity |
| `test` | Cells [6](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L178-L195), [10](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L341-L352), [12](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L653-L666), [17](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L861-L881), [20](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L916-L949), [21](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1085-L1111), [23](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1172-L1203), [24](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1323-L1357), [25](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1406-L1443), [27](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L1550-L1604) | the model at that stage | every accuracy in the report |

<a id="t15"></a>
**[T15]** · [`Deepcompression.ipynb` Cell 5 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L128-L138) · Explained in → [§2.13](#s2-13)
```python
net = VGG16_half(); net = net.to(device)
train(net, epochs=200, batch_size=128, lr=0.1, reg=5e-4)          # → T1…T11; also writes ./net_before_pruning.pt (best epoch)
torch.save(net.state_dict(), os.path.join(checkpoint_dir, "net_before_pruning.pt"))   # Drive copy = LAST epoch
```

<a id="t16"></a>
**[T16]** · [`Deepcompression.ipynb` Cell 20 ↗](https://github.com/MaharshiOzaOG/cnn-model-optimization/blob/e7cdfa54727d1efd045efd02109b87eefca6c6d3/Deepcompression.ipynb?plain=1#L916-L949) · Explained in → [§2.13](#s2-13)
```python
for q in [40.0, 60.0, 75.0, 85.0]:
    prune(net, method='percentage', q=q, s=0.0)                               # sets module.mask (Section 3)
    finetune_after_prune(net, epochs=15, batch_size=128, lr=0.001, reg=5e-5)  # → T12, T13 read module.mask
    test(net)                                                                 # → T14
```

Code: [T15](#t15), [T16](#t16)

```mermaid
flowchart TD
    C5["Cell 5"] -->|"train(net, 200 ep, lr 0.1)"| TR["train()"]
    TR -->|"writes"| F1[("net_before_pruning.pt")]
    C20["Cell 20 loop ×4"] -->|"prune(net, q)"| PR["prune.py → mask"]
    PR --> FT["finetune_after_prune(net, 15 ep, lr 0.001)"]
    FT -->|"reads module.mask"| PR
    FT -->|"writes"| F2[("net_after_pruning.pt")]
    C6["Cells 6, 10, 12, 17, 20, 21, 23–27"] -->|"test(net)"| TE["test()"]
```

What to notice about how the notebook uses these functions:
- **Same `net` object.** `train` and `finetune_after_prune` change the weights of the `net` passed in and return nothing ([§2.2](#s2-2)). After the call, the notebook's `net` is the trained or fine-tuned model.
- **Two copies of every checkpoint.** The functions save the **best** epoch to the working directory (`/content/` on Colab, lost at disconnect). The notebook then saves the **current** (last-epoch) weights to Drive. The Drive file is the one submitted and in `ckpts/`.
- **In Cell 20, each of the four `finetune_after_prune` calls overwrites `./net_after_pruning.pt`** and creates a new SGD optimizer (fresh momentum, constant lr 0.001). The `net` carries over from stage to stage. Only the masks change.
- **`test` only prints.** That's why the s-sweep (Cell 12) and bit-sweep (Cell 24) accuracies were copied by hand into Cell 14's plot lists ([§2.12](#s2-12)).

---

<a id="s2-14"></a>
## 2.14 Re-implementation checklist

Write `my_train.py` from scratch:

- [ ] Train and test transforms; the test transform has **no** random ops but the **same** Normalize.
- [ ] CIFAR-10 datasets and DataLoaders (`shuffle=True` only for train; `num_workers` 2–4 locally).
- [ ] `CrossEntropyLoss`, `SGD(momentum=0.9, weight_decay=5e-4)`, `MultiStepLR` at 50% / 75%.
- [ ] Epoch loop → `net.train()` → batch loop with the six steps in the right order.
- [ ] `scheduler.step()` once per epoch, outside the batch loop.
- [ ] Eval phase with `net.eval()` + `torch.no_grad()`; `test()` **returns** accuracy.
- [ ] Save `state_dict()` when accuracy improves.
- [ ] `finetune_after_prune`: identical loop + `grad *= mask` between `backward()` and `step()`.
- [ ] Sanity test: train for 2 epochs on GPU. Accuracy should pass ~60–70%, and the loss should fall from ~2.3 (random guessing = −log 0.1).
- [ ] Sanity test for masking: prune, fine-tune for 1 epoch, run `summary(net)`. Sparsity must be **unchanged**.

---

<a id="s2-15"></a>
## 2.15 The math with numbers: one training step, by hand

[§2.6](#s2-6) showed the six lines of the batch loop. Here's what they compute, with numbers.

### (a) Softmax + cross-entropy: from logits to a loss

`outputs = net(inputs)` gives 10 **logits** $`z`$ per image. `CrossEntropyLoss` turns them into probabilities and a loss:

```math
p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}, \qquad L = -\log p_y \quad (y = \text{true class})
```

![softmax and gradient](figures/t_softmax_ce.png)

For this "cat" image: $`\sum_k e^{z_k} = 40.87`$, so $`p_{\text{cat}} = e^{3.1}/40.87 = 22.20/40.87 = 0.543`$ and $`L = -\log 0.543 = 0.61`$. A perfect prediction ($`p_y = 1`$) would give $`L = 0`$. Random guessing ($`p_y = 0.1`$) gives $`L = 2.30`$, which is where training starts.

### (b) The gradient of the loss is just "p − y"

Write $`L = -z_y + \log\sum_k e^{z_k}`$ and differentiate with respect to each logit:

```math
\frac{\partial L}{\partial z_j} = -[j = y] + \frac{e^{z_j}}{\sum_k e^{z_k}} = p_j - y_j
\qquad (y_j = 1 \text{ for the true class, else } 0)
```

Panel ③ above: cat gets $`0.543 - 1 = -0.457`$ (push the logit **up**), dog gets $`+0.181`$ (push it **down**), and so on. The wronger the prediction, the bigger the push.

### (c) One complete SGD step on a tiny classifier

A linear classifier with 3 classes and 2 inputs. This is exactly what fc3 does, just with 10 classes and 256 inputs.

```math
\mathbf x = \begin{bmatrix}1\\2\end{bmatrix},\quad
W = \begin{bmatrix}0.5 & -0.2\\ 0.1 & 0.3\\ -0.3 & 0.2\end{bmatrix},\quad y = \text{class }1
```

| step | code ([§2.6](#s2-6)) | math | numbers |
|---|---|---|---|
| ② forward | `outputs = net(inputs)` | $`z = W\mathbf x`$ | $`z = [0.1,\ 0.7,\ 0.1]`$ |
| ③ loss | `criterion(outputs, targets)` | $`p = \text{softmax}(z)`$, $`L = -\log p_1`$ | $`p = [0.262,\ 0.477,\ 0.262]`$, $`L = 0.741`$ |
| ④ backward | `loss.backward()` | $`\partial L/\partial z = p - y`$ | $`[0.262,\ -0.523,\ 0.262]`$ |
| | (fills `W.grad`) | $`\partial L/\partial W = (p - y)\,\mathbf x^{\top}`$ | $`\begin{bmatrix}0.262 & 0.523\\ -0.523 & -1.047\\ 0.262 & 0.523\end{bmatrix}`$ |
| ⑤ update | `optimizer.step()` | $`W \leftarrow W - \eta\,\partial L/\partial W`$, η = 0.1 | $`W = \begin{bmatrix}0.474 & -0.252\\ 0.152 & 0.405\\ -0.326 & 0.148\end{bmatrix}`$ |
| check | forward again | | $`z = [-0.031,\ 0.962,\ -0.031]`$, $`p_1 = 0.574`$, **L = 0.555** (was 0.741) ✓ |

```python
import numpy as np
x = np.array([1., 2.]); W = np.array([[.5, -.2], [.1, .3], [-.3, .2]]); y = 1
z = W @ x; p = np.exp(z) / np.exp(z).sum(); L = -np.log(p[y])
g = p.copy(); g[y] -= 1                    # dL/dz = p - y
dW = np.outer(g, x)                        # dL/dW = (p - y) x^T   ← what loss.backward() puts in .grad
W = W - 0.1 * dW                           # ← what optimizer.step() does (without momentum/decay)
```

**In the real network** the backward pass doesn't stop at fc3. The chain rule hands $`\partial L/\partial \mathbf x = W^{\top}(p - y)`$ back to the layer before. Each layer does the same: it multiplies by its own local derivative and passes the result on. ReLU passes the gradient where its input was > 0 and blocks it (0) elsewhere. With a batch of 128, `CrossEntropyLoss` averages the loss, so `.grad` is the **average** of the 128 per-image gradients.

### (d) What `optimizer.step()` really does: momentum + weight decay

`SGD(lr=η, momentum=μ, weight_decay=λ)` applies, for every parameter $`w`$:

```math
g \leftarrow \nabla_w L + \lambda w, \qquad v \leftarrow \mu v + g, \qquad w \leftarrow w - \eta\, v
```

**Momentum in numbers.** If the gradient stayed constant at $`g = 1`$, with μ = 0.9 the velocity would grow as

| step | 1 | 2 | 3 | 5 | 10 | 20 | 30 | ∞ |
|---|---|---|---|---|---|---|---|---|
| v | 1 | 1.9 | 2.71 | 4.10 | 6.51 | 8.78 | 9.58 | $`\frac{1}{1-\mu} = 10`$ |

So in a direction where the gradient is consistent, momentum moves **up to 10× faster**. Where it flips sign every step (zig-zag), the terms cancel.

![momentum](figures/t_momentum.png)

*30 steps on a long, narrow bowl. Plain SGD zig-zags across the narrow direction and ends 0.48 from the minimum. Momentum damps the zig-zag and ends 0.11 away.*

**Weight decay in numbers.** Suppose nothing in the loss cares about some weight ($`\nabla_w L = 0`$). Then each step shrinks it by a factor $`(1 - \eta\lambda)`$, and momentum multiplies the effect by $`1/(1-\mu)`$:

```math
w_t \approx w_0\, e^{-\frac{\eta\lambda}{1-\mu} t}
= w_0\, e^{-\frac{0.1 \times 0.0005}{0.1} \times 39{,}100}
= w_0 \times 3 \times 10^{-9}
```

using 39,100 steps = 100 epochs × 391 batches at lr 0.1. Any weight the loss doesn't defend is **driven to zero** in the first half of training. That's the mechanism behind the dead channels in [§1.13 (d)](01_model_vgg16.md#s1-13), and it's part of why so much can be pruned later.

### (e) The learning-rate schedule

![lr schedule](figures/t_lr_schedule.png)

`MultiStepLR(milestones=[100, 150], gamma=0.1)` for Cell 5's `train(epochs=200, lr=0.1)`. Big steps first (explore), then 10× and 100× smaller steps (settle into a minimum). `finetune_after_prune` makes a fresh optimizer with `lr=0.001` for 15 epochs ([§2.11](#s2-11)), which is the small-step regime from the start. It only needs to *adjust* the surviving weights, not learn from scratch.

### (f) Why the deep layers end up with tiny weights

Weight standard deviation per layer: at initialisation (`normal_(0, sqrt(2/(n+m)))` in `pruned_layers.py`) vs after 200 epochs (`ckpts/net_before_pruning.pt`):

| layer | c1 | c4 | c8 | c10 | c12 | c13 | fc1 | fc2 | fc3 |
|---|---|---|---|---|---|---|---|---|---|
| followed by BatchNorm? | yes | yes | yes | yes | yes | yes | yes | yes | **no** |
| σ at init | 0.080 | 0.042 | 0.024 | 0.021 | 0.021 | 0.021 | 0.063 | 0.063 | 0.087 |
| σ trained | 0.152 | 0.042 | 0.015 | 0.0045 | **0.0016** | **0.0019** | 0.0068 | 0.0083 | **0.117** |

Every layer **followed by BatchNorm** can be scaled down without changing the network's output, because BN divides the scale back out: $`\text{BN}(a\cdot W\mathbf x) = \text{BN}(W\mathbf x)`$ for $`a > 0`$. So the loss gives no reason to keep those weights large, and weight decay (d) steadily shrinks them. That's how c12 got to σ = 0.0016, 13× below its init. **fc3 has no BN after it**: its scale directly sets the logits, so the loss defends it, and its σ grew. (c1 grew too. It's the first layer, with only 27 inputs per output, and its gradients are large enough to outweigh the decay.)

**Why this matters later:** pruning thresholds, centroids and Huffman codes all depend on these scales. c12's 16 centroids are within ±0.057, and its two most common centroids, ±0.0017, are what give it the best Huffman saving ([§5.5](05_huffman_coding.md#s5-5)).

---

[⬅ Section 1: Model](01_model_vgg16.md) · [Index](README.md) · [Notebook map](00_notebook_map.md) · [Next: Pruning ➡](03_pruning.md)
