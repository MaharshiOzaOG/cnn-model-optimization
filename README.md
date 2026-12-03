# cnn-model-optimization

Deep Compression on VGG-16_half / CIFAR-10: magnitude pruning → K-means weight sharing (quantization) → Huffman coding.
Original Lab 2 code, trained checkpoints and report, plus a study guide for relearning and re-implementing it.

## Results (from the submitted run)
| Stage | Test accuracy | Notes |
|---|---|---|
| Baseline (full precision) | **91.90%** | 200 epochs, SGD lr=0.1, wd=5e-4 |
| Iterative pruning + fine-tune | **90.81%** | schedule 40→60→75→85% per layer, 15 epochs each |
| 4-bit K-means quantization | **90.06%** | 5-bit gave 90.49%, 3-bit/2-bit collapse |
| Huffman coding | 90.06% (lossless) | avg 3.35 bits/weight instead of 4 |

Compression: `(571,759 / 3,811,680) × (4/32) × (3.3494/4) = 0.0157` → **≈63.7×** (target was 40× at ≥89.5%).

## Repo layout
| File | What it does |
|---|---|
| `vgg16.py` | `VGG16` and `VGG16_half` (13 conv + 3 FC, built from prunable layers) |
| `pruned_layers.py` | `PrunedConv` / `PruneLinear`: hold a `mask`, `prune_by_percentage(q)`, `prune_by_std(s)` |
| `prune.py` | Applies the chosen pruning method to every prunable layer |
| `train_util.py` | `train` (baseline), `finetune_after_prune` (gradients × mask), `test` |
| `quantize.py` | Per-layer K-means on non-zero weights, replaces weights with centroids, returns codebook |
| `huffman_coding.py` | Builds per-layer Huffman tree over centroid frequencies, average bits |
| `summary.py` | Per-layer parameter / sparsity table |
| `Deepcompression.ipynb` | The full pipeline, with outputs (originally run on Google Colab) |
| `ckpts/` | The 6 graded checkpoints + metadata |
| `mmoza_project_2_report.pdf` | My report |
| `course_material/CSC591-791_Lab2_assignment.pdf` | Professor's Lab 2 handout (assignments 1–6, grading, compression formula) |

📚 **Step-by-step study notes (with diagrams and links into the code): [docs/](docs/README.md)**

See **[LEARNING_GUIDE.md](LEARNING_GUIDE.md)** for concepts, a code walkthrough, and how to run it.
