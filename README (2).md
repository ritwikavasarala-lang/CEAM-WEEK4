# Traffic Sign Classifier (PyTorch CNN on GTSRB)

A convolutional neural network, built from scratch in PyTorch, that recognizes **43 classes of German traffic signs** from the [GTSRB](https://benchmark.ini.rub.de/) dataset.

> **Test accuracy: 97.62%** on the official 12,630-image test set (never used for training or model selection).

![Training and validation curves](assets/loss_curves.png)

---

## Results

| Metric | Value |
|---|---|
| Test accuracy | **97.62%** (12,630 unseen images) |
| Test loss | 0.5272 |
| Best validation accuracy | 99.92% (epoch 6) |
| Parameters | 293,003 |
| Training time | 10 epochs on CPU |

### Training log

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 1 | 2.3632 | 0.3865 | 1.3877 | 0.7271 |
| 2 | 0.9096 | 0.8737 | 0.5997 | 0.9688 |
| 3 | 0.5968 | 0.9726 | 0.4960 | 0.9917 |
| 4 | 0.5310 | 0.9874 | 0.4939 | 0.9876 |
| 5 | 0.4965 | 0.9932 | 0.4578 | 0.9955 |
| 6 | 0.4759 | 0.9966 | 0.4279 | **0.9992** |
| 7 | 0.4652 | 0.9967 | 0.4342 | 0.9977 |
| 8 | 0.4585 | 0.9971 | 0.4318 | 0.9959 |
| 9 | 0.4480 | 0.9985 | 0.4186 | 0.9981 |
| 10 | 0.4448 | 0.9983 | 0.4254 | 0.9966 |

The checkpoint with the best validation accuracy (epoch 6) is the one evaluated on the test set.

### Reading the curves

- **Both losses fall together and stay close**, so the model is learning general patterns rather than memorizing the training images.
- **Loss plateaus around 0.43 even at ~99.8% accuracy.** This is expected: the loss uses label smoothing (0.05), which sets a floor under cross-entropy because the model is never rewarded for 100% confidence.
- **Validation accuracy (~99.7%) is higher than test accuracy (97.62%).** GTSRB training images come as sequences of ~30 frames of the same physical sign. A random split places near-duplicate frames in both train and validation, making validation optimistic. The test set contains different, unseen signs, so **97.62% is the honest estimate**.

---

## Dataset

- **GTSRB** (German Traffic Sign Recognition Benchmark), loaded through `torchvision.datasets.GTSRB`
- 43 sign classes (speed limits, stop, yield, warnings, and so on)
- Split used:

| Split | Images | Source |
|---|---|---|
| Train | 23,976 | 90% of the training set (augmented) |
| Validation | 2,664 | 10% of the training set (no augmentation) |
| Test | 12,630 | Official GTSRB test set |

Notes:
- Images vary in size and are resized to **32×32**.
- Pixel values are normalized to [-1, 1].
- The test set is used **only once**, at the end, as the benchmark authors recommend.

---

## Method

### Data pipeline
- **Training augmentation:** random rotation (±10°) and brightness/contrast jitter.
- **No horizontal flip**, because it would turn "turn left" signs into "turn right" signs and corrupt the labels.
- **Validation/test:** resize and normalize only.
- The training folder is loaded twice with different transforms so the validation subset stays un-augmented. A fixed-seed shuffled index list guarantees the two subsets never overlap.

### Model architecture (`TrafficNet`)

A small VGG-style CNN with three convolutional blocks.

```
Input 3×32×32
  → conv_block(3→32)     → 32×16×16
  → conv_block(32→64)    → 64×8×8
  → conv_block(64→128)   → 128×4×4
  → AdaptiveAvgPool2d(1) → 128
  → Dropout(0.3)
  → Linear(128→43)       → 43 logits
```

Each `conv_block` is: `Conv3×3 → BatchNorm → ReLU → Conv3×3 → BatchNorm → ReLU → MaxPool2×2`.

### Training setup

| Component | Choice |
|---|---|
| Loss | `CrossEntropyLoss` with label smoothing 0.05 |
| Optimizer | AdamW (lr = 1e-3, weight decay = 1e-4) |
| Batch size | 128 |
| Epochs | 10 |
| Seed | 42 |
| Checkpointing | Best validation accuracy |

---

## Project structure

```
.
├── train.py            # model, training loop, evaluation, plotting
├── requirements.txt
├── README.md
├── assets/
│   └── loss_curves.png # train/val loss and accuracy curves
├── .gitignore
├── data/               # downloaded automatically (not committed)
└── best_model.pt       # best checkpoint (not committed)
```

---

## How to run

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

**2. Create and activate a virtual environment**

Windows (PowerShell):
```powershell
python -m venv venv
venv\Scripts\activate
```
macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Train and evaluate**
```bash
python train.py
```

The first run downloads GTSRB automatically (a few hundred MB). The script prints per-epoch metrics, reports test accuracy, and saves `assets/loss_curves.png` and `best_model.pt`.

A GPU is used automatically if available. On CPU, training takes a while; lower `EPOCHS` in `train.py` for a quick test.

### `requirements.txt`
```
torch
torchvision
matplotlib
scipy
```

---

## Key concepts demonstrated

- **Tensors:** images as `N×C×H×W` float tensors, labels as integer tensors
- **Datasets and DataLoaders:** custom transforms, subset splitting, batching, shuffling
- **CNN design:** convolution, BatchNorm, ReLU, pooling, dropout, global average pooling
- **Loss functions:** cross-entropy on raw logits, label smoothing
- **Training loop:** forward pass, `backward()`, optimizer step, `train()`/`eval()` modes, checkpointing
- **Honest evaluation:** held-out test set used once; discussion of why validation overestimates

---

## Possible improvements

- Larger input size (48×48) for small, blurry signs
- Learning-rate scheduler (OneCycleLR or cosine) for smoother convergence
- Stronger augmentation (random affine: translation and scale)
- Group-aware validation split by physical sign, to match test conditions
- Confusion matrix, per-class precision/recall/F1, and misclassified-image analysis
- Grad-CAM visualizations of where the model looks

---

## Acknowledgements

- Dataset: J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, *The German Traffic Sign Recognition Benchmark*, IJCNN 2011.
- Built with [PyTorch](https://pytorch.org/) and [torchvision](https://pytorch.org/vision/).
