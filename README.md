# GNR 638 — Deep Learning From Scratch

A custom deep learning framework built entirely from scratch (no PyTorch/TensorFlow/NumPy) for image classification. Implements a CNN with forward and backward passes, SGD optimizer with momentum, and a multi-threaded C++ backend for accelerated computation.

## Features

- **Custom Tensor** with reverse-mode automatic differentiation
- **CNN layers**: Conv2d, MaxPool2d, Linear, ReLU, Dropout, Flatten
- **Cross-entropy loss** with numerically stable softmax
- **SGD optimizer** with momentum and weight decay
- **Multi-threaded C++ backend** (std::thread) for all heavy operations
- **Learning rate scheduling** (step decay)
- **Data augmentation** (horizontal flip, brightness jitter)

---

## Prerequisites

- **Python 3.10+**
- **C++17 compiler** (`clang++` on macOS, `g++` on Linux)
- **OpenCV** (`opencv-python`) — only external library used

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd gnr638_dl_from_scratch
```

### 2. Create and Activate Virtual Environment

```bash
# Create venv
python3 -m venv .venv

# Activate (macOS/Linux)
source .venv/bin/activate

# Activate (Windows)
# .venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs `opencv-python` (the only external dependency).

### 4. Build the C++ Backend

The C++ backend accelerates all heavy tensor operations using multi-threading.

```bash
bash build_backend.sh
```

You should see:
```
✅ Built: /path/to/mydl/conv_backend.dylib   (macOS)
✅ Built: /path/to/mydl/conv_backend.so       (Linux)
```

> **Note**: On macOS, `clang++` is used. On Linux, `g++` is used. Both require C++17 support.

### 5. Verify the Build

Run the smoke test to verify everything works:

```bash
python3 smoke_test.py
```

Expected output:
```
ok: loss= 1.6094... logits_shape= (2, 5) w_grad_norm= 0.0
```

Run the full test suite:

```bash
python3 test_ops.py
```

Expected output:
```
ALL TESTS PASSED ✅
```

Run the benchmark:

```bash
python3 bench_backend.py
```

---

## Dataset Setup

Place your datasets in any directory. The expected folder structure is:

```
data_dir/
├── class_1/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── class_2/
│   ├── img001.jpg
│   └── ...
└── ...
```

Each subfolder name is a class label. Images can be `.jpg`, `.jpeg`, or `.png`.

---

## Training

### Dataset 1 (10 classes)

```bash
python3 train.py --data_dir ~/Downloads/data_1 --config configs/default.json --out_dir runs/data1
```

### Dataset 2 (100 classes)

```bash
python3 train.py --data_dir ~/Downloads/data_2 --config configs/data2.json --out_dir runs/data2
```

### Training Output

The training script will:
1. Load and preprocess the dataset
2. Build the CNN model from the config
3. Train for the specified number of epochs
4. Save the best checkpoint (by validation accuracy) to `<out_dir>/best.pkl`
5. Print per-epoch metrics: `train_loss`, `train_acc`, `val_loss`, `val_acc`, `epoch_time_s`

---

## Evaluation

After training, evaluate the model on test data:

### Dataset 1

```bash
python3 eval.py --data_dir ~/Downloads/data_1 --weights runs/data1/best.pkl
```

### Dataset 2

```bash
python3 eval.py --data_dir ~/Downloads/data_2 --weights runs/data2/best.pkl
```

The evaluation script prints: `loss`, `accuracy`, `eval_time_s`, `params`, `MACs`, `FLOPs`.

---

## Configuration

Configs are JSON files in `configs/`. Key parameters:

| Parameter | Description | Default |
|---|---|---|
| `batch_size` | Batch size for training | 32 |
| `epochs` | Number of training epochs | 15 |
| `optimizer.lr` | Learning rate | 0.01 |
| `optimizer.momentum` | SGD momentum | 0.9 |
| `optimizer.weight_decay` | L2 regularization | 0.0 |
| `augment` | Enable data augmentation | false |
| `lr_decay_every` | Decay LR every N epochs (0=off) | 0 |
| `lr_decay_factor` | Multiply LR by this factor | 0.5 |
| `model.layers` | List of layer definitions | see config |

### Supported Layer Types

| Type | Parameters |
|---|---|
| `conv2d` | `in_ch`, `out_ch`, `k`, `stride`, `padding` |
| `relu` | — |
| `maxpool2d` | `k`, `stride` |
| `flatten` | — |
| `linear` | `in_features`, `out_features` (use `"auto"` for auto-detect) |
| `dropout` | `p` (drop probability, default 0.5) |

---

## Project Structure

```
.
├── README.md                  # This file
├── requirements.txt           # Python dependencies (opencv-python)
├── build_backend.sh           # Script to compile C++ backend
├── train.py                   # Training script
├── eval.py                    # Evaluation script
├── data.py                    # Dataset loading and preprocessing
├── smoke_test.py              # Quick sanity check
├── test_ops.py                # Numerical correctness tests
├── bench_backend.py           # Benchmark script
├── configs/
│   ├── default.json           # Config for data_1 (10 classes)
│   └── data2.json             # Config for data_2 (100 classes)
├── mydl/                      # The DL framework
│   ├── __init__.py
│   ├── tensor.py              # Tensor + autograd engine
│   ├── nn.py                  # Neural network layers
│   ├── optim.py               # SGD optimizer
│   ├── utils.py               # Utilities (seeding, accuracy, etc.)
│   ├── backend.py             # C++ backend loader (ctypes)
│   └── cpp/
│       └── conv_backend.cpp   # Multi-threaded C++ implementations
└── GNR_638_Assignment_1.pdf   # Assignment specification
```

---

## Constraints

- **Training**: Must complete within **3 hours** per dataset
- **Evaluation**: Must complete within **1 hour** per dataset
- **No external DL libraries** (PyTorch, TensorFlow, NumPy are prohibited)
- **OpenCV** is allowed for image loading/preprocessing only
