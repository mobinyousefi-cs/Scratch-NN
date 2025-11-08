# Scratch NN – Build Your Own Neural Net from Scratch

A minimal, educational neural network library implemented **from scratch** using only **NumPy**.

The goal of this project is to help you deeply understand:

- How forward propagation works in fully-connected neural networks
- How to implement activation functions and their derivatives
- How to compute gradients with backpropagation
- How to implement optimization algorithms (SGD with momentum)
- How to train and evaluate simple models on toy datasets (e.g., XOR)

This repository is intentionally **small**, **clean**, and **well-structured**, so you can read every line and understand what is happening.

---

## Project Structure

```text
scratch-nn/
├─ pyproject.toml
├─ README.md
├─ LICENSE
├─ .gitignore
├─ .editorconfig
├─ src/
│  └─ scratch_nn/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ utils.py
│     ├─ dataset.py
│     ├─ layers.py
│     ├─ activations.py
│     ├─ losses.py
│     ├─ optimizers.py
│     ├─ metrics.py
│     ├─ network.py
│     ├─ trainer.py
│     └─ cli.py
└─ tests/
   ├─ test_layers.py
   └─ test_network_xor.py
```

- `layers.py` – Core building blocks like `Dense` layers
- `activations.py` – Activation functions as differentiable layers
- `losses.py` – Loss functions and their gradients
- `optimizers.py` – Simple SGD optimizer with momentum
- `network.py` – `NeuralNetwork` class orchestrating layers, training loop, etc.
- `trainer.py` – High-level helpers and a ready-to-run XOR demo
- `cli.py` – Command-line interface

---

## Installation

Clone the repository:

```bash
git clone https://github.com/mobinyousefi-cs/scratch-nn.git
cd scratch-nn
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate   # on Linux/Mac
# .venv\Scripts\activate    # on Windows
```

Install the project in editable mode with dev dependencies:

```bash
pip install -e ".[dev]"
```

---

## Quickstart – XOR Demo

Train a tiny neural network on the classic XOR problem:

```bash
python -m scratch_nn.cli xor-demo
```

You should see the loss getting smaller and the final predictions close to:

| x1 | x2 | target | predicted |
|----|----|--------|-----------|
| 0  | 0  | 0      | ~0        |
| 0  | 1  | 1      | ~1        |
| 1  | 0  | 1      | ~1        |
| 1  | 1  | 0      | ~0        |

---

## Usage as a Library

You can also import and use the components directly:

```python
import numpy as np
from scratch_nn import (
    Dense,
    Sigmoid,
    Tanh,
    NeuralNetwork,
    BinaryCrossEntropyLoss,
    SGD,
)

# XOR data
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]], dtype=np.float32)
y = np.array([[0],
              [1],
              [1],
              [0]], dtype=np.float32)

model = NeuralNetwork(
    layers=[
        Dense(2, 4),
        Tanh(),
        Dense(4, 1),
        Sigmoid(),
    ],
    loss=BinaryCrossEntropyLoss(),
    optimizer=SGD(lr=0.1, momentum=0.9),
)

model.fit(X, y, epochs=2000, batch_size=4, verbose_every=200)

preds = model.predict(X)
print("Predictions:", preds.ravel())
```

---

## Design Philosophy

- **No deep learning frameworks** (no PyTorch, no TensorFlow)
- **NumPy only** for array operations
- Clear separation of concerns:
  - `Layer` classes only care about local forward/backward computations
  - `Loss` computes scalar loss and gradient w.r.t. predictions
  - `Optimizer` updates parameters given their gradients
  - `NeuralNetwork` wires everything together

---

## Running Tests

```bash
pytest
```

---

## Roadmap / Ideas for Extension

This project is intentionally small, but you can extend it with:

- Additional activation functions (LeakyReLU, Softmax, etc.)
- More loss functions (cross-entropy for multiclass)
- More optimizers (Adam, RMSProp)
- Regularization (L2 weight decay, dropout)
- Support for mini-batches and datasets from files

---

## License

This project is released under the MIT License. See the [LICENSE](LICENSE) file for details.

