# First-Principle Neural Network (Pure Numpy)

A multi- layer neural network built completely from scratch using Python and Numpy, with zero high-level deep learning frameworks (no Pytorch, Tensorflow, or scikit-learn).<br>
Trained on 60,000 handwritten digits from the MNIST datasets, this model achieves **%97.27 peak test accuracy** (98.25% at epoch 80) on 10,000 unseen test images in 80 epochs using raw matrix calculus and mini-batch gradient descent.

---

## Why I Built This
Modern deep learning libraries abstract away the mechanics of how models actually learn. To build true intuition beyond calling `.fit()`, I implemented every mathematical operation from first principles:
* **Forward Propagation:** Manual matrix multiplications (`(N, 784) @ (784, 128)`) with broadcasted biases.
* **Non-Linearity & Stability:** Custom ReLU activation and numerically stable Softmax (`exp(z - max(z))`) to prevent overflow.
* **Backpropagation from Scratch:** Derived and coded every gradient matrix (`dw1`, `db1`, `dw2`, `db2`) via the chain rule and matrix transpositions.
* **Vectorized Mini-Batch SGD:** Processed 100-image batches in parallel without slow Python loops over individual samples.

---

## Architecture
```text
Input Image (28 X 28) ----> Flattened Vector (784)
                                    |
                                [w1: 784 * 128] + b1
                                    |
                                ReLU Activation (128)
                                    |
                                [w2: 128 * 10] + b2
                                    |
        Softmax Probabilities (10) --> predicted digit (0-9)
```

---

## Training progression

Evaluated on 10,000 unseen test images after each full pass over the 60,000 image training set (`batch_size = 100`, `learning_rate = 0.6`, `epoch=80`). For detailed tuning insights and experiment runs, see the **[Hyperparametes & Model Parameters Guide](./HYPERPARAMETERS.md)**.
<details>
<summary><strong>Click to expand full 80-epoch training log</strong></summary>

```text
epochs: 80 batch size: 100 learning rate: 0.6
epoch  1 / 80 | Test Accuracy: 95.61%
epoch  2 / 80 | Test Accuracy: 96.98%
epoch  3 / 80 | Test Accuracy: 96.41%
epoch  4 / 80 | Test Accuracy: 97.54%
epoch  5 / 80 | Test Accuracy: 97.36%
epoch  6 / 80 | Test Accuracy: 97.67%
epoch  7 / 80 | Test Accuracy: 97.59%
epoch  8 / 80 | Test Accuracy: 97.89%
epoch  9 / 80 | Test Accuracy: 97.82%
epoch 10 / 80 | Test Accuracy: 97.93%
epoch 11 / 80 | Test Accuracy: 98.01%
epoch 12 / 80 | Test Accuracy: 97.77%
epoch 13 / 80 | Test Accuracy: 98.05%
epoch 14 / 80 | Test Accuracy: 98.04%
epoch 15 / 80 | Test Accuracy: 97.99%
epoch 16 / 80 | Test Accuracy: 98.05%
epoch 17 / 80 | Test Accuracy: 98.11%
epoch 18 / 80 | Test Accuracy: 98.14%
epoch 19 / 80 | Test Accuracy: 98.12%
epoch 20 / 80 | Test Accuracy: 98.12%
epoch 21 / 80 | Test Accuracy: 98.16%
epoch 22 / 80 | Test Accuracy: 98.19%
epoch 23 / 80 | Test Accuracy: 98.12%
epoch 24 / 80 | Test Accuracy: 98.20%
epoch 25 / 80 | Test Accuracy: 98.10%
epoch 26 / 80 | Test Accuracy: 98.18%
epoch 27 / 80 | Test Accuracy: 98.19%
epoch 28 / 80 | Test Accuracy: 98.15%
epoch 29 / 80 | Test Accuracy: 98.20%
epoch 30 / 80 | Test Accuracy: 98.17%
epoch 31 / 80 | Test Accuracy: 98.17%
epoch 32 / 80 | Test Accuracy: 98.20%
epoch 33 / 80 | Test Accuracy: 98.18%
epoch 34 / 80 | Test Accuracy: 98.21%
epoch 35 / 80 | Test Accuracy: 98.19%
epoch 36 / 80 | Test Accuracy: 98.21%
epoch 37 / 80 | Test Accuracy: 98.23%
epoch 38 / 80 | Test Accuracy: 98.14%
epoch 39 / 80 | Test Accuracy: 98.20%
epoch 40 / 80 | Test Accuracy: 98.21%
epoch 41 / 80 | Test Accuracy: 98.23%
epoch 42 / 80 | Test Accuracy: 98.20%
epoch 43 / 80 | Test Accuracy: 98.19%
epoch 44 / 80 | Test Accuracy: 98.20%
epoch 45 / 80 | Test Accuracy: 98.21%
epoch 46 / 80 | Test Accuracy: 98.21%
epoch 47 / 80 | Test Accuracy: 98.22%
epoch 48 / 80 | Test Accuracy: 98.21%
epoch 49 / 80 | Test Accuracy: 98.20%
epoch 50 / 80 | Test Accuracy: 98.20%
epoch 51 / 80 | Test Accuracy: 98.19%
epoch 52 / 80 | Test Accuracy: 98.23%
epoch 53 / 80 | Test Accuracy: 98.23%
epoch 54 / 80 | Test Accuracy: 98.22%
epoch 55 / 80 | Test Accuracy: 98.20%
epoch 56 / 80 | Test Accuracy: 98.17%
epoch 57 / 80 | Test Accuracy: 98.18%
epoch 58 / 80 | Test Accuracy: 98.25%
epoch 59 / 80 | Test Accuracy: 98.20%
epoch 60 / 80 | Test Accuracy: 98.23%
epoch 61 / 80 | Test Accuracy: 98.24%
epoch 62 / 80 | Test Accuracy: 98.22%
epoch 63 / 80 | Test Accuracy: 98.19%
epoch 64 / 80 | Test Accuracy: 98.20%
epoch 65 / 80 | Test Accuracy: 98.23%
epoch 66 / 80 | Test Accuracy: 98.22%
epoch 67 / 80 | Test Accuracy: 98.23%
epoch 68 / 80 | Test Accuracy: 98.21%
epoch 69 / 80 | Test Accuracy: 98.24%
epoch 70 / 80 | Test Accuracy: 98.23%
epoch 71 / 80 | Test Accuracy: 98.19%
epoch 72 / 80 | Test Accuracy: 98.20%
epoch 73 / 80 | Test Accuracy: 98.27%
epoch 74 / 80 | Test Accuracy: 98.22%
epoch 75 / 80 | Test Accuracy: 98.20%
epoch 76 / 80 | Test Accuracy: 98.22%
epoch 77 / 80 | Test Accuracy: 98.20%
epoch 78 / 80 | Test Accuracy: 98.22%
epoch 79 / 80 | Test Accuracy: 98.21%
epoch 80 / 80 | Test Accuracy: 98.25%
```
</details>

---

## Repository Structure

```text
first-principles/
|----mnist_nn.py        # Pure Numpy neural network implementation
|----README.md          # Project overview, architecture, and training results.
|----HYPERPARAMETERS.md # Detailed tuning guide and experiment logs
|----mnist_train.py     # Training dataset (not tracked in Git)
|----mnist_test.csv     # Test dataset (not tracked in Git)
```

## Quick Start
1. **Clone the repository**
```bash
git clone https://github.com/samuel-mwadali/first-principle-nn.git
cd first-principles-nn
```
2. **Install Numpy**
```bash
pip install numpy
```
3. **Add the dataset & run**
place `mnist_train.csv` and `mnist_test.csv' in the root directory and run:
```bash
python mnist_nn.py
```

---

## Future Improvements

* [ ] Add L2 regularization and learning rate decay to push accuracy past 98%.
* [ ] Implement Adam optimizer from scratch and compare convergence speed agaisnt SGD.
* [ ] Build a custom 2D Convolution (`Conv2D`) layer in pure Numpy.