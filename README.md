# First-Principle Neural Network (Pure Numpy)
![Python](https://shields.io)
![Numpy](https://shields.io)
![Accuracy](https://shields.io)

A multi- layer neural network built completely from scratch using Python and Numpy, zero high-level deep learning frameworks (no Pytorch, Tensorflow, or scikit-learn).<br>
Trained on 60,000 handwritten digits from the MNIST datasets, this model achieves **97.45% accuracy** on 10,000 unseen test images in 15 epochs using raw matrix calculus and mini-batch gradient descent.

---

## Why I Built This
Modern deep learning libraries abstract away the mechanics of how models actually learn. To build true intuition beyond calling `.fit()`, I implemented every mathematical operation from first principles:
* **Forward Propagation:** Manual matrix multiplications (`(N, 784) @ (784, 128)`) with broadcasted biases.
* **Non-Linearity & Stability:** Custom ReLU activation and numerically stable Softmax (`exp(z - max(z))`) to prevent overflow.
* **Backpropagation from Scratch:** Derived and coded every gradient matrix (`dw1`, `db1`, `dw2`, `db2`) via the chain rule and matrix transpositions.
* **Vectorized Mini-Batch SGD:** Processed 1,000-image batches in parallel without slow Python loops over individual samples.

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

Evaluated on 10,000 unseen test images after each full pass over the 60,000 image training set (`batch_size = 1000`, `learning_rate = 0.9`):
```text
epoch  1 / 15 | Test Accuracy: 91.84%
epoch  2 / 15 | Test Accuracy: 94.05%
epoch  3 / 15 | Test Accuracy: 95.17%
epoch  4 / 15 | Test Accuracy: 95.36%
epoch  5 / 15 | Test Accuracy: 96.08%
epoch  6 / 15 | Test Accuracy: 96.34%
epoch  7 / 15 | Test Accuracy: 96.58%
epoch  8 / 15 | Test Accuracy: 96.83%
epoch  9 / 15 | Test Accuracy: 96.89%
epoch 10 / 15 | Test Accuracy: 96.99%
epoch 11 / 15 | Test Accuracy: 97.12%
epoch 12 / 15 | Test Accuracy: 97.30%
epoch 13 / 15 | Test Accuracy: 97.36%
epoch 14 / 15 | Test Accuracy: 97.45%
epoch 15 / 15 | Test Accuracy: 97.39%
```

---

## Repository Structure

```text
```

## Quick Start
1. **Clone the repository**
```bash
git clone https://github.com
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

* [ ] Add L2 regularizaton and learning rate decay to push accuracy past 98%.
* [ ] Implement Adam optimizer from scratch and compare convergence speed agaisnt SGD.
* [ ] Build a custom 2D Convolution (`Conv2D`) layer in pure Numpy.