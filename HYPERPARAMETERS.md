# Hyperparameters & Model Parameters Guide
How each parameter in `mnist_nn.py` works and affects test accuracy on MNIST.

---

## 1. Training Hyperparameters
### `learning_rate`
* **Code:** `w1 -= learning_rate * dw1`
* **Role:** Controls the step size of each weight update.
* **Impact on Accuracy:**
    * **Too low (`0.001` - `0.05`):** Learns too slow and stalls early.
    * **Optimal (`0.5` - `0.9`):** Drops error fast and reaches peak accuracy.
    * **Too high (`> 1.2`):** Overshoots the minimum, causing to bounce between the epochs.
### `batch_size`
* **Code:** `for i in range(0, x_train.shape[0], batch_size):`
* **Role:** Number of images processed before each weight update (out of 60,000 images).
    * `1000` = 60 updates/epoch
    * `500` = 120 updates/epoch
    * `100` = 600 updates/epoch
* **Impact on Accuracy:**
    * **smaller (`64` - `128`):** More frequent updates and slight gradient noise improve generalization (reached **98.27%**).
    * **Larger (`500` - `1000`):** Runs faster per epoch, but fewer updates often pleateau slightly lower.
### `epoch`
* **Code** `for epoch in range(epochs):`
* **Role:** Number of full passes over all 60,000 shuffled training images.
* **Impact on Accuracy:**
    * **Too few:** Underfitting (model stops before learning all digit patterns).
    * **Sweet spot (`15` - `30` with `batch_size=100`):** Reaches peak accuracy efficiently.
    * **Too many:** Diminishing returns; test accuracy plateaus while risking overfitting.

---

## 2. Architecture & Data Parameters

### Hidden Layer Size (`128`)
* **Code:** `w1 = np.random.randn(784, 128) * 0.1`
* **Role:** `Number of neurons learning intermediate features (edges, loops, strokes).
* **Impact:** `128` neurons gives enough capacity to hit -98% without heavy compute.

### Weight Scale (`* 0.1`) & `np.random.seed(42)`
* **Role:** Breaks neuron symmetry while keeping initial values small to avoid exploding/vanishing gradients. `seed(128)` ensures reproducible runs.
### Input Normalization (`/255.0`)
* **Code:** `x_train = train_data[:, 1:] / 255.0`
* **Role:** Scales pixel values from `0-255` down to `0.0` - `1.0` so gradients stay stable.

---

## 3. Experiment Results
```text
epochs: 20 batch size: 1000 learning rate: 0.9
epoch  1 / 20 | Test Accuracy: 91.84%
epoch  2 / 20 | Test Accuracy: 94.05%
epoch  3 / 20 | Test Accuracy: 95.17%
epoch  4 / 20 | Test Accuracy: 95.36%
epoch  5 / 20 | Test Accuracy: 96.08%
epoch  6 / 20 | Test Accuracy: 96.34%
epoch  7 / 20 | Test Accuracy: 96.58%
epoch  8 / 20 | Test Accuracy: 96.83%
epoch  9 / 20 | Test Accuracy: 96.89%
epoch 10 / 20 | Test Accuracy: 96.99%
epoch 11 / 20 | Test Accuracy: 97.12%
epoch 12 / 20 | Test Accuracy: 97.30%
epoch 13 / 20 | Test Accuracy: 97.36%
epoch 14 / 20 | Test Accuracy: 97.45%
epoch 15 / 20 | Test Accuracy: 97.39%
epoch 16 / 20 | Test Accuracy: 97.27%
epoch 17 / 20 | Test Accuracy: 97.51%
epoch 18 / 20 | Test Accuracy: 97.65%
epoch 19 / 20 | Test Accuracy: 97.43%
epoch 20 / 20 | Test Accuracy: 97.59%
```
```text
epochs: 20 batch size: 500 learning rate: 0.9
epoch  1 / 20 | Test Accuracy: 93.17%
epoch  2 / 20 | Test Accuracy: 95.26%
epoch  3 / 20 | Test Accuracy: 96.34%
epoch  4 / 20 | Test Accuracy: 96.70%
epoch  5 / 20 | Test Accuracy: 97.00%
epoch  6 / 20 | Test Accuracy: 97.07%
epoch  7 / 20 | Test Accuracy: 97.17%
epoch  8 / 20 | Test Accuracy: 97.33%
epoch  9 / 20 | Test Accuracy: 97.40%
epoch 10 / 20 | Test Accuracy: 97.50%
epoch 11 / 20 | Test Accuracy: 97.47%
epoch 12 / 20 | Test Accuracy: 97.67%
epoch 13 / 20 | Test Accuracy: 97.69%
epoch 14 / 20 | Test Accuracy: 97.62%
epoch 15 / 20 | Test Accuracy: 97.74%
epoch 16 / 20 | Test Accuracy: 97.63%
epoch 17 / 20 | Test Accuracy: 97.65%
epoch 18 / 20 | Test Accuracy: 97.70%
epoch 19 / 20 | Test Accuracy: 97.72%
epoch 20 / 20 | Test Accuracy: 97.73%
```
```text
epochs: 20 batch size: 100 learning rate: 0.9
epoch  1 / 20 | Test Accuracy: 95.11%
epoch  2 / 20 | Test Accuracy: 96.41%
epoch  3 / 20 | Test Accuracy: 97.17%
epoch  4 / 20 | Test Accuracy: 96.98%
epoch  5 / 20 | Test Accuracy: 97.52%
epoch  6 / 20 | Test Accuracy: 96.87%
epoch  7 / 20 | Test Accuracy: 97.73%
epoch  8 / 20 | Test Accuracy: 97.62%
epoch  9 / 20 | Test Accuracy: 97.49%
epoch 10 / 20 | Test Accuracy: 97.87%
epoch 11 / 20 | Test Accuracy: 97.71%
epoch 12 / 20 | Test Accuracy: 97.77%
epoch 13 / 20 | Test Accuracy: 97.99%
epoch 14 / 20 | Test Accuracy: 97.90%
epoch 15 / 20 | Test Accuracy: 97.95%
epoch 16 / 20 | Test Accuracy: 97.93%
epoch 17 / 20 | Test Accuracy: 97.99%
epoch 18 / 20 | Test Accuracy: 97.98%
epoch 19 / 20 | Test Accuracy: 98.00%
epoch 20 / 20 | Test Accuracy: 97.94%
```
```text
epochs: 20 batch size: 100 learning rate: 1
epoch  1 / 20 | Test Accuracy: 95.76%
epoch  2 / 20 | Test Accuracy: 96.12%
epoch  3 / 20 | Test Accuracy: 96.70%
epoch  4 / 20 | Test Accuracy: 96.97%
epoch  5 / 20 | Test Accuracy: 97.42%
epoch  6 / 20 | Test Accuracy: 97.26%
epoch  7 / 20 | Test Accuracy: 97.31%
epoch  8 / 20 | Test Accuracy: 97.62%
epoch  9 / 20 | Test Accuracy: 97.44%
epoch 10 / 20 | Test Accuracy: 97.77%
epoch 11 / 20 | Test Accuracy: 97.56%
epoch 12 / 20 | Test Accuracy: 97.80%
epoch 13 / 20 | Test Accuracy: 97.63%
epoch 14 / 20 | Test Accuracy: 97.59%
epoch 15 / 20 | Test Accuracy: 97.77%
epoch 16 / 20 | Test Accuracy: 97.76%
epoch 17 / 20 | Test Accuracy: 97.89%
epoch 18 / 20 | Test Accuracy: 97.95%
epoch 19 / 20 | Test Accuracy: 97.91%
epoch 20 / 20 | Test Accuracy: 97.88%
```
```text
epochs: 20 batch size: 100 learning rate: 1
epoch  1 / 20 | Test Accuracy: 95.76%
epoch  2 / 20 | Test Accuracy: 96.12%
epoch  3 / 20 | Test Accuracy: 96.70%
epoch  4 / 20 | Test Accuracy: 96.97%
epoch  5 / 20 | Test Accuracy: 97.42%
epoch  6 / 20 | Test Accuracy: 97.26%
epoch  7 / 20 | Test Accuracy: 97.31%
epoch  8 / 20 | Test Accuracy: 97.62%
epoch  9 / 20 | Test Accuracy: 97.44%
epoch 10 / 20 | Test Accuracy: 97.77%
epoch 11 / 20 | Test Accuracy: 97.56%
epoch 12 / 20 | Test Accuracy: 97.80%
epoch 13 / 20 | Test Accuracy: 97.63%
epoch 14 / 20 | Test Accuracy: 97.59%
epoch 15 / 20 | Test Accuracy: 97.77%
epoch 16 / 20 | Test Accuracy: 97.76%
epoch 17 / 20 | Test Accuracy: 97.89%
epoch 18 / 20 | Test Accuracy: 97.95%
epoch 19 / 20 | Test Accuracy: 97.91%
epoch 20 / 20 | Test Accuracy: 97.88%

C:\Users\mogul\Desktop\first principles>python -u "c:\Users\mogul\Desktop\first principles\mnist_nn.py"
epochs: 20 batch size: 100 learning rate: 0.6
epoch  1 / 20 | Test Accuracy: 95.29%
epoch  2 / 20 | Test Accuracy: 96.65%
epoch  3 / 20 | Test Accuracy: 97.39%
epoch  4 / 20 | Test Accuracy: 97.15%
epoch  5 / 20 | Test Accuracy: 97.56%
epoch  6 / 20 | Test Accuracy: 97.54%
epoch  7 / 20 | Test Accuracy: 97.72%
epoch  8 / 20 | Test Accuracy: 97.80%
epoch  9 / 20 | Test Accuracy: 97.44%
epoch 10 / 20 | Test Accuracy: 97.83%
epoch 11 / 20 | Test Accuracy: 97.75%
epoch 12 / 20 | Test Accuracy: 97.97%
epoch 13 / 20 | Test Accuracy: 97.88%
epoch 14 / 20 | Test Accuracy: 97.94%
epoch 15 / 20 | Test Accuracy: 97.90%
epoch 16 / 20 | Test Accuracy: 97.94%
epoch 17 / 20 | Test Accuracy: 98.01%
epoch 18 / 20 | Test Accuracy: 97.98%
epoch 19 / 20 | Test Accuracy: 98.01%
epoch 20 / 20 | Test Accuracy: 98.11%
```
```text
epochs: 20 batch size: 100 learning rate: 0.1
epoch  1 / 20 | Test Accuracy: 91.72%
epoch  2 / 20 | Test Accuracy: 93.75%
epoch  3 / 20 | Test Accuracy: 95.03%
epoch  4 / 20 | Test Accuracy: 95.69%
epoch  5 / 20 | Test Accuracy: 96.07%
epoch  6 / 20 | Test Accuracy: 96.29%
epoch  7 / 20 | Test Accuracy: 96.76%
epoch  8 / 20 | Test Accuracy: 97.05%
epoch  9 / 20 | Test Accuracy: 97.04%
epoch 10 / 20 | Test Accuracy: 97.22%
epoch 11 / 20 | Test Accuracy: 97.18%
epoch 12 / 20 | Test Accuracy: 97.53%
epoch 13 / 20 | Test Accuracy: 97.60%
epoch 14 / 20 | Test Accuracy: 97.59%
epoch 15 / 20 | Test Accuracy: 97.66%
epoch 16 / 20 | Test Accuracy: 97.66%
epoch 17 / 20 | Test Accuracy: 97.69%
epoch 18 / 20 | Test Accuracy: 97.78%
epoch 19 / 20 | Test Accuracy: 97.71%
epoch 20 / 20 | Test Accuracy: 97.76%
```
i have changed seed to 128 from 42
```text
epochs: 20 batch size: 100 learning rate: 0.6
epoch  1 / 20 | Test Accuracy: 95.61%
epoch  2 / 20 | Test Accuracy: 96.98%
epoch  3 / 20 | Test Accuracy: 96.41%
epoch  4 / 20 | Test Accuracy: 97.54%
epoch  5 / 20 | Test Accuracy: 97.36%
epoch  6 / 20 | Test Accuracy: 97.67%
epoch  7 / 20 | Test Accuracy: 97.59%
epoch  8 / 20 | Test Accuracy: 97.89%
epoch  9 / 20 | Test Accuracy: 97.82%
epoch 10 / 20 | Test Accuracy: 97.93%
epoch 11 / 20 | Test Accuracy: 98.01%
epoch 12 / 20 | Test Accuracy: 97.77%
epoch 13 / 20 | Test Accuracy: 98.05%
epoch 14 / 20 | Test Accuracy: 98.04%
epoch 15 / 20 | Test Accuracy: 97.99%
epoch 16 / 20 | Test Accuracy: 98.05%
epoch 17 / 20 | Test Accuracy: 98.11%
epoch 18 / 20 | Test Accuracy: 98.14%
epoch 19 / 20 | Test Accuracy: 98.12%
epoch 20 / 20 | Test Accuracy: 98.12%
```
```text
epochs: 40 batch size: 100 learning rate: 0.6
epoch  1 / 40 | Test Accuracy: 95.61%
epoch  2 / 40 | Test Accuracy: 96.98%
epoch  3 / 40 | Test Accuracy: 96.41%
epoch  4 / 40 | Test Accuracy: 97.54%
epoch  5 / 40 | Test Accuracy: 97.36%
epoch  6 / 40 | Test Accuracy: 97.67%
epoch  7 / 40 | Test Accuracy: 97.59%
epoch  8 / 40 | Test Accuracy: 97.89%
epoch  9 / 40 | Test Accuracy: 97.82%
epoch 10 / 40 | Test Accuracy: 97.93%
epoch 11 / 40 | Test Accuracy: 98.01%
epoch 12 / 40 | Test Accuracy: 97.77%
epoch 13 / 40 | Test Accuracy: 98.05%
epoch 14 / 40 | Test Accuracy: 98.04%
epoch 15 / 40 | Test Accuracy: 97.99%
epoch 16 / 40 | Test Accuracy: 98.05%
epoch 17 / 40 | Test Accuracy: 98.11%
epoch 18 / 40 | Test Accuracy: 98.14%
epoch 19 / 40 | Test Accuracy: 98.12%
epoch 20 / 40 | Test Accuracy: 98.12%
epoch 21 / 40 | Test Accuracy: 98.16%
epoch 22 / 40 | Test Accuracy: 98.19%
epoch 23 / 40 | Test Accuracy: 98.12%
epoch 24 / 40 | Test Accuracy: 98.20%
epoch 25 / 40 | Test Accuracy: 98.10%
epoch 26 / 40 | Test Accuracy: 98.18%
epoch 27 / 40 | Test Accuracy: 98.19%
epoch 28 / 40 | Test Accuracy: 98.15%
epoch 29 / 40 | Test Accuracy: 98.20%
epoch 30 / 40 | Test Accuracy: 98.17%
epoch 31 / 40 | Test Accuracy: 98.17%
epoch 32 / 40 | Test Accuracy: 98.20%
epoch 33 / 40 | Test Accuracy: 98.18%
epoch 34 / 40 | Test Accuracy: 98.21%
epoch 35 / 40 | Test Accuracy: 98.19%
epoch 36 / 40 | Test Accuracy: 98.21%
epoch 37 / 40 | Test Accuracy: 98.23%
epoch 38 / 40 | Test Accuracy: 98.14%
epoch 39 / 40 | Test Accuracy: 98.20%
epoch 40 / 40 | Test Accuracy: 98.21%
```