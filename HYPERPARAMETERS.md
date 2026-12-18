# Hyperparameters & Model Parameters Guide
How each parameter in `mnist_nn.py` works and affects test accuracy on MNIST.

---

## 1. Training Hyperparameters
### `Learning_rate`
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
    * **smaller (`64` - `128`):** More frequent updates and slight gradient noise improve generalization (reached **98.00%**).
    * **Larger (`500` - `1000`):** Runs faster per epoch, but fewer updates often pleateau slightly lower.
### `epoch`
* **code** `for epoch in range(epochs):`
* **Role:** Number of full passes over all 60,000 shuffled training images.
* **Impact on Accuracy:**
    * **Too few:** Underfitting (model stops before learning all digit patterns).
    * **Sweet spot (`15` - `30` with `batch_size=100`):** Reaches peak accuracy effieciently.
    * **Too many:** Diminishing returns; test accuracy plateaus while resking overfitting.

---

## 2.Architecture & Data Parameter