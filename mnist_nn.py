import numpy as np

train_data = np.loadtxt("mnist_train.csv", delimiter=",")
test_data = np.loadtxt("mnist_test.csv", delimiter=",")

y_train = train_data[:, 0].astype(int)
x_train = train_data[:, 1:] / 255.0

y_test = test_data[:, 0].astype(int)
x_test = test_data[:, 1:] / 255.0

y_true = np.eye(10)[y_train]

np.random.seed(42)

w1 = np.random.randn(784, 128) * 0.1
b1 = np.zeros((1, 128))
w2 = np.random.randn(128, 10) * 0.1
b2 = np.zeros((1, 10))

learning_rate = 0.9
batch_size = 1000
epochs = 15

for epoch in range(epochs):
    # Shuffle the 60,000 images each epoch
    indices = np.random.permutation(x_train.shape[0])
    x_shuffled = x_train[indices]
    y_shuffled = y_true[indices]

    # Loop through mini-batches of 1,000 images
    for i in range(0, x_train.shape[0], batch_size):
        x_batch = x_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]
        N = x_batch.shape[0]

        # Forward pass
        z1 = np.dot(x_batch, w1) + b1
        a1 = np.maximum(0, z1)
        z2 = np.dot(a1, w2) + b2

        exp_z2 = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
        probs = exp_z2 / np.sum(exp_z2, axis=1, keepdims=True)

        # backpropagation
        dz2 = (probs - y_batch) / N
        dw2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, w2.T)
        dz1 = da1 * (z1 > 0)
        dw1 = np.dot(x_batch.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # ---Update
        w1 -= learning_rate * dw1
        b1 -= learning_rate * db1
        w2 -= learning_rate * dw2
        b2 -= learning_rate * db2

    # Check accuracy on the 10,000 unseen text images after each epoch
    z1_test = np.dot(x_test, w1) + b1
    a1_test = np.maximum(0, z1_test)
    z2_test = np.dot(a1_test, w2) + b2
    test_preds = np.argmax(z2_test, axis=1)
    accuracy = np.mean(test_preds == y_test) * 100
    print(f"epoch {epoch + 1:2d} / {epochs} | Test Accuracy: {accuracy:.2f}%")
