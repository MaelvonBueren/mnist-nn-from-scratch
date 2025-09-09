import os
import time
import pickle
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

np.random.seed(42)
start_time = time.time()

# ---- Data ----
DATA_PATH = os.path.join(os.path.dirname(__file__), "train.csv")
df = pd.read_csv(DATA_PATH).to_numpy()
m, n = df.shape

data_dev = df[0:10000].T
y_dev = data_dev[0].astype(int)
X_dev = (data_dev[1:n] / 255.0).astype(np.float64)

data_train = df[10000:m].T
y_train = data_train[0].astype(int)
X_train = (data_train[1:n] / 255.0).astype(np.float64)

# ---- Model ----
def set_parameters():
    w1 = np.random.rand(10, 784) - 0.5
    b1 = np.random.rand(10, 1) - 0.5
    w2 = np.random.rand(10, 10) - 0.5
    b2 = np.random.rand(10, 1) - 0.5
    return w1, b1, w2, b2

def relu(U): return np.maximum(U, 0)
def relu_deriv(U): return (U > 0).astype(U.dtype)

def softmax(U):
    U = U - np.max(U, axis=0, keepdims=True)
    expU = np.exp(U)
    return expU / np.sum(expU, axis=0, keepdims=True)

def feed_forward(w1, b1, w2, b2, X):
    U1 = np.dot(w1, X) + b1
    F1 = relu(U1)
    U2 = np.dot(w2, F1) + b2
    F2 = softmax(U2)
    return U1, F1, U2, F2

def one_hot(Y):
    oh = np.zeros((Y.size, Y.max() + 1))
    oh[np.arange(Y.size), Y] = 1
    return oh.T

def backprop(U1, F1, U2, F2, w1, w2, X, Y):
    m = Y.size
    one_hot_Y = one_hot(Y)
    dU2 = F2 - one_hot_Y
    dw2 = (1 / m) * np.dot(dU2, F1.T)
    db2 = (1 / m) * np.sum(dU2)
    dU1 = np.dot(w2.T, dU2) * relu_deriv(U1)
    dw1 = (1 / m) * np.dot(dU1, X.T)
    db1 = (1 / m) * np.sum(dU1)
    return dw1, db1, dw2, db2

def update_params(w1, b1, w2, b2, dw1, db1, dw2, db2, lr):
    w1 -= lr * dw1
    b1 -= lr * db1
    w2 -= lr * dw2
    b2 -= lr * db2
    return w1, b1, w2, b2

def train_predictions(F2): return np.argmax(F2, axis=0)
def accuracy(pred, Y): return np.sum(pred == Y) / Y.size

# ---- Training ----
def gradient_descent(X, Y, lr, epochs, log_every=500, save_as="weights1.pkl"):
    w1, b1, w2, b2 = set_parameters()
    for i in range(epochs):
        U1, F1, U2, F2 = feed_forward(w1, b1, w2, b2, X)
        dw1, db1, dw2, db2 = backprop(U1, F1, U2, F2, w1, w2, X, Y)
        w1, b1, w2, b2 = update_params(w1, b1, w2, b2, dw1, db1, dw2, db2, lr)

        if i % log_every == 0:
            preds = train_predictions(F2)
            print(f"epoch: {i}  acc: {accuracy(preds, Y):.4f}")

    with open(save_as, "wb") as f:
        pickle.dump((w1, b1, w2, b2), f)
    return w1, b1, w2, b2

# ---- Evaluation ----
def make_predictions(X, w1, b1, w2, b2):
    _, _, _, F2 = feed_forward(w1, b1, w2, b2, X)
    pred_vec = train_predictions(F2)
    return int(np.squeeze(pred_vec))

def test_prediction(index, w1, b1, w2, b2):
    img = X_train[:, index, None]
    pred = make_predictions(img, w1, b1, w2, b2)
    label = y_train[index]
    print("Prediction:", pred, "| Label:", label)
    plt.gray(); plt.imshow(img.reshape((28, 28)) * 255, interpolation="nearest"); plt.show()

def results(w1, b1, w2, b2):
    correct = 0
    total = X_dev.shape[1]
    for i in range(total):
        pred = make_predictions(X_dev[:, i, None], w1, b1, w2, b2)
        if pred == int(y_dev[i]):
            correct += 1
    acc = correct / total
    print(f"Accuracy: {acc:.4f}  ({correct}/{total})")

# ---- Run ----
if __name__ == "__main__":
    w1, b1, w2, b2 = gradient_descent(X_train, y_train, lr=0.9, epochs=1000, log_every=500)
    w1, b1, w2, b2 = pickle.load(open("weights1.pkl", "rb"))
    results(w1, b1, w2, b2)
    print("--- %s seconds ---" % (time.time() - start_time))