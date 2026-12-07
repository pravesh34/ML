import numpy as np
import pandas as pd

def read_csv(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return list(df.columns), df

def load_data(path, target=None, features=None, numeric=True):
    header, df = read_csv(path)
    target = target or header[-1]
    features = features or [h for h in header if h != target and h.lower() != "id"]
    X = df[features].to_numpy(dtype=float if numeric else str)
    if target in df.columns:
        Y = [v if v != "" else None for v in df[target]]
    else:
        Y = [None]*len(df)
    return X, Y

import random

def predict(x, w, b):
    return w*x + b

def cost(X, Y, w, b):
    return float(np.mean((predict(X, w, b) - Y)**2))

def BGD(X, Y, lr, epochs):
    w = b = 0.0
    n = len(X)
    history = []
    for epoch in range(epochs):
        error = predict(X, w, b) - Y
        w, b = w - lr*2*np.sum(error*X)/n, b - lr*2*np.sum(error)/n
        history.append(cost(X, Y, w, b))
    return float(w), float(b), history

def SGD(X, Y, lr, epochs):
    w = b = 0.0
    history = []
    indices = list(range(len(X)))
    random.seed(42)
    for epoch in range(epochs):
        random.shuffle(indices)
        for i in indices:
            error = predict(X[i], w, b) - Y[i]
            w -= lr*2*error*X[i]
            b -= lr*2*error
        history.append(cost(X, Y, w, b))
    return float(w), float(b), history

CSV_PATH = ""
FEATURE = None   # e.g. "Glucose"; None uses first non-target feature
TARGET = None    # e.g. "BMI"; None uses final column
X = np.array([1, 2, 3, 4, 5], dtype=float)
Y = np.array([2, 4, 6, 8, 10], dtype=float)
if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURE = FEATURE or next(h for h in header if h != TARGET and h.lower() != "id")
    X, Y = load_data(CSV_PATH, TARGET, [FEATURE])
    X = X[:, 0]
    Y = np.array(Y, dtype=float)

# Large X values can make gradient descent diverge.
# Normalize only when needed, then convert slope/intercept to original units.
if np.abs(X).max() > 5:
    mean = X.mean()
    sd = X.std() or 1
    a = (X-mean)/sd
    w1, b1, h1 = BGD(a, Y, 0.01, 1000)
    w2, b2, h2 = SGD(a, Y, 0.01, 1000)
    w1, w2 = w1/sd, w2/sd
    b1, b2 = b1-w1*mean, b2-w2*mean
else:
    w1, b1, h1 = BGD(X, Y, 0.01, 1000)
    w2, b2, h2 = SGD(X, Y, 0.01, 1000)
print("BGD:", float(w1), float(b1))
print("SGD:", float(w2), float(b2))
print("BGD final MSE:", h1[-1])
print("SGD final MSE:", h2[-1])

import matplotlib.pyplot as plt

xs = np.sort(X)
plt.scatter(X, Y, label="Actual")
plt.plot(xs, predict(xs, w1, b1), label="BGD")
plt.plot(xs, predict(xs, w2, b2), label="SGD")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()
plt.figure()
plt.plot(h1, label="BGD")
plt.plot(h2, label="SGD")
plt.xlabel("Epoch")
plt.ylabel("Cost (MSE)")
plt.legend()
plt.show()
