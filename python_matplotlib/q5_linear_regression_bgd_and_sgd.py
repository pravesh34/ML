import csv

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, rows

def load_data(path, target=None, features=None, numeric=True):
    header, rows = read_csv(path)
    target = target or header[-1]
    features = features or [h for h in header if h != target and h.lower() != "id"]
    cols = [header.index(h) for h in features]
    j = header.index(target) if target in header else None
    X, Y = [], []
    for row in rows:
        x = [row[k] for k in cols]
        if numeric:
            x = [float(v) for v in x]
        X.append(x)
        Y.append(row[j] if j is not None and row[j] != "" else None)
    return X, Y

import random

def predict(x, w, b):
    return w*x + b

def cost(X, Y, w, b):
    total = 0
    for i in range(len(X)):
        error = predict(X[i], w, b) - Y[i]
        total += error**2
    return total/len(X)

def BGD(X, Y, lr, epochs):
    w = b = 0
    n = len(X)
    history = []
    for epoch in range(epochs):
        dw = db = 0
        for i in range(n):
            error = predict(X[i], w, b) - Y[i]
            dw += error*X[i]
            db += error
        w -= lr*2*dw/n
        b -= lr*2*db/n
        history.append(cost(X, Y, w, b))
    return w, b, history

def SGD(X, Y, lr, epochs):
    w = b = 0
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
    return w, b, history

CSV_PATH = ""
FEATURE = None   # e.g. "Glucose"; None uses first non-target feature
TARGET = None    # e.g. "BMI"; None uses final column
X = [1, 2, 3, 4, 5]
Y = [2, 4, 6, 8, 10]
if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURE = FEATURE or next(h for h in header if h != TARGET and h.lower() != "id")
    X, Y = load_data(CSV_PATH, TARGET, [FEATURE])
    X = [x[0] for x in X]
    Y = [float(y) for y in Y]

# Large X values can make gradient descent diverge.
# Normalize only when needed, then convert slope/intercept to original units.
if max(abs(x) for x in X) > 5:
    mean = sum(X)/len(X)
    sd = (sum((x-mean)**2 for x in X)/len(X))**0.5 or 1
    a = [(x-mean)/sd for x in X]
    w1, b1, h1 = BGD(a, Y, 0.01, 1000)
    w2, b2, h2 = SGD(a, Y, 0.01, 1000)
    w1, w2 = w1/sd, w2/sd
    b1, b2 = b1-w1*mean, b2-w2*mean
else:
    w1, b1, h1 = BGD(X, Y, 0.01, 1000)
    w2, b2, h2 = SGD(X, Y, 0.01, 1000)
print("BGD:", w1, b1)
print("SGD:", w2, b2)
print("BGD final MSE:", h1[-1])
print("SGD final MSE:", h2[-1])

import matplotlib.pyplot as plt

xs = sorted(X)
plt.scatter(X, Y, label="Actual")
plt.plot(xs, [predict(x,w1,b1) for x in xs], label="BGD")
plt.plot(xs, [predict(x,w2,b2) for x in xs], label="SGD")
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
