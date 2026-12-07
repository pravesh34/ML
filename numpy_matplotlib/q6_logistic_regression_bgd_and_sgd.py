import csv
import numpy as np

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
    data = np.array(rows, dtype=str)
    X = data[:, cols]
    if numeric:
        X = X.astype(float)
    Y = [row[j] if j is not None and row[j] != "" else None for row in rows]
    return X, Y
import random

def split_data(X, Y, tune=False, separate_test=False):
    # Stratified split; Python's random keeps the same split as the plain-Python version.
    random.seed(42)
    train, val, test = [], [], []
    for label in sorted(set(Y)):
        indices = [i for i in range(len(Y)) if Y[i] == label]
        random.shuffle(indices)
        holdouts = int(tune) + int(not separate_test)
        if len(indices) <= holdouts:
            raise ValueError("Need more samples per class for the requested split")
        n = min(max(1, len(indices)//5), (len(indices)-1)//holdouts) if holdouts else 0
        if not separate_test:
            test += indices[:n]
            indices = indices[n:]
        if tune:
            val += indices[:n]
            indices = indices[n:]
        train += indices
    random.shuffle(train)
    X = np.asarray(X)
    def subset(indices):
        return X[indices], [Y[i] for i in indices]
    return subset(train), subset(val), subset(test)
def fit_scale(X):
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1
    return means, stds

def scale(X, means, stds):
    return (X - means) / stds
def score(X, w, b):
    # Works for one row or a whole matrix.
    return X @ w + b
def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1/(1+e), e/(1+e))

def predict(X, w, b):
    return sigmoid(score(X, w, b))

def cost(X, Y, w, b):
    p = np.clip(predict(X, w, b), 1e-15, 1-1e-15)
    return float(-np.mean(Y*np.log(p) + (1-Y)*np.log(1-p)))

def BGD(X, Y, lr, epochs):
    n, m = X.shape
    w = np.zeros(m)
    b = 0.0
    history = []
    for epoch in range(epochs):
        error = predict(X, w, b) - Y
        w = w - lr*(X.T @ error)/n
        b = b - lr*error.sum()/n
        history.append(cost(X, Y, w, b))
    return w, b, history

def SGD(X, Y, lr, epochs):
    w = np.zeros(X.shape[1])
    b = 0.0
    history = []
    indices = list(range(len(X)))
    random.seed(42)
    for epoch in range(epochs):
        random.shuffle(indices)
        for i in indices:
            error = predict(X[i], w, b) - Y[i]
            w = w - lr*error*X[i]
            b = b - lr*error
        history.append(cost(X, Y, w, b))
    return w, b, history
def metrics(Y, P):
    # Per-class confusion counts (TP, FP, TN, FN) plus accuracy and macro precision/recall/F1.
    Y = np.array(Y)
    P = np.array(P)
    labels = np.unique(np.concatenate([Y, P])).tolist()
    counts = {}
    precision = recall = f1 = 0
    for cls in labels:
        TP = int(np.sum((Y == cls) & (P == cls)))
        FP = int(np.sum((Y != cls) & (P == cls)))
        FN = int(np.sum((Y == cls) & (P != cls)))
        TN = len(Y) - TP - FP - FN
        counts[cls] = (TP, FP, TN, FN)
        pre = TP/(TP+FP) if TP+FP else 0
        rec = TP/(TP+FN) if TP+FN else 0
        precision += pre
        recall += rec
        f1 += 2*pre*rec/(pre+rec) if pre+rec else 0
    accuracy = float(np.mean(Y == P))
    n = len(labels)
    return counts, accuracy, precision/n, recall/n, f1/n

def report(name, Y, P):
    print(name)
    print("Predictions:", P)
    actual = [y for y in Y if y is not None]
    predicted = [p for y, p in zip(Y, P) if y is not None]
    if not actual:
        print("No test labels; metrics cannot be calculated.")
        return
    counts, accuracy, precision, recall, f1 = metrics(actual, predicted)
    for cls, (TP, FP, TN, FN) in counts.items():
        print("Class", cls, "-> TP:", TP, "FP:", FP, "TN:", TN, "FN:", FN)
    print("Accuracy:", accuracy)
    print("Macro precision:", precision)
    print("Macro recall:", recall)
    print("Macro F1:", f1)

# Save test predictions for the metrics at the end.
results = []

CSV_PATH = ""          # e.g. "data.csv"; blank uses X and Y below
TEST_CSV = ""          # optional labeled or unlabeled test CSV
TARGET = None          # e.g. "Species"; None means final training column
FEATURES = None        # e.g. ["Glucose", "BMI"]; None means all except target/Id

X = np.array([[1, 2], [2, 1], [2, 2], [3, 1], [3, 2], [1, 3],
              [5, 6], [6, 5], [6, 6], [7, 5], [7, 6], [5, 7]], dtype=float)
Y = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=True)

classes = sorted(set(Y))
if len(classes) != 2:
    raise ValueError("This program requires two target classes")
Y = [classes.index(y) for y in Y]
print("Class mapping:", classes)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=False, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=True)
    Y_test = [classes.index(y) if y is not None else None for y in Y_test]
Y_train = np.array(Y_train)
means, stds = fit_scale(X_train)
X_train = scale(X_train, means, stds)
X_val = scale(X_val, means, stds)
X_test = scale(X_test, means, stds)

w1, b1, h1 = BGD(X_train, Y_train, 0.1, 500)
w2, b2, h2 = SGD(X_train, Y_train, 0.1, 500)
print("BGD final loss:", h1[-1])
print("SGD final loss:", h2[-1])
for name, w, b in [("BGD", w1, b1), ("SGD", w2, b2)]:
    P = (predict(X_test, w, b) >= 0.5).astype(int).tolist()
    results.append((name, P))

for name, P in results:
    report(name, Y_test, P)

import matplotlib.pyplot as plt

def plot_boundary(X, Y, classify, name):
    # classify takes a matrix of points and returns one label per row.
    xs = np.linspace(X[:, 0].min()-0.3, X[:, 0].max()+0.3, 40)
    ys = np.linspace(X[:, 1].min()-0.3, X[:, 1].max()+0.3, 40)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    plt.figure()
    plt.scatter(grid[:, 0], grid[:, 1], c=np.asarray(classify(grid)), cmap="coolwarm",
                marker="s", s=20, alpha=0.2)
    Y = np.asarray(Y)
    for cls in np.unique(Y):
        points = X[Y == cls]
        plt.scatter(points[:, 0], points[:, 1], label=str(cls))
    plt.xlabel("Feature 1 (scaled)")
    plt.ylabel("Feature 2 (scaled)")
    plt.title(name)
    plt.legend()
    plt.show()
for name, w, b in [("BGD", w1, b1), ("SGD", w2, b2)]:
    if len(w) == 2:
        plot_boundary(X_train, Y_train, lambda G: (predict(G, w, b) >= 0.5).astype(int), name)
    elif len(w) == 1 and w[0] != 0:
        plt.figure()
        plt.scatter(X_train[:, 0], Y_train)
        plt.axvline(-b/w[0], label="Decision boundary")
        plt.title(name)
        plt.legend()
        plt.show()
plt.figure()
plt.plot(h1, label="BGD")
plt.plot(h2, label="SGD")
plt.xlabel("Epoch")
plt.ylabel("Binary cross-entropy")
plt.legend()
plt.show()
