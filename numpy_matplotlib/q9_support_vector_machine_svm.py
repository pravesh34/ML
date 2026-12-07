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

def SVM(X, Y, lr, epochs, C):
    # Y contains -1 and +1. Objective: 0.5*||w||^2 + C*mean(hinge).
    w = np.zeros(X.shape[1])
    b = 0.0
    indices = list(range(len(X)))
    random.seed(42)
    for epoch in range(epochs):
        random.shuffle(indices)
        step = lr/(1+epoch/40)
        for i in indices:
            if Y[i]*score(X[i], w, b) >= 1:
                w = w - step*w
            else:
                w = w - step*(w - C*Y[i]*X[i])
                b = b + step*C*Y[i]
    return w, b

def svm_predict(X, w, b):
    return (score(X, w, b) >= 0).astype(int)

def tune_svm(X_train, Y_train, X_val, Y_val):
    Cs = [0.01, 0.1, 1, 10, 100]
    scores = []
    best = -1
    for C in Cs:
        w, b = SVM(X_train, 2*Y_train-1, 0.02/max(1, C), 400, C)
        acc = float(np.mean(svm_predict(X_val, w, b) == Y_val))
        scores.append(acc)
        if acc > best:
            best = acc
            best_C, best_w, best_b = C, w, b
    return best_C, best_w, best_b, Cs, scores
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

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=True, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=True)
    Y_test = [classes.index(y) if y is not None else None for y in Y_test]
Y_train, Y_val = np.array(Y_train), np.array(Y_val)
means, stds = fit_scale(X_train)
X_train = scale(X_train, means, stds)
X_val = scale(X_val, means, stds)
X_test = scale(X_test, means, stds)

C, w, b, Cs, accuracies = tune_svm(X_train, Y_train, X_val, Y_val)
print("Validation accuracy by C:", list(zip(Cs, accuracies)))
print("Best C:", C)
P = svm_predict(X_test, w, b).tolist()
results.append(("SVM", P))

for name, P in results:
    report(name, Y_test, P)

import matplotlib.pyplot as plt

plt.plot(Cs, accuracies, marker="o")
plt.xscale("log")
plt.xlabel("C")
plt.ylabel("Validation accuracy")
plt.show()
