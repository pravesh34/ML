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

def split_data(X, Y, tune=False, separate_test=False):
    # Stratified split: pandas groups the rows by label.
    random.seed(42)
    labels = pd.Series(Y)
    train, val, test = [], [], []
    for label, group in labels.groupby(labels, sort=True):
        indices = group.index.tolist()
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
    df = pd.DataFrame(X)
    means = df.mean().to_numpy()
    stds = df.std(ddof=0).replace(0, 1).to_numpy()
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
    # Confusion matrix with pandas, then per-class TP, FP, TN, FN and macro scores.
    Y = pd.Series(list(Y), name="Actual")
    P = pd.Series(list(P), name="Predicted")
    labels = sorted(set(Y) | set(P))
    matrix = pd.crosstab(Y, P).reindex(index=labels, columns=labels, fill_value=0)
    counts = {}
    precision = recall = f1 = 0
    for cls in labels:
        TP = int(matrix.loc[cls, cls])
        FP = int(matrix[cls].sum()) - TP
        FN = int(matrix.loc[cls].sum()) - TP
        TN = len(Y) - TP - FP - FN
        counts[cls] = (TP, FP, TN, FN)
        pre = TP/(TP+FP) if TP+FP else 0
        rec = TP/(TP+FN) if TP+FN else 0
        precision += pre
        recall += rec
        f1 += 2*pre*rec/(pre+rec) if pre+rec else 0
    accuracy = float((Y == P).mean())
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
