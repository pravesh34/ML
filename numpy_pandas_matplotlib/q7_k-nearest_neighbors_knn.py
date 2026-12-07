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
def majority(Y):
    # Most common label; ties go to the label seen first.
    values, first, counts = np.unique(np.asarray(Y), return_index=True, return_counts=True)
    best = np.flatnonzero(counts == counts.max())
    return values[best[np.argmin(first[best])]].item()
def fit_scale(X):
    df = pd.DataFrame(X)
    means = df.mean().to_numpy()
    stds = df.std(ddof=0).replace(0, 1).to_numpy()
    return means, stds

def scale(X, means, stds):
    return (X - means) / stds
def KNN(X, Y, query, k):
    distances = np.sqrt(((X - query)**2).sum(axis=1))
    nearest = np.argsort(distances, kind="stable")[:k]
    return majority(Y[nearest])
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

X = [[1, 2], [2, 1], [2, 2], [3, 1], [3, 2], [1, 3],
     [5, 6], [6, 5], [6, 6], [7, 5], [7, 6], [5, 7]]
Y = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
X += [[3, 6], [3, 7], [4, 6], [4, 7], [3, 8], [4, 8]]
Y += [2, 2, 2, 2, 2, 2]
X = np.array(X, dtype=float)

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=True)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=True, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=True)
Y_train, Y_val = np.array(Y_train), np.array(Y_val)
means, stds = fit_scale(X_train)
X_train = scale(X_train, means, stds)
X_val = scale(X_val, means, stds)
X_test = scale(X_test, means, stds)

# For the Iris question set CSV_PATH = "Iris.csv", TARGET = "Species".
ks = [k for k in [1,3,5,7,9,11] if k <= len(X_train)]
accuracies = []
for k in ks:
    P = np.array([KNN(X_train, Y_train, x, k) for x in X_val])
    accuracies.append(float(np.mean(P == Y_val)))
best_k = ks[int(np.argmax(accuracies))]
print("Validation accuracy by k:", list(zip(ks, accuracies)))
print("Best k:", best_k)
P = [KNN(X_train, Y_train, x, best_k) for x in X_test]
for y, p in zip(Y_test, P):
    print(y, p, "Unlabeled" if y is None else "Correct" if y == p else "Incorrect")
results.append(("KNN", P))

# Add irrelevant features and measure validation accuracy.
random.seed(89)
a = np.hstack([X_train, np.array([[random.random() for _ in range(32)] for _ in X_train])])
t = np.hstack([X_val, np.array([[random.random() for _ in range(32)] for _ in X_val])])
d = X_train.shape[1]
counts = [d, d+4, d+8, d+16, d+32]
scores = []
for n in counts:
    P = np.array([KNN(a[:, :n], Y_train, x[:n], best_k) for x in t])
    scores.append(float(np.mean(P == Y_val)))
print("Feature-count experiment:", list(zip(counts, scores)))

for name, P in results:
    report(name, Y_test, P)

import matplotlib.pyplot as plt

plt.plot(ks, accuracies, marker="o")
plt.xlabel("K")
plt.ylabel("Validation accuracy")
plt.show()
plt.figure()
plt.plot(counts, scores, marker="o")
plt.xlabel("Number of features")
plt.ylabel("Validation accuracy")
plt.show()
