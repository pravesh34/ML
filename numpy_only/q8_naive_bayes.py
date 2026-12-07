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

def categorical_NB(X, Y, query):
    scores = {}
    for cls in np.unique(Y).tolist():
        in_class = Y == cls
        count = in_class.sum()
        p = np.log(count/len(Y))
        for j in range(len(query)):
            vocab = len(np.unique(X[:, j]))
            matches = np.sum(in_class & (X[:, j] == query[j]))
            # Laplace smoothing, including an unseen category.
            p += np.log((matches+1)/(count+vocab+1))
        scores[cls] = p
    return max(scores, key=scores.get)

def gaussian_NB(X, Y, query):
    scores = {}
    for cls in np.unique(Y).tolist():
        rows = X[Y == cls]
        mean = rows.mean(axis=0)
        var = np.maximum(rows.var(axis=0), 1e-8)
        p = np.log(len(rows)/len(Y))
        p -= 0.5*np.sum(np.log(2*np.pi*var) + (query-mean)**2/var)
        scores[cls] = p
    return max(scores, key=scores.get)

# Save test predictions for the metrics at the end.
results = []

CSV_PATH = ""          # e.g. "data.csv"; blank uses X and Y below
TEST_CSV = ""          # optional labeled or unlabeled test CSV
TARGET = None          # e.g. "Species"; None means final training column
FEATURES = None        # e.g. ["Glucose", "BMI"]; None means all except target/Id

X = np.array([["Sunny", "Warm", "Strong"], ["Sunny", "Cold", "Strong"],
              ["Rainy", "Warm", "Weak"], ["Sunny", "Warm", "Weak"],
              ["Rainy", "Cold", "Strong"], ["Sunny", "Cold", "Weak"]])
Y = ["Yes", "Yes", "No", "Yes", "No", "Yes"]

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=False, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=False)
Y_train = np.array(Y_train)

# Automatically choose Gaussian for numeric data, categorical otherwise.
try:
    a = X_train.astype(float)
except (ValueError, TypeError):
    P = [categorical_NB(X_train, Y_train, x) for x in X_test]
    results.append(("Categorical Naive Bayes", P))
else:
    t = X_test.astype(float)
    P = [gaussian_NB(a, Y_train, x) for x in t]
    results.append(("Gaussian Naive Bayes", P))

for name, P in results:
    report(name, Y_test, P)
