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

def generalize(h, x):
    return np.where(h == x, h, "?")

def covers(h, x):
    return h is not None and bool(np.all((h == "?") | (h == x)))

def find_s(X, Y, positive):
    h = None
    for x, y in zip(X, Y):
        if y == positive:
            h = x.copy() if h is None else generalize(h, x)
    return h

CSV_PATH = ""          # e.g. "data.csv"; blank uses X and Y below
TARGET = None
FEATURES = None
POSITIVE = "Yes"
X = np.array([["Sunny", "Warm", "Strong"], ["Sunny", "Cold", "Strong"],
              ["Rainy", "Warm", "Weak"], ["Sunny", "Warm", "Weak"],
              ["Rainy", "Cold", "Strong"], ["Sunny", "Cold", "Weak"]])
Y = ["Yes", "Yes", "No", "Yes", "No", "Yes"]
if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)
POSITIVE = "versicolor"

h = find_s(X, Y, POSITIVE)
print("Hypothesis:", None if h is None else tuple(h.tolist()))

# Score the hypothesis on the training examples.
NEGATIVE = next((y for y in Y if y != POSITIVE), "No")
P = [POSITIVE if covers(h, x) else NEGATIVE for x in X]
report("Find-S (training examples)", Y, P)
