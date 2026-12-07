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

# Hypotheses are tuples; NumPy does the attribute-by-attribute comparisons.
def generalize(h, x):
    h = np.array(h)
    return tuple(np.where(h == x, h, "?").tolist())

def covers(h, x):
    if h is None:
        return False
    h = np.array(h)
    return bool(np.all((h == "?") | (h == np.asarray(x))))


def more_general(g, s):
    return s is None or (g is not None and covers(g, s))


def boundary(items, keep_general):
    unique = list(dict.fromkeys(items))
    if keep_general:
        return [h for h in unique if not any(g != h and more_general(g, h) for g in unique)]
    return [h for h in unique if not any(s != h and more_general(h, s) for s in unique)]


def candidate_elimination(rows, domains):
    specific = [None]
    general = [tuple("?" for values in domains)]
    for x, positive in rows:
        if positive:
            general = [g for g in general if covers(g, x)]
            candidates = [tuple(x.tolist()) if s is None else generalize(s, x) for s in specific]
            specific = boundary([s for s in candidates if any(more_general(g, s)
                                 for g in general)], False)
        else:
            specific = [s for s in specific if not covers(s, x)]
            candidates = []
            for g in general:
                if not covers(g, x):
                    candidates.append(g)
                    continue
                for j, values in enumerate(domains):
                    if g[j] == "?":
                        for value in values:
                            if value != x[j]:
                                h = g[:j] + (value,) + g[j + 1:]
                                candidates.append(h)
                candidates.append(None)
            general = boundary([g for g in candidates if any(more_general(g, s)
                                for s in specific)], True)
    return specific, general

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

rows = [(x, y == POSITIVE) for x, y in zip(X, Y)]
domains = [np.unique(X[:, j]).tolist() for j in range(X.shape[1])]
S, G = candidate_elimination(rows, domains)
print("Specific:", S)
print("General:", G)

# Score on the training examples: positive only when every Specific hypothesis covers it.
NEGATIVE = next((y for y in Y if y != POSITIVE), "No")
P = [POSITIVE if S and all(covers(s, x) for s in S) else NEGATIVE for x in X]
report("Candidate Elimination (training examples)", Y, P)
