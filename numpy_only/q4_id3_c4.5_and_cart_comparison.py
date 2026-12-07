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
def majority(Y):
    # Most common label; ties go to the label seen first.
    values, first, counts = np.unique(np.asarray(Y), return_index=True, return_counts=True)
    best = np.flatnonzero(counts == counts.max())
    return values[best[np.argmin(first[best])]].item()

def impurity(Y, method):
    _, counts = np.unique(Y, return_counts=True)
    p = counts/len(Y)
    if method == "cart":
        return 1 - np.sum(p*p)
    return -np.sum(p*np.log2(p))

def branch(x, j, rule, value):
    if rule == "multi":
        return x[j]
    if rule == "number":
        return x[j] <= value
    return x[j] in value

def branch_column(col, rule, value):
    # Same rule as branch(), applied to a whole column at once.
    if rule == "multi":
        return col
    if rule == "number":
        return col.astype(float) <= value
    return np.isin(col, value)

def tree(X, Y, method="cart", depth=5, mtry=None, features=None):
    default = majority(Y)
    if depth == 0 or len(np.unique(Y)) == 1:
        return default
    if features is None:
        features = list(range(X.shape[1]))
    selected = features if mtry is None else random.sample(features, min(mtry, len(features)))
    parent = impurity(Y, method)
    candidates = []
    for j in selected:
        values = np.unique(X[:, j]).tolist()
        if len(values) < 2:
            continue
        numeric = isinstance(values[0], (int, float))
        if method == "id3" or (method == "c45" and not numeric):
            rules = [("multi", None)]
        elif numeric:
            rules = [("number", (a+b)/2) for a,b in zip(values, values[1:])]
        else:
            # CART category subsets; one-vs-rest for wide columns.
            if len(values) > 8:
                rules = [("category", (v,)) for v in values]
            else:
                rules = [("category", tuple(values[k] for k in range(len(values)) if mask & (1 << k)))
                         for mask in range(1, (1 << len(values))-1, 2)]
        for rule, value in rules:
            keys = branch_column(X[:, j], rule, value)
            groups = {key: np.flatnonzero(keys == key) for key in dict.fromkeys(keys.tolist())}
            if len(groups) < 2:
                continue
            gain = parent
            split_info = 0
            for ids in groups.values():
                p = len(ids)/len(Y)
                gain -= p*impurity(Y[ids], method)
                split_info -= p*np.log2(p)
            if gain > 1e-12:
                score = gain/split_info if method == "c45" else gain
                candidates.append((float(score), float(gain), j, rule, value, groups))
    if not candidates:
        return default
    if method == "c45":
        best_gain = {}
        for score, gain, j, rule, value, groups in candidates:
            best_gain[j] = max(gain, best_gain.get(j, 0))
        average = sum(best_gain.values())/len(best_gain)
        candidates = [c for c in candidates if c[1] >= average]
    _, _, j, rule, value, groups = max(candidates, key=lambda c: round(c[0], 10))
    remaining = [k for k in features if k != j] if rule == "multi" else features
    children = {}
    for key, ids in groups.items():
        children[key] = tree(X[ids], Y[ids], method, depth-1, mtry, remaining)
    return (j, rule, value, default, children)

def tree_predict(x, model):
    if not isinstance(model, tuple):
        return model
    j, rule, value, default, children = model
    key = branch(x, j, rule, value)
    if key not in children:
        return default
    return tree_predict(x, children[key])
def convert_columns(X_train, *others):
    # Infer numeric columns using training data only; mixed columns live in an object array.
    numeric = []
    for col in X_train.T:
        try:
            col.astype(float)
            numeric.append(True)
        except (ValueError, TypeError):
            numeric.append(False)
    parts = []
    for part in (X_train,) + others:
        out = np.empty(part.shape, dtype=object)
        for j, is_number in enumerate(numeric):
            out[:, j] = part[:, j].astype(float).tolist() if is_number else part[:, j].tolist()
        parts.append(out)
    return parts

def id3_bins(X_train, X_test):
    # Convert continuous features into low/high categories for ID3.
    cuts = [float(np.mean(col.astype(float))) if isinstance(col[0], float) else None
            for col in X_train.T]
    def transform(X):
        out = X.copy()
        for j, cut in enumerate(cuts):
            if cut is not None:
                out[:, j] = np.where(X[:, j].astype(float) <= cut, "low", "high").tolist()
        return out
    return transform(X_train), transform(X_test)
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
              [5, 6], [6, 5], [6, 6], [7, 5], [7, 6], [5, 7]])
Y = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=False, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=False)

X_train, X_test = convert_columns(X_train, X_test)
Y_train = np.array(Y_train)
for method in ['id3', 'c45', 'cart']:
    a, t = id3_bins(X_train, X_test) if method == "id3" else (X_train, X_test)
    model = tree(a, Y_train, method)
    P = [tree_predict(x, model) for x in t]
    print("Tree:", model)
    results.append((method, P))

for name, P in results:
    report(name, Y_test, P)
