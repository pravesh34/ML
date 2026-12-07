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

def split_data(X, Y, tune=False, separate_test=False):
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
    def subset(indices):
        return [X[i] for i in indices], [Y[i] for i in indices]
    return subset(train), subset(val), subset(test)
def majority(Y):
    counts = {}
    for y in Y:
        counts[y] = counts.get(y, 0) + 1
    return max(counts, key=counts.get)
import math

def impurity(Y, method):
    counts = {}
    for y in Y:
        counts[y] = counts.get(y, 0) + 1
    p = [n/len(Y) for n in counts.values()]
    if method == "cart":
        return 1-sum(v*v for v in p)
    return -sum(v*math.log2(v) for v in p)

def branch(x, j, rule, value):
    if rule == "multi":
        return x[j]
    if rule == "number":
        return x[j] <= value
    return x[j] in value

def tree(X, Y, method="cart", depth=5, mtry=None, features=None):
    default = majority(Y)
    if depth == 0 or len(set(Y)) == 1:
        return default
    if features is None:
        features = list(range(len(X[0])))
    selected = features if mtry is None else random.sample(features, min(mtry, len(features)))
    parent = impurity(Y, method)
    candidates = []
    for j in selected:
        values = sorted(set(x[j] for x in X))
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
            groups = {}
            for i in range(len(X)):
                key = branch(X[i], j, rule, value)
                groups.setdefault(key, []).append(i)
            if len(groups) < 2:
                continue
            gain = parent
            split_info = 0
            for ids in groups.values():
                p = len(ids)/len(Y)
                gain -= p*impurity([Y[i] for i in ids], method)
                split_info -= p*math.log2(p)
            if gain > 1e-12:
                score = gain/split_info if method == "c45" else gain
                candidates.append((score, gain, j, rule, value, groups))
    if not candidates:
        return default
    if method == "c45":
        best_gain = {}
        for score, gain, j, rule, value, groups in candidates:
            best_gain[j] = max(gain, best_gain.get(j, 0))
        average = sum(best_gain.values())/len(best_gain)
        candidates = [c for c in candidates if c[1] >= average]
    _, _, j, rule, value, groups = max(candidates, key=lambda c: c[0])
    remaining = [k for k in features if k != j] if rule == "multi" else features
    children = {}
    for key, ids in groups.items():
        children[key] = tree([X[i] for i in ids], [Y[i] for i in ids],
                             method, depth-1, mtry, remaining)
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
    # Infer numeric columns using training data only.
    numeric = []
    for col in zip(*X_train):
        try:
            [float(v) for v in col]
            numeric.append(True)
        except (ValueError, TypeError):
            numeric.append(False)
    return [[[float(v) if numeric[j] else v for j,v in enumerate(x)] for x in part]
            for part in (X_train,) + others]

def id3_bins(X_train, X_test):
    # Convert continuous features into low/high categories for ID3.
    cuts = [sum(col)/len(col) if isinstance(col[0], (int,float)) else None
            for col in zip(*X_train)]
    def transform(X):
        return [[("low" if v <= cuts[j] else "high") if cuts[j] is not None else v
                 for j,v in enumerate(x)] for x in X]
    return transform(X_train), transform(X_test)
def metrics(Y, P):
    # Per-class confusion counts (TP, FP, TN, FN) plus accuracy and macro precision/recall/F1.
    labels = sorted(set(Y + P))
    counts = {}
    precision = recall = f1 = 0
    for cls in labels:
        TP = FP = TN = FN = 0
        for y, p in zip(Y, P):
            if y == cls and p == cls:
                TP += 1
            elif y != cls and p == cls:
                FP += 1
            elif y == cls and p != cls:
                FN += 1
            else:
                TN += 1
        counts[cls] = (TP, FP, TN, FN)
        pre = TP/(TP+FP) if TP+FP else 0
        rec = TP/(TP+FN) if TP+FN else 0
        precision += pre
        recall += rec
        f1 += 2*pre*rec/(pre+rec) if pre+rec else 0
    accuracy = sum(y == p for y, p in zip(Y, P))/len(Y)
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

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=False, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=False)

X_train, X_test = convert_columns(X_train, X_test)
for method in ['id3', 'c45', 'cart']:
    a, t = id3_bins(X_train, X_test) if method == "id3" else (X_train, X_test)
    model = tree(a, Y_train, method)
    P = [tree_predict(x, model) for x in t]
    print("Tree:", model)
    results.append((method, P))

for name, P in results:
    report(name, Y_test, P)
