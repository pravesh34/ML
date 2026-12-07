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

def gini(Y):
    _, counts = np.unique(Y, return_counts=True)
    p = counts/len(Y)
    return 1 - np.sum(p*p)

def CART(X, Y, depth=5, mtry=None):
    if depth == 0 or len(np.unique(Y)) == 1:
        return majority(Y)
    features = list(range(X.shape[1]))
    if mtry is not None:
        features = random.sample(features, mtry)
    best_gain = 0
    best = None
    parent = gini(Y)
    for j in features:
        values = np.unique(X[:, j])
        for threshold in (values[:-1] + values[1:])/2:
            left = X[:, j] <= threshold
            n_left = left.sum()
            if n_left == 0 or n_left == len(Y):
                continue
            gain = parent - (n_left*gini(Y[left]) + (len(Y)-n_left)*gini(Y[~left]))/len(Y)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best = j, float(threshold), left
    if best is None:
        return majority(Y)
    j, t, left = best
    L = CART(X[left], Y[left], depth-1, mtry)
    R = CART(X[~left], Y[~left], depth-1, mtry)
    return j, t, L, R

def tree_predict(x, tree):
    if not isinstance(tree, tuple):
        return tree
    j, t, L, R = tree
    if x[j] <= t:
        return tree_predict(x, L)
    return tree_predict(x, R)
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

def forest(X, Y, count=15, random_features=False):
    trees = []
    mtry = max(1, int(X.shape[1]**0.5)) if random_features else None
    for t in range(count):
        # Bootstrap sampling: choose training rows with replacement.
        ids = [random.randrange(len(X)) for _ in X]
        trees.append(CART(X[ids], Y[ids], mtry=mtry))
    return trees

def forest_predict(x, trees):
    return majority([tree_predict(x, t) for t in trees])

def stump(X, j, t, d):
    return np.where(X[:, j] > t, d, -d)

def AdaBoost(X, Y, rounds=15):
    n = len(X)
    weights = np.full(n, 1/n)
    models = []
    for r in range(rounds):
        best_error = float("inf")
        best = None
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            thresholds = np.concatenate([[values[0]-1], (values[:-1]+values[1:])/2, [values[-1]]])
            for t in thresholds:
                for d in [-1, 1]:
                    P = stump(X, j, t, d)
                    error = weights[P != Y].sum()
                    if error < best_error - 1e-12:
                        best_error = error
                        best = j, float(t), d, P
        if best_error >= 0.5:
            break
        j, t, d, P = best
        e = max(best_error, 1e-12)
        alpha = 0.5*np.log((1-e)/e)
        models.append((alpha, j, t, d))
        if best_error == 0:
            break
        weights = weights*np.exp(-alpha*Y*P)
        weights = weights/weights.sum()
    return models

def boost_predict(X, models, default):
    if not models:
        return np.full(len(X), default)
    score = sum(alpha*stump(X, j, t, d) for alpha, j, t, d in models)
    return (score >= 0).astype(int)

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

random.seed(42)
tree = CART(X_train, Y_train)
bagging = forest(X_train, Y_train, 15)
random_forest = forest(X_train, Y_train, 15, True)
boost = AdaBoost(X_train, 2*Y_train-1)
# Each classifier takes a matrix of points and returns one label per row.
models = [("Decision Tree", lambda G: np.array([tree_predict(x, tree) for x in G])),
          ("Bagging", lambda G: np.array([forest_predict(x, bagging) for x in G])),
          ("Random Forest", lambda G: np.array([forest_predict(x, random_forest) for x in G])),
          ("AdaBoost", lambda G: boost_predict(G, boost, majority(Y_train)))]
for name, classify in models:
    P = classify(X_test).tolist()
    results.append((name, P))

# Ensembles may improve accuracy or stability,
# but are not guaranteed to beat a single tree on every dataset.
for name, P in results:
    report(name, Y_test, P)
