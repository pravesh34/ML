"""
ML LAB MASTER — 17 INDEPENDENT PROGRAMS
Python standard library + Matplotlib only. No sklearn, pandas or NumPy imports.
Run this file and select A-D or 1-13, or copy one complete BEGIN/END section.
For Q3/Q4/Q6/Q7/Q8/Q9/Q10/Q11, copy the question FIRST, then append
the shared metrics function and the METRICS CALL block at the end of this file.
The question runs without metrics; the appended call prints final scores.
Other questions need neither block. The master menu appends both automatically.
Q1-Q11 include editable example datasets; set CSV_PATH to use a CSV instead.
Q12/Q13 use editable MDP dictionaries. C/D require a CSV by default.
Install Matplotlib if needed: python -m pip install matplotlib
See the appendix at the end for CSV and hardcoded-data instructions.
Copy only the question section, not the master menu. This is a runnable
code collection, not a module to import.
"""

# MASTER MENU ONLY — do not copy this part for an individual question.
print("A Palindrome | B Factorial | C CSV cell | D CSV partition")
print("1 Find-S | 2 Candidate Elimination | 3 ID3 | 4 C4.5/CART")
print("5 Linear | 6 Logistic | 7 KNN | 8 Naive Bayes | 9 SVM")
print("10 Decision boundaries | 11 Ensembles")
print("12 Policy Iteration | 13 Value Iteration")
question = input("Question: ").strip().upper()
if question not in ["A", "B", "C", "D"] + [str(i) for i in range(1, 14)]:
    raise ValueError("Choose A-D or 1-13")

# Run only the selected section; all question blocks below are plain Python.
with open(__file__, encoding="utf-8") as f:
    source = f.read()

code = source.split("\n# ==================== BEGIN QUESTION " + question + ":", 1)[1]
code = code.split("\n", 1)[1]
code = code.split("\n# ==================== END QUESTION " + question + " ", 1)[0]

if question in ["3", "4", "6", "7", "8", "9", "10", "11"]:
    shared = source.split("\n# ==================== BEGIN SHARED METRICS ====================\n", 1)[1]
    shared = shared.split("\n# ==================== END SHARED METRICS ====================", 1)[0]
    evaluation = source.split("\n# ==================== BEGIN METRICS CALL ====================\n", 1)[1]
    evaluation = evaluation.split("\n# ==================== END METRICS CALL ====================", 1)[0]
    code = code + "\n" + shared + "\n" + evaluation

exec(code, {})
raise SystemExit


# ==================== BEGIN QUESTION A: Palindrome ====================

def palindrome(n):
    if n < 0:
        return False
    original = n
    reverse = 0
    while n:
        reverse = reverse*10 + n%10
        n //= 10
    return original == reverse

n = int(input("Enter integer: "))
print(palindrome(n))

# ==================== END QUESTION A ====================


# ==================== BEGIN QUESTION B: Factorial ====================

def factorial(n):
    if n < 0:
        raise ValueError("Use a nonnegative integer")
    result = 1
    for i in range(2, n+1):
        result *= i
    return result

n = int(input("Enter integer: "))
print(factorial(n))

# ==================== END QUESTION B ====================


# ==================== BEGIN QUESTION C: CSV row, column and element ====================

import csv

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, rows

path = input("CSV file: ").strip('"')
header, rows = read_csv(path)
print("Rows:", len(rows), "Columns:", len(header))
i = int(input("Data row (1-based): "))
j = int(input("Column (1-based): "))
if not (1 <= i <= len(rows) and 1 <= j <= len(header)):
    raise ValueError("Invalid row or column")
print(rows[i-1][j-1])

# ==================== END QUESTION C ====================


# ==================== BEGIN QUESTION D: CSV partition ====================

import csv

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, rows

def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

path = input("CSV file: ").strip('"')
header, rows = read_csv(path)
print(header)
j = header.index(input("Column: "))
first = input("First value: ")
second = input("Second value: ")
if first == second:
    raise ValueError("Choose distinct values")
for value, path in [(first, "first.csv"), (second, "second.csv")]:
    subset = [row for row in rows if row[j] == value]
    print(value, len(subset))
    write_csv(path, header, subset)

# ==================== END QUESTION D ====================


# ==================== BEGIN QUESTION 1: Find-S ====================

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
def generalize(h, x):
    return tuple(a if a == b else "?" for a, b in zip(h, x))

def find_s(X, Y, positive):
    h = None
    for x, y in zip(X, Y):
        if y == positive:
            h = tuple(x) if h is None else generalize(h, x)
    return h

CSV_PATH = ""          # e.g. "data.csv"; blank uses X and Y below
TARGET = None
FEATURES = None
POSITIVE = "Yes"
X = [["Sunny", "Warm", "Strong"], ["Sunny", "Cold", "Strong"],
     ["Rainy", "Warm", "Weak"], ["Sunny", "Warm", "Weak"],
     ["Rainy", "Cold", "Strong"], ["Sunny", "Cold", "Weak"]]
Y = ["Yes", "Yes", "No", "Yes", "No", "Yes"]
if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

print("Hypothesis:", find_s(X, Y, POSITIVE))

# ==================== END QUESTION 1 ====================


# ==================== BEGIN QUESTION 2: Candidate Elimination ====================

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
def generalize(h, x):
    return tuple(a if a == b else "?" for a, b in zip(h, x))

def covers(h, x):
    return h is not None and all(a == "?" or a == b for a, b in zip(h, x))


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
            candidates = [tuple(x) if s is None else generalize(s, x) for s in specific]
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
X = [["Sunny", "Warm", "Strong"], ["Sunny", "Cold", "Strong"],
     ["Rainy", "Warm", "Weak"], ["Sunny", "Warm", "Weak"],
     ["Rainy", "Cold", "Strong"], ["Sunny", "Cold", "Weak"]]
Y = ["Yes", "Yes", "No", "Yes", "No", "Yes"]
if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

rows = [(x, y == POSITIVE) for x, y in zip(X, Y)]
domains = [sorted(set(col)) for col in zip(*X)]
S, G = candidate_elimination(rows, domains)
print("Specific:", S)
print("General:", G)

# ==================== END QUESTION 2 ====================


# ==================== BEGIN QUESTION 3: ID3 Decision Tree ====================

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

# Save test predictions for the optional metrics block at the end.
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
for method in ['id3']:
    a, t = id3_bins(X_train, X_test) if method == "id3" else (X_train, X_test)
    model = tree(a, Y_train, method)
    P = [tree_predict(x, model) for x in t]
    print("Tree:", model)
    results.append((method, P))

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 3 ====================


# ==================== BEGIN QUESTION 4: ID3, C4.5 and CART comparison ====================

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

# Save test predictions for the optional metrics block at the end.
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

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 4 ====================


# ==================== BEGIN QUESTION 5: Linear Regression (BGD and SGD) ====================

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
import matplotlib.pyplot as plt

def predict(x, w, b):
    return w*x + b

def cost(X, Y, w, b):
    total = 0
    for i in range(len(X)):
        error = predict(X[i], w, b) - Y[i]
        total += error**2
    return total/len(X)

def BGD(X, Y, lr, epochs):
    w = b = 0
    n = len(X)
    history = []
    for epoch in range(epochs):
        dw = db = 0
        for i in range(n):
            error = predict(X[i], w, b) - Y[i]
            dw += error*X[i]
            db += error
        w -= lr*2*dw/n
        b -= lr*2*db/n
        history.append(cost(X, Y, w, b))
    return w, b, history

def SGD(X, Y, lr, epochs):
    w = b = 0
    history = []
    indices = list(range(len(X)))
    random.seed(42)
    for epoch in range(epochs):
        random.shuffle(indices)
        for i in indices:
            error = predict(X[i], w, b) - Y[i]
            w -= lr*2*error*X[i]
            b -= lr*2*error
        history.append(cost(X, Y, w, b))
    return w, b, history

CSV_PATH = ""
FEATURE = None   # e.g. "Glucose"; None uses first non-target feature
TARGET = None    # e.g. "BMI"; None uses final column
X = [1, 2, 3, 4, 5]
Y = [2, 4, 6, 8, 10]
if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURE = FEATURE or next(h for h in header if h != TARGET and h.lower() != "id")
    X, Y = load_data(CSV_PATH, TARGET, [FEATURE])
    X = [x[0] for x in X]
    Y = [float(y) for y in Y]

# Large X values can make gradient descent diverge.
# Normalize only when needed, then convert slope/intercept to original units.
if max(abs(x) for x in X) > 5:
    mean = sum(X)/len(X)
    sd = (sum((x-mean)**2 for x in X)/len(X))**0.5 or 1
    a = [(x-mean)/sd for x in X]
    w1, b1, h1 = BGD(a, Y, 0.01, 1000)
    w2, b2, h2 = SGD(a, Y, 0.01, 1000)
    w1, w2 = w1/sd, w2/sd
    b1, b2 = b1-w1*mean, b2-w2*mean
else:
    w1, b1, h1 = BGD(X, Y, 0.01, 1000)
    w2, b2, h2 = SGD(X, Y, 0.01, 1000)
print("BGD:", w1, b1)
print("SGD:", w2, b2)
xs = sorted(X)
plt.scatter(X, Y, label="Actual")
plt.plot(xs, [predict(x,w1,b1) for x in xs], label="BGD")
plt.plot(xs, [predict(x,w2,b2) for x in xs], label="SGD")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()
plt.figure()
plt.plot(h1, label="BGD")
plt.plot(h2, label="SGD")
plt.xlabel("Epoch")
plt.ylabel("Cost (MSE)")
plt.legend()
plt.show()

# ==================== END QUESTION 5 ====================


# ==================== BEGIN QUESTION 6: Logistic Regression (BGD and SGD) ====================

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
def fit_scale(X):
    means, stds = [], []
    for j in range(len(X[0])):
        mean = sum(row[j] for row in X)/len(X)
        sd = (sum((row[j]-mean)**2 for row in X)/len(X))**0.5
        means.append(mean)
        stds.append(sd or 1)
    return means, stds

def scale(X, means, stds):
    return [[(x[j]-means[j])/stds[j] for j in range(len(means))] for x in X]
import math

def sigmoid(z):
    if z >= 0:
        return 1/(1+math.exp(-z))
    e = math.exp(z)
    return e/(1+e)

def score(x, w, b):
    z = b
    for j in range(len(w)):
        z += w[j]*x[j]
    return z

def predict(x, w, b):
    return sigmoid(score(x, w, b))

def cost(X, Y, w, b):
    total = 0
    for i in range(len(X)):
        p = predict(X[i], w, b)
        p = max(1e-15, min(1-1e-15, p))
        total -= Y[i]*math.log(p)+(1-Y[i])*math.log(1-p)
    return total/len(X)

def BGD(X, Y, lr, epochs):
    m, n = len(X[0]), len(X)
    w = [0]*m
    b = 0
    history = []
    for epoch in range(epochs):
        dw = [0]*m
        db = 0
        for i in range(n):
            error = predict(X[i], w, b)-Y[i]
            for j in range(m):
                dw[j] += error*X[i][j]
            db += error
        for j in range(m):
            w[j] -= lr*dw[j]/n
        b -= lr*db/n
        history.append(cost(X,Y,w,b))
    return w,b,history

def SGD(X, Y, lr, epochs):
    m = len(X[0])
    w = [0]*m
    b = 0
    history = []
    indices = list(range(len(X)))
    random.seed(42)
    for epoch in range(epochs):
        random.shuffle(indices)
        for i in indices:
            error = predict(X[i], w, b)-Y[i]
            for j in range(m):
                w[j] -= lr*error*X[i][j]
            b -= lr*error
        history.append(cost(X,Y,w,b))
    return w,b,history
import matplotlib.pyplot as plt

def plot_boundary(X, Y, classify, name):
    # Draw a 2D grid without NumPy or meshgrid.
    xmin = min(x[0] for x in X)-0.3
    xmax = max(x[0] for x in X)+0.3
    ymin = min(x[1] for x in X)-0.3
    ymax = max(x[1] for x in X)+0.3
    gx, gy, colors = [], [], []
    for i in range(40):
        for j in range(40):
            x = xmin+(xmax-xmin)*i/39
            y = ymin+(ymax-ymin)*j/39
            gx.append(x)
            gy.append(y)
            colors.append(classify([x,y]))
    plt.figure()
    plt.scatter(gx, gy, c=colors, cmap="coolwarm", marker="s", s=20, alpha=0.2)
    for cls in sorted(set(Y)):
        points = [x for x,y in zip(X,Y) if y == cls]
        plt.scatter([x[0] for x in points], [x[1] for x in points], label=str(cls))
    plt.xlabel("Feature 1 (scaled)")
    plt.ylabel("Feature 2 (scaled)")
    plt.title(name)
    plt.legend()
    plt.show()

# Save test predictions for the optional metrics block at the end.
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
means, stds = fit_scale(X_train)
X_train = scale(X_train, means, stds)
X_val = scale(X_val, means, stds)
X_test = scale(X_test, means, stds)

w1,b1,h1 = BGD(X_train,Y_train,0.1,500)
w2,b2,h2 = SGD(X_train,Y_train,0.1,500)
for name,w,b in [("BGD",w1,b1),("SGD",w2,b2)]:
    P = [int(predict(x,w,b)>=0.5) for x in X_test]
    results.append((name, P))
    if len(w)==2:
        plot_boundary(X_train,Y_train,lambda x:int(predict(x,w,b)>=0.5),name)
    elif len(w)==1 and w[0]!=0:
        plt.figure()
        plt.scatter([x[0] for x in X_train],Y_train)
        plt.axvline(-b/w[0],label="Decision boundary")
        plt.title(name)
        plt.legend()
        plt.show()
plt.figure()
plt.plot(h1,label="BGD")
plt.plot(h2,label="SGD")
plt.xlabel("Epoch")
plt.ylabel("Binary cross-entropy")
plt.legend()
plt.show()

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 6 ====================


# ==================== BEGIN QUESTION 7: K-Nearest Neighbors (KNN) ====================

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
def fit_scale(X):
    means, stds = [], []
    for j in range(len(X[0])):
        mean = sum(row[j] for row in X)/len(X)
        sd = (sum((row[j]-mean)**2 for row in X)/len(X))**0.5
        means.append(mean)
        stds.append(sd or 1)
    return means, stds

def scale(X, means, stds):
    return [[(x[j]-means[j])/stds[j] for j in range(len(means))] for x in X]
def distance(x, y):
    total = 0
    for j in range(len(x)):
        total += (x[j]-y[j])**2
    return total**0.5

def KNN(X, Y, query, k):
    distances = []
    for i in range(len(X)):
        distances.append((distance(X[i],query), Y[i]))
    distances.sort(key=lambda pair:pair[0])
    labels = [label for d,label in distances[:k]]
    return majority(labels)

import matplotlib.pyplot as plt

# Save test predictions for the optional metrics block at the end.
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

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=True)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=True, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=True)
means, stds = fit_scale(X_train)
X_train = scale(X_train, means, stds)
X_val = scale(X_val, means, stds)
X_test = scale(X_test, means, stds)

# For the Iris question set CSV_PATH = "Iris.csv", TARGET = "Species".
ks = [k for k in [1,3,5,7,9,11] if k <= len(X_train)]
accuracies = []
for k in ks:
    P = [KNN(X_train,Y_train,x,k) for x in X_val]
    accuracies.append(sum(y == p for y, p in zip(Y_val, P))/len(Y_val))
best_k = ks[accuracies.index(max(accuracies))]
print("Best k:",best_k)
P = [KNN(X_train,Y_train,x,best_k) for x in X_test]
for y,p in zip(Y_test,P):
    print(y,p,"Unlabeled" if y is None else "Correct" if y==p else "Incorrect")
results.append(("KNN", P))
plt.plot(ks,accuracies,marker="o")
plt.xlabel("K")
plt.ylabel("Validation accuracy")
plt.show()

# Add irrelevant features and measure validation accuracy.
random.seed(89)
a = [x+[random.random() for _ in range(32)] for x in X_train]
t = [x+[random.random() for _ in range(32)] for x in X_val]
d = len(X_train[0])
counts = [d,d+4,d+8,d+16,d+32]
scores = []
for n in counts:
    P = [KNN([x[:n] for x in a],Y_train,x[:n],best_k) for x in t]
    scores.append(sum(y == p for y, p in zip(Y_val, P))/len(Y_val))
print("Feature-count experiment:",list(zip(counts,scores)))
plt.figure()
plt.plot(counts,scores,marker="o")
plt.xlabel("Number of features")
plt.ylabel("Validation accuracy")
plt.show()

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 7 ====================


# ==================== BEGIN QUESTION 8: Naive Bayes ====================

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
import math

def categorical_NB(X, Y, query):
    scores = {}
    for cls in sorted(set(Y)):
        count = Y.count(cls)
        p = math.log(count/len(Y))
        for j in range(len(query)):
            vocab = set(row[j] for row in X)
            matches = 0
            for i in range(len(X)):
                if Y[i]==cls and X[i][j]==query[j]:
                    matches += 1
            # Laplace smoothing, including an unseen category.
            p += math.log((matches+1)/(count+len(vocab)+1))
        scores[cls] = p
    return max(scores,key=scores.get)

def gaussian_NB(X, Y, query):
    scores = {}
    for cls in sorted(set(Y)):
        rows = [X[i] for i in range(len(Y)) if Y[i]==cls]
        p = math.log(len(rows)/len(Y))
        for j in range(len(query)):
            col = [row[j] for row in rows]
            mean = sum(col)/len(col)
            var = max(sum((v-mean)**2 for v in col)/len(col),1e-8)
            p -= 0.5*(math.log(2*math.pi*var)+(query[j]-mean)**2/var)
        scores[cls] = p
    return max(scores,key=scores.get)

# Save test predictions for the optional metrics block at the end.
results = []

CSV_PATH = ""          # e.g. "data.csv"; blank uses X and Y below
TEST_CSV = ""          # optional labeled or unlabeled test CSV
TARGET = None          # e.g. "Species"; None means final training column
FEATURES = None        # e.g. ["Glucose", "BMI"]; None means all except target/Id

X = [["Sunny", "Warm", "Strong"], ["Sunny", "Cold", "Strong"],
     ["Rainy", "Warm", "Weak"], ["Sunny", "Warm", "Weak"],
     ["Rainy", "Cold", "Strong"], ["Sunny", "Cold", "Weak"]]
Y = ["Yes", "Yes", "No", "Yes", "No", "Yes"]

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=False, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=False)

# Automatically choose Gaussian for numeric data, categorical otherwise.
try:
    a = [[float(v) for v in x] for x in X_train]
except (ValueError,TypeError):
    P = [categorical_NB(X_train,Y_train,x) for x in X_test]
    results.append(("Categorical Naive Bayes", P))
else:
    t = [[float(v) for v in x] for x in X_test]
    P = [gaussian_NB(a,Y_train,x) for x in t]
    results.append(("Gaussian Naive Bayes", P))

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 8 ====================


# ==================== BEGIN QUESTION 9: Support Vector Machine (SVM) ====================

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
def fit_scale(X):
    means, stds = [], []
    for j in range(len(X[0])):
        mean = sum(row[j] for row in X)/len(X)
        sd = (sum((row[j]-mean)**2 for row in X)/len(X))**0.5
        means.append(mean)
        stds.append(sd or 1)
    return means, stds

def scale(X, means, stds):
    return [[(x[j]-means[j])/stds[j] for j in range(len(means))] for x in X]
def score(x, w, b):
    z = b
    for j in range(len(w)):
        z += w[j]*x[j]
    return z

def SVM(X, Y, lr, epochs, C):
    # Y contains -1 and +1. Objective: 0.5*||w||^2 + C*mean(hinge).
    m = len(X[0])
    w = [0]*m
    b = 0
    indices = list(range(len(X)))
    random.seed(42)
    for epoch in range(epochs):
        random.shuffle(indices)
        step = lr/(1+epoch/40)
        for i in indices:
            condition = Y[i]*score(X[i],w,b)
            if condition >= 1:
                for j in range(m):
                    w[j] -= step*w[j]
            else:
                for j in range(m):
                    dw = w[j]-C*Y[i]*X[i][j]
                    w[j] -= step*dw
                b += step*C*Y[i]
    return w,b

def svm_predict(x,w,b):
    return 1 if score(x,w,b)>=0 else 0

def tune_svm(X_train,Y_train,X_val,Y_val):
    Cs = [0.01,0.1,1,10,100]
    scores = []
    best = -1
    for C in Cs:
        w,b = SVM(X_train,[2*y-1 for y in Y_train],0.02/max(1,C),400,C)
        P = [svm_predict(x,w,b) for x in X_val]
        acc = sum(y == p for y, p in zip(Y_val, P))/len(Y_val)
        scores.append(acc)
        if acc>best:
            best = acc
            best_C,best_w,best_b = C,w,b
    return best_C,best_w,best_b,Cs,scores

import matplotlib.pyplot as plt

# Save test predictions for the optional metrics block at the end.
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
means, stds = fit_scale(X_train)
X_train = scale(X_train, means, stds)
X_val = scale(X_val, means, stds)
X_test = scale(X_test, means, stds)

C,w,b,Cs,accuracies = tune_svm(X_train,Y_train,X_val,Y_val)
print("Best C:",C)
P = [svm_predict(x,w,b) for x in X_test]
results.append(("SVM", P))
plt.plot(Cs,accuracies,marker="o")
plt.xscale("log")
plt.xlabel("C")
plt.ylabel("Validation accuracy")
plt.show()

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 9 ====================


# ==================== BEGIN QUESTION 10: Decision Boundary Comparison ====================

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
def fit_scale(X):
    means, stds = [], []
    for j in range(len(X[0])):
        mean = sum(row[j] for row in X)/len(X)
        sd = (sum((row[j]-mean)**2 for row in X)/len(X))**0.5
        means.append(mean)
        stds.append(sd or 1)
    return means, stds

def scale(X, means, stds):
    return [[(x[j]-means[j])/stds[j] for j in range(len(means))] for x in X]
import math

def sigmoid(z):
    if z >= 0:
        return 1/(1+math.exp(-z))
    e = math.exp(z)
    return e/(1+e)

def score(x, w, b):
    z = b
    for j in range(len(w)):
        z += w[j]*x[j]
    return z

def predict(x, w, b):
    return sigmoid(score(x, w, b))

def cost(X, Y, w, b):
    total = 0
    for i in range(len(X)):
        p = predict(X[i], w, b)
        p = max(1e-15, min(1-1e-15, p))
        total -= Y[i]*math.log(p)+(1-Y[i])*math.log(1-p)
    return total/len(X)

def BGD(X, Y, lr, epochs):
    m, n = len(X[0]), len(X)
    w = [0]*m
    b = 0
    history = []
    for epoch in range(epochs):
        dw = [0]*m
        db = 0
        for i in range(n):
            error = predict(X[i], w, b)-Y[i]
            for j in range(m):
                dw[j] += error*X[i][j]
            db += error
        for j in range(m):
            w[j] -= lr*dw[j]/n
        b -= lr*db/n
        history.append(cost(X,Y,w,b))
    return w,b,history

def SVM(X, Y, lr, epochs, C):
    # Y contains -1 and +1. Objective: 0.5*||w||^2 + C*mean(hinge).
    m = len(X[0])
    w = [0]*m
    b = 0
    indices = list(range(len(X)))
    random.seed(42)
    for epoch in range(epochs):
        random.shuffle(indices)
        step = lr/(1+epoch/40)
        for i in indices:
            condition = Y[i]*score(X[i],w,b)
            if condition >= 1:
                for j in range(m):
                    w[j] -= step*w[j]
            else:
                for j in range(m):
                    dw = w[j]-C*Y[i]*X[i][j]
                    w[j] -= step*dw
                b += step*C*Y[i]
    return w,b

def svm_predict(x,w,b):
    return 1 if score(x,w,b)>=0 else 0

def tune_svm(X_train,Y_train,X_val,Y_val):
    Cs = [0.01,0.1,1,10,100]
    scores = []
    best = -1
    for C in Cs:
        w,b = SVM(X_train,[2*y-1 for y in Y_train],0.02/max(1,C),400,C)
        P = [svm_predict(x,w,b) for x in X_val]
        acc = sum(y == p for y, p in zip(Y_val, P))/len(Y_val)
        scores.append(acc)
        if acc>best:
            best = acc
            best_C,best_w,best_b = C,w,b
    return best_C,best_w,best_b,Cs,scores
def distance(x, y):
    total = 0
    for j in range(len(x)):
        total += (x[j]-y[j])**2
    return total**0.5

def KNN(X, Y, query, k):
    distances = []
    for i in range(len(X)):
        distances.append((distance(X[i],query), Y[i]))
    distances.sort(key=lambda pair:pair[0])
    labels = [label for d,label in distances[:k]]
    return majority(labels)
def gini(Y):
    total = 0
    for cls in set(Y):
        p = Y.count(cls)/len(Y)
        total += p*p
    return 1-total

def CART(X,Y,depth=5,mtry=None):
    if depth==0 or len(set(Y))==1:
        return majority(Y)
    features = list(range(len(X[0])))
    if mtry is not None:
        features = random.sample(features,mtry)
    best_gain = 0
    best = None
    parent = gini(Y)
    for j in features:
        values = sorted(set(x[j] for x in X))
        for a,b in zip(values,values[1:]):
            threshold = (a+b)/2
            left = [i for i in range(len(X)) if X[i][j]<=threshold]
            right = [i for i in range(len(X)) if X[i][j]>threshold]
            if not left or not right:
                continue
            gain = parent-(len(left)*gini([Y[i] for i in left])+len(right)*gini([Y[i] for i in right]))/len(Y)
            if gain>best_gain+1e-12:
                best_gain = gain
                best = j,threshold,left,right
    if best is None:
        return majority(Y)
    j,t,left,right = best
    L = CART([X[i] for i in left],[Y[i] for i in left],depth-1,mtry)
    R = CART([X[i] for i in right],[Y[i] for i in right],depth-1,mtry)
    return j,t,L,R

def tree_predict(x,tree):
    if not isinstance(tree,tuple):
        return tree
    j,t,L,R = tree
    if x[j]<=t:
        return tree_predict(x,L)
    return tree_predict(x,R)
import matplotlib.pyplot as plt

def plot_boundary(X, Y, classify, name):
    # Draw a 2D grid without NumPy or meshgrid.
    xmin = min(x[0] for x in X)-0.3
    xmax = max(x[0] for x in X)+0.3
    ymin = min(x[1] for x in X)-0.3
    ymax = max(x[1] for x in X)+0.3
    gx, gy, colors = [], [], []
    for i in range(40):
        for j in range(40):
            x = xmin+(xmax-xmin)*i/39
            y = ymin+(ymax-ymin)*j/39
            gx.append(x)
            gy.append(y)
            colors.append(classify([x,y]))
    plt.figure()
    plt.scatter(gx, gy, c=colors, cmap="coolwarm", marker="s", s=20, alpha=0.2)
    for cls in sorted(set(Y)):
        points = [x for x,y in zip(X,Y) if y == cls]
        plt.scatter([x[0] for x in points], [x[1] for x in points], label=str(cls))
    plt.xlabel("Feature 1 (scaled)")
    plt.ylabel("Feature 2 (scaled)")
    plt.title(name)
    plt.legend()
    plt.show()

# Save test predictions for the optional metrics block at the end.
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
means, stds = fit_scale(X_train)
X_train = scale(X_train, means, stds)
X_val = scale(X_val, means, stds)
X_test = scale(X_test, means, stds)

if len(X_train[0])!=2:
    raise ValueError("Select exactly two numeric features in FEATURES")
w1,b1,_ = BGD(X_train,Y_train,0.1,500)
C,w2,b2,_,_ = tune_svm(X_train,Y_train,X_val,Y_val)
ks = [k for k in [1,3,5,7,9] if k<=len(X_train)]
best_acc = -1
for candidate in ks:
    P = [KNN(X_train,Y_train,x,candidate) for x in X_val]
    acc = sum(y == p for y, p in zip(Y_val, P))/len(Y_val)
    if acc > best_acc:
        best_acc = acc
        k = candidate
model = CART(X_train,Y_train)
models = [("Logistic",lambda x:int(predict(x,w1,b1)>=0.5)),
          ("SVM",lambda x:svm_predict(x,w2,b2)),
          ("KNN",lambda x:KNN(X_train,Y_train,x,k)),
          ("Decision Tree",lambda x:tree_predict(x,model))]
for name,classify in models:
    P = [classify(x) for x in X_test]
    results.append((name, P))
    plot_boundary(X_train,Y_train,classify,name)

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 10 ====================


# ==================== BEGIN QUESTION 11: Decision Tree, Bagging, Random Forest and AdaBoost ====================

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
def gini(Y):
    total = 0
    for cls in set(Y):
        p = Y.count(cls)/len(Y)
        total += p*p
    return 1-total

def CART(X,Y,depth=5,mtry=None):
    if depth==0 or len(set(Y))==1:
        return majority(Y)
    features = list(range(len(X[0])))
    if mtry is not None:
        features = random.sample(features,mtry)
    best_gain = 0
    best = None
    parent = gini(Y)
    for j in features:
        values = sorted(set(x[j] for x in X))
        for a,b in zip(values,values[1:]):
            threshold = (a+b)/2
            left = [i for i in range(len(X)) if X[i][j]<=threshold]
            right = [i for i in range(len(X)) if X[i][j]>threshold]
            if not left or not right:
                continue
            gain = parent-(len(left)*gini([Y[i] for i in left])+len(right)*gini([Y[i] for i in right]))/len(Y)
            if gain>best_gain+1e-12:
                best_gain = gain
                best = j,threshold,left,right
    if best is None:
        return majority(Y)
    j,t,left,right = best
    L = CART([X[i] for i in left],[Y[i] for i in left],depth-1,mtry)
    R = CART([X[i] for i in right],[Y[i] for i in right],depth-1,mtry)
    return j,t,L,R

def tree_predict(x,tree):
    if not isinstance(tree,tuple):
        return tree
    j,t,L,R = tree
    if x[j]<=t:
        return tree_predict(x,L)
    return tree_predict(x,R)
import math

def forest(X,Y,count=15,random_features=False):
    trees = []
    mtry = max(1,int(len(X[0])**0.5)) if random_features else None
    for t in range(count):
        # Bootstrap sampling: choose training rows with replacement.
        ids = [random.randrange(len(X)) for _ in X]
        a = [X[i] for i in ids]
        b = [Y[i] for i in ids]
        trees.append(CART(a,b,mtry=mtry))
    return trees

def forest_predict(x,trees):
    return majority([tree_predict(x,t) for t in trees])

def stump(x,j,t,d):
    return d if x[j]>t else -d

def AdaBoost(X,Y,rounds=15):
    n = len(X)
    weights = [1/n]*n
    models = []
    for r in range(rounds):
        best_error = float("inf")
        best = None
        for j in range(len(X[0])):
            values = sorted(set(x[j] for x in X))
            thresholds = [values[0]-1]+[(a+b)/2 for a,b in zip(values,values[1:])]+[values[-1]]
            for t in thresholds:
                for d in [-1,1]:
                    P = [stump(x,j,t,d) for x in X]
                    error = sum(weights[i] for i in range(n) if P[i]!=Y[i])
                    if error<best_error:
                        best_error = error
                        best = j,t,d,P
        if best_error>=0.5:
            break
        j,t,d,P = best
        e = max(best_error,1e-12)
        alpha = 0.5*math.log((1-e)/e)
        models.append((alpha,j,t,d))
        if best_error==0:
            break
        for i in range(n):
            weights[i] *= math.exp(-alpha*Y[i]*P[i])
        total = sum(weights)
        weights = [w/total for w in weights]
    return models

def boost_predict(x,models,default):
    if not models:
        return default
    score = sum(alpha*stump(x,j,t,d) for alpha,j,t,d in models)
    return int(score>=0)

# Save test predictions for the optional metrics block at the end.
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

random.seed(42)
tree = CART(X_train,Y_train)
bagging = forest(X_train,Y_train,15)
random_forest = forest(X_train,Y_train,15,True)
boost = AdaBoost(X_train,[2*y-1 for y in Y_train])
models = [("Decision Tree",lambda x:tree_predict(x,tree)),
          ("Bagging",lambda x:forest_predict(x,bagging)),
          ("Random Forest",lambda x:forest_predict(x,random_forest)),
          ("AdaBoost",lambda x:boost_predict(x,boost,majority(Y_train)))]
for name,classify in models:
    P = [classify(x) for x in X_test]
    results.append((name, P))
# Compare test metrics. Ensembles may improve accuracy or stability,
# but are not guaranteed to beat a single tree on every dataset.

# To print final scores, append SHARED METRICS and METRICS CALL below.

# ==================== END QUESTION 11 ====================


# ==================== BEGIN QUESTION 12: Policy Iteration (Reinforcement Learning) ====================


def action_value(mdp, state, action, values, gamma):
    total = 0.0
    for probability, next_state, reward in mdp[state][action]:
        total += probability * (reward + gamma * values[next_state])
    return total


def policy_evaluation(mdp, policy, values, gamma, theta):
    while True:
        delta = 0.0
        for state in mdp:
            if state not in policy:
                continue
            old = values[state]
            values[state] = action_value(mdp, state, policy[state], values, gamma)
            delta = max(delta, abs(old - values[state]))
        if delta < theta:
            return values


def policy_iteration(mdp, gamma=0.9, theta=1e-8):
    values = {state: 0.0 for state in mdp}
    policy = {state: next(iter(actions)) for state, actions in mdp.items() if actions}

    while True:
        # Evaluate the current policy.
        values = policy_evaluation(mdp, policy, values, gamma, theta)
        stable = True

        # Improve the policy by choosing the best action in each state.
        for state in policy:
            old_action = policy[state]
            best_action = old_action
            best_value = action_value(mdp, state, old_action, values, gamma)
            for action in mdp[state]:
                q = action_value(mdp, state, action, values, gamma)
                if q > best_value + theta:
                    best_action, best_value = action, q
            policy[state] = best_action
            if best_action != old_action:
                stable = False

        if stable:
            return values, policy


# Each transition is (probability, next state, immediate reward).
# An empty action dictionary denotes a terminal state (value = 0).
# Edit this dictionary to match the MDP given in the question.
mdp = {
    "S0": {
        "Right": [(1.0, "S1", 0)],
        "Exit": [(1.0, "Goal", 2)]
    },
    "S1": {
        "Left": [(1.0, "S0", 0)],
        "Exit": [(1.0, "Goal", 10)]
    },
    "Goal": {}
}

gamma = float(input("Discount factor [0.9]: ").strip() or "0.9")
if not 0 <= gamma < 1:
    raise ValueError("Discount factor must be in [0, 1)")

values, policy = policy_iteration(mdp, gamma)

print("Optimal state values and policy:")
for state in mdp:
    print(state, "V =", round(values[state], 6),
          "Action =", policy.get(state, "Terminal"))


# ==================== END QUESTION 12 ====================


# ==================== BEGIN QUESTION 13: Value Iteration (Reinforcement Learning) ====================


def action_value(mdp, state, action, values, gamma):
    total = 0.0
    for probability, next_state, reward in mdp[state][action]:
        total += probability * (reward + gamma * values[next_state])
    return total


def value_iteration(mdp, gamma=0.9, theta=1e-8):
    values = {state: 0.0 for state in mdp}

    # Bellman optimality updates until values converge.
    while True:
        delta = 0.0
        for state, actions in mdp.items():
            if not actions:
                continue
            old = values[state]
            values[state] = max(action_value(mdp, state, action, values, gamma)
                                for action in actions)
            delta = max(delta, abs(old - values[state]))
        if delta < theta:
            break

    # Extract the greedy policy using the converged values.
    policy = {}
    for state, actions in mdp.items():
        if actions:
            policy[state] = max(actions, key=lambda action:
                                action_value(mdp, state, action, values, gamma))

    return values, policy


# Each transition is (probability, next state, immediate reward).
# An empty action dictionary denotes a terminal state (value = 0).
# Edit this dictionary to match the MDP given in the question.
mdp = {
    "S0": {
        "Right": [(1.0, "S1", 0)],
        "Exit": [(1.0, "Goal", 2)]
    },
    "S1": {
        "Left": [(1.0, "S0", 0)],
        "Exit": [(1.0, "Goal", 10)]
    },
    "Goal": {}
}

gamma = float(input("Discount factor [0.9]: ").strip() or "0.9")
if not 0 <= gamma < 1:
    raise ValueError("Discount factor must be in [0, 1)")

values, policy = value_iteration(mdp, gamma)

print("Optimal state values and policy:")
for state in mdp:
    print(state, "V =", round(values[state], 6),
          "Action =", policy.get(state, "Terminal"))


# ==================== END QUESTION 13 ====================


# ==================== APPENDIX: EDITING DATA ====================
# Q1-Q11: copy the entire question into a new file. Edit X and Y near the bottom.
# For CSV: set CSV_PATH = "data.csv", TARGET = "Class", FEATURES = ["X1", "X2"].
# None uses the final target column and all other columns except Id.
# TEST_CSV (where present) can be a separate CSV with the same feature names.
# Leave TEST_CSV blank for the automatic split. Use enough rows per class
# (at least 3 for train/validation/test and 2 for train/test; more is better).
# Numeric algorithms need numeric features and no missing values.
# Q5 uses 1D X; Q10 exactly two columns; Q6/Q9/Q10/Q11 use two classes.
# Q1/Q2 need categorical inputs and the correct POSITIVE label.
# Q3/Q4 accept numeric or categorical features; Q8 chooses NB variant.
# Q12/Q13: edit the MDP dictionary directly; terminal state has no actions.
# Examples below are comments; copy just the relevant lines into your question.
#
# Single feature (Q5):
# X = [1, 2, 3, 4, 5]
# Y = [2, 4, 6, 8, 10]
#
# Multiple numeric features (Q6/Q7/Q8/Q9/Q10/Q11):
# X = [[1,2], [2,1], [2,2], [3,1], [3,2], [1,3],
#      [5,6], [6,5], [6,6], [7,5], [7,6], [5,7]]
# Y = [0,0,0,0,0,0,1,1,1,1,1,1]
#
# Categorical features (Q1/Q2/Q3/Q4/Q8):
# X = [["Sunny","Warm"], ["Sunny","Cold"], ["Rainy","Warm"],
#      ["Sunny","Warm"], ["Rainy","Cold"], ["Sunny","Cold"]]
# Y = ["Yes","Yes","No","Yes","No","Yes"]
#
# To use hardcoded data in C/D instead of reading a CSV, replace:
#     header, rows = read_csv(path)
# with:
#     header = ["X1", "X2", "Class"]
#     rows = [["1","2","0"], ["5","6","1"]]
# Also delete the CSV-path input line; keep D's output write_csv calls.
# ==================== END APPENDIX ====================


# ==================== BEGIN SHARED METRICS ====================
# Paste this entire block AFTER the copied question (Q3, Q4, Q6-Q11).
# Then paste the METRICS CALL block immediately below it.
# Y = actual class labels; P = predicted class labels.
# Returns: accuracy, macro precision, macro recall, macro F1-score.
# Example: acc, pre, rec, f1 = metrics(Y_test, P)
# Each question saves (model name, predictions) in results.
# For one labeled prediction list you can also use print(metrics(Y_test, P)).
# For KNN use results[0][1] for test predictions; P is reused in validation.
# Q5 uses its own regression loss; Q12 and Q13 do not need this block.

def metrics(Y, P):
    labels = sorted(set(Y + P))
    accuracy = sum(y == p for y, p in zip(Y, P))/len(Y)
    precision = recall = f1 = 0
    for cls in labels:
        TP = FP = FN = 0
        for y, p in zip(Y, P):
            if y == cls and p == cls:
                TP += 1
            elif y != cls and p == cls:
                FP += 1
            elif y == cls and p != cls:
                FN += 1
        pre = TP/(TP+FP) if TP+FP else 0
        rec = TP/(TP+FN) if TP+FN else 0
        precision += pre
        recall += rec
        f1 += 2*pre*rec/(pre+rec) if pre+rec else 0
    n = len(labels)
    return accuracy, precision/n, recall/n, f1/n

# ==================== END SHARED METRICS ====================


# ==================== BEGIN METRICS CALL ====================
# Paste this after the shared metrics function to evaluate all saved models.
for name, P in results:
    print(name)
    print("Predictions:", P)
    actual = [y for y in Y_test if y is not None]
    predicted = [p for y, p in zip(Y_test, P) if y is not None]
    if actual:
        print("Accuracy, macro precision, recall, F1:", metrics(actual, predicted))
    else:
        print("No test labels; metrics cannot be calculated.")
# ==================== END METRICS CALL ====================
