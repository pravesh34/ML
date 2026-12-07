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

def generalize(h, x):
    return tuple(a if a == b else "?" for a, b in zip(h, x))

def covers(h, x):
    return h is not None and all(a == "?" or a == b for a, b in zip(h, x))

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

h = find_s(X, Y, POSITIVE)
print("Hypothesis:", h)

# Score the hypothesis on the training examples.
NEGATIVE = next((y for y in Y if y != POSITIVE), "No")
P = [POSITIVE if covers(h, x) else NEGATIVE for x in X]
report("Find-S (training examples)", Y, P)
