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
print("Validation accuracy by k:", list(zip(ks, accuracies)))
print("Best k:",best_k)
P = [KNN(X_train,Y_train,x,best_k) for x in X_test]
for y,p in zip(Y_test,P):
    print(y,p,"Unlabeled" if y is None else "Correct" if y==p else "Incorrect")
results.append(("KNN", P))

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

for name, P in results:
    report(name, Y_test, P)

import matplotlib.pyplot as plt

plt.plot(ks,accuracies,marker="o")
plt.xlabel("K")
plt.ylabel("Validation accuracy")
plt.show()
plt.figure()
plt.plot(counts,scores,marker="o")
plt.xlabel("Number of features")
plt.ylabel("Validation accuracy")
plt.show()
