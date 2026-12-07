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
import math

def sigmoid(z):
    if z >= 0:
        return 1/(1+math.exp(-z))
    e = math.exp(z)
    return e/(1+e)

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
print("BGD final loss:", h1[-1])
print("SGD final loss:", h2[-1])
for name,w,b in [("BGD",w1,b1),("SGD",w2,b2)]:
    P = [int(predict(x,w,b)>=0.5) for x in X_test]
    results.append((name, P))

for name, P in results:
    report(name, Y_test, P)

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
for name,w,b in [("BGD",w1,b1),("SGD",w2,b2)]:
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
