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
for name,classify in models:
    plot_boundary(X_train,Y_train,classify,name)
