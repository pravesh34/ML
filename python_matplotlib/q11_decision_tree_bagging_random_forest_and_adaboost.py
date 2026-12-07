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

# Ensembles may improve accuracy or stability,
# but are not guaranteed to beat a single tree on every dataset.
for name, P in results:
    report(name, Y_test, P)
