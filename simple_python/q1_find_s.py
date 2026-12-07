import csv
import random

# Load iris dataset (versicolor=1, virginica=0)
def load_data():
    X, Y = [], []
    with open("iris_binary_dataset.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            X.append([float(v) for v in row[:4]])
            Y.append(1 if row[4] == "versicolor" else 0)
    return X, Y

def generalize(h, x):
    return tuple(a if a == b else "?" for a, b in zip(h, x))

def find_s(X, Y, positive=1):
    h = None
    for x, y in zip(X, Y):
        if y == positive:
            h = tuple(x) if h is None else generalize(h, x)
    return h

def covers(h, x):
    return all(a == "?" or a == b for a, b in zip(h, x))

random.seed(42)
X, Y = load_data()

# Shuffle and split 60/20/20
data = list(zip(X, Y))
random.shuffle(data)
n = len(data)
a = int(0.6 * n)
b = int(0.8 * n)

train = data[:a]
val = data[a:b]
test = data[b:]

X_train, Y_train = zip(*train)
X_test, Y_test = zip(*test)

h = find_s(X_train, Y_train, positive=1)
print("Hypothesis:", h)

# Evaluate on test
P = [1 if covers(h, x) else 0 for x in X_test]

TP = TN = FP = FN = 0
for y, p in zip(Y_test, P):
    if y == 1 and p == 1: TP += 1
    elif y == 0 and p == 0: TN += 1
    elif y == 0 and p == 1: FP += 1
    else: FN += 1

acc = (TP + TN) / len(Y_test)
pre = TP / (TP + FP) if TP + FP else 0
rec = TP / (TP + FN) if TP + FN else 0
f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0

print("TP:", TP, "TN:", TN, "FP:", FP, "FN:", FN)
print("Accuracy:", acc)
print("Precision:", pre)
print("Recall:", rec)
print("F1:", f1)
