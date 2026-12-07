import csv
import random

def load_data():
    X, Y = [], []
    with open("iris_binary_dataset.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            X.append([float(v) for v in row[:4]])
            Y.append(1 if row[4] == "versicolor" else -1)  # -1, +1 for SVM
    return X, Y

def score(x, w, b):
    return b + sum(w[j] * x[j] for j in range(len(w)))

def svm_sgd(X, Y, lr=0.01, epochs=500, C=1.0):
    m = len(X[0])
    w = [0.0] * m
    b = 0.0
    indices = list(range(len(X)))
    for epoch in range(epochs):
        random.shuffle(indices)
        step = lr / (1 + epoch / 50)
        for i in indices:
            margin = Y[i] * score(X[i], w, b)
            if margin >= 1:
                for j in range(m):
                    w[j] -= step * w[j]
            else:
                for j in range(m):
                    dw = w[j] - C * Y[i] * X[i][j]
                    w[j] -= step * dw
                b += step * C * Y[i]
    return w, b

def predict(x, w, b):
    return 1 if score(x, w, b) >= 0 else -1

def accuracy(Y, P):
    return sum(y == p for y, p in zip(Y, P)) / len(Y)

def scale(X_train, X_test):
    means = []
    stds = []
    for j in range(len(X_train[0])):
        col = [x[j] for x in X_train]
        mean = sum(col) / len(col)
        sd = (sum((v - mean)**2 for v in col) / len(col))**0.5 or 1
        means.append(mean)
        stds.append(sd)
    
    def apply(X):
        for i in range(len(X)):
            for j in range(len(X[i])):
                X[i][j] = (X[i][j] - means[j]) / stds[j]
        return X
    
    return apply(X_train), apply(X_test)

random.seed(42)
X, Y = load_data()

# Convert Y to -1, +1
Y = [1 if y == 1 else -1 for y in Y]

# Split
data = list(zip(X, Y))
random.shuffle(data)
n = len(data)
a = int(0.6 * n)
b = int(0.8 * n)
train = data[:a]
val = data[a:b]
test = data[b:]

X_train, Y_train = zip(*train)
X_val, Y_val = zip(*val)
X_test, Y_test = zip(*test)

X_train, X_test = scale(list(X_train), list(X_test))
X_val = scale(list(X_val), [])[0]

# Tune C
best_C = 1.0
best_acc = 0
for C in [0.01, 0.1, 1, 10, 100]:
    w, b = svm_sgd(list(X_train), list(Y_train), lr=0.02/max(1, C), epochs=400, C=C)
    P = [predict(x, w, b) for x in X_val]
    acc = accuracy(Y_val, P)
    print(f"C={C}, val acc={acc:.3f}")
    if acc > best_acc:
        best_acc = acc
        best_C = C
        best_w, best_b = w, b

print(f"Best C: {best_C}")
P = [predict(x, best_w, best_b) for x in X_test]
print(f"Test Accuracy: {accuracy(Y_test, P):.3f}")
