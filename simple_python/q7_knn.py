import csv
import random
import math

def load_data():
    X, Y = [], []
    with open("iris_binary_dataset.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            X.append([float(v) for v in row[:4]])
            Y.append(1 if row[4] == "versicolor" else 0)
    return X, Y

def euclidean(x, y):
    return math.sqrt(sum((a - b)**2 for a, b in zip(x, y)))

def knn_predict(X_train, Y_train, x, k):
    distances = [(euclidean(x, x_train), y) for x_train, y in zip(X_train, Y_train)]
    distances.sort(key=lambda d: d[0])
    neighbors = [y for _, y in distances[:k]]
    return max(set(neighbors), key=neighbors.count)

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

# Tune k
best_k = 1
best_acc = 0
for k in [1, 3, 5, 7, 9]:
    P = [knn_predict(X_train, Y_train, x, k) for x in X_val]
    acc = accuracy(Y_val, P)
    print(f"k={k}, val acc={acc:.3f}")
    if acc > best_acc:
        best_acc = acc
        best_k = k

print(f"Best k: {best_k}")

P = [knn_predict(X_train, Y_train, x, best_k) for x in X_test]
print(f"Test Accuracy: {accuracy(Y_test, P):.3f}")
