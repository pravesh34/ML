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

def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)

def predict_prob(x, w, b):
    z = b + sum(w[j] * x[j] for j in range(len(w)))
    return sigmoid(z)

def predict(x, w, b):
    return 1 if predict_prob(x, w, b) >= 0.5 else 0

def loss(X, Y, w, b):
    total = 0
    for x, y in zip(X, Y):
        p = predict_prob(x, w, b)
        p = max(1e-15, min(1-1e-15, p))
        total -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return total / len(X)

def bgd(X, Y, lr=0.1, epochs=500):
    m = len(X[0])
    w = [0.0] * m
    b = 0.0
    n = len(X)
    for _ in range(epochs):
        dw = [0.0] * m
        db = 0.0
        for x, y in zip(X, Y):
            p = predict_prob(x, w, b)
            err = p - y
            for j in range(m):
                dw[j] += err * x[j]
            db += err
        for j in range(m):
            w[j] -= lr * dw[j] / n
        b -= lr * db / n
    return w, b

def sgd(X, Y, lr=0.1, epochs=500):
    m = len(X[0])
    w = [0.0] * m
    b = 0.0
    indices = list(range(len(X)))
    for _ in range(epochs):
        random.shuffle(indices)
        for i in indices:
            x, y = X[i], Y[i]
            p = predict_prob(x, w, b)
            err = p - y
            for j in range(m):
                w[j] -= lr * err * x[j]
            b -= lr * err
    return w, b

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
X_val = scale(list(X_val), [])[0]  # reuse scale function

w1, b1 = bgd(list(X_train), list(Y_train))
w2, b2 = sgd(list(X_train), list(Y_train))

P1 = [predict(x, w1, b1) for x in X_test]
P2 = [predict(x, w2, b2) for x in X_test]

print("BGD Test Accuracy:", accuracy(Y_test, P1))
print("SGD Test Accuracy:", accuracy(Y_test, P2))
