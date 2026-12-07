import csv
import random

def load_data():
    X, Y = [], []
    with open("iris_binary_dataset.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            X.append([float(row[0])])  # sepal_length
            Y.append(float(row[2]))    # petal_length
    return X, Y

def predict(x, w, b):
    return w * x[0] + b

def mse(X, Y, w, b):
    return sum((predict(x, w, b) - y)**2 for x, y in zip(X, Y)) / len(Y)

def bgd(X, Y, lr=0.01, epochs=1000):
    w = b = 0
    n = len(X)
    for _ in range(epochs):
        dw = db = 0
        for x, y in zip(X, Y):
            err = predict(x, w, b) - y
            dw += err * x[0]
            db += err
        w -= lr * 2 * dw / n
        b -= lr * 2 * db / n
    return w, b

def sgd(X, Y, lr=0.01, epochs=1000):
    w = b = 0
    indices = list(range(len(X)))
    for _ in range(epochs):
        random.shuffle(indices)
        for i in indices:
            x, y = X[i], Y[i]
            err = predict(x, w, b) - y
            w -= lr * 2 * err * x[0]
            b -= lr * 2 * err
    return w, b

random.seed(42)
X, Y = load_data()

# Normalize
mean_x = sum(x[0] for x in X) / len(X)
std_x = (sum((x[0]-mean_x)**2 for x in X) / len(X))**0.5 or 1
mean_y = sum(Y) / len(Y)
std_y = (sum((y-mean_y)**2 for y in Y) / len(Y))**0.5 or 1

X_norm = [[(x[0] - mean_x) / std_x] for x in X]
Y_norm = [(y - mean_y) / std_y for y in Y]

# Split
data = list(zip(X_norm, Y_norm))
random.shuffle(data)
n = len(data)
a = int(0.6 * n)
b = int(0.8 * n)
train = data[:a]
test = data[b:]

X_train, Y_train = zip(*train)
X_test, Y_test = zip(*test)

w1, b1 = bgd(list(X_train), list(Y_train))
w2, b2 = sgd(list(X_train), list(Y_train))

# Convert back to original scale
w1, b1 = w1 * std_y / std_x, b1 * std_y + mean_y - w1 * mean_x
w2, b2 = w2 * std_y / std_x, b2 * std_y + mean_y - w2 * mean_x

print("BGD: w =", w1, "b =", b1, "MSE =", mse(list(X), list(Y), w1, b1))
print("SGD: w =", w2, "b =", b2, "MSE =", mse(list(X), list(Y), w2, b2))
