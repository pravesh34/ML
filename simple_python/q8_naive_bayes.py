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

def gaussian_nb_train(X, Y):
    classes = sorted(set(Y))
    params = {}
    for cls in classes:
        rows = [X[i] for i in range(len(Y)) if Y[i] == cls]
        prior = len(rows) / len(Y)
        means = []
        vars_ = []
        for j in range(len(X[0])):
            col = [row[j] for row in rows]
            mean = sum(col) / len(col)
            var = max(sum((v - mean)**2 for v in col) / len(col), 1e-8)
            means.append(mean)
            vars_.append(var)
        params[cls] = {'prior': prior, 'means': means, 'vars': vars_}
    return params

def gaussian_nb_predict(params, x):
    best_cls = None
    best_score = -float('inf')
    for cls, p in params.items():
        score = math.log(p['prior'])
        for j, v in enumerate(x):
            mean = p['means'][j]
            var = p['vars'][j]
            score -= 0.5 * (math.log(2 * math.pi * var) + (v - mean)**2 / var)
        if score > best_score:
            best_score = score
            best_cls = cls
    return best_cls

def accuracy(Y, P):
    return sum(y == p for y, p in zip(Y, P)) / len(Y)

random.seed(42)
X, Y = load_data()

# Split
data = list(zip(X, Y))
random.shuffle(data)
n = len(data)
a = int(0.6 * n)
b = int(0.8 * n)
train = data[:a]
test = data[b:]

X_train, Y_train = zip(*train)
X_test, Y_test = zip(*test)

params = gaussian_nb_train(list(X_train), list(Y_train))
P = [gaussian_nb_predict(params, x) for x in X_test]

print("Gaussian Naive Bayes Test Accuracy:", accuracy(Y_test, P))
