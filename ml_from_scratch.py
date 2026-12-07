import math
import random

file = open("iris_binary_dataset.csv")
lines = file.read().strip().split("\n")
file.close()

X = []
y = []
for line in lines[1:]:
    parts = line.split(",")
    features = []
    for value in parts[:4]:
        features.append(float(value))
    X.append(features)
    if parts[4] == "virginica":
        y.append(1)
    else:
        y.append(0)

indexes = list(range(len(X)))
random.seed(42)
random.shuffle(indexes)

split_point = int(len(X) * 0.8)
X_train = []
y_train = []
X_test = []
y_test = []
for i in indexes[:split_point]:
    X_train.append(X[i])
    y_train.append(y[i])
for i in indexes[split_point:]:
    X_test.append(X[i])
    y_test.append(y[i])

num_features = 4
num_train = len(X_train)

means = []
stds = []
for j in range(num_features):
    column = []
    for row in X_train:
        column.append(row[j])
    mean = sum(column) / num_train
    total = 0
    for value in column:
        total += (value - mean) ** 2
    means.append(mean)
    stds.append(math.sqrt(total / num_train))


def scale(rows):
    scaled = []
    for row in rows:
        new_row = []
        for j in range(num_features):
            new_row.append((row[j] - means[j]) / stds[j])
        scaled.append(new_row)
    return scaled


X_train = scale(X_train)
X_test = scale(X_test)


def dot(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def accuracy(y_true, y_pred):
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct += 1
    return correct / len(y_true)


def train_linear_regression(X, y, lr=0.05, epochs=1000):
    n = len(X)
    w = [0.0] * num_features
    b = 0.0
    for epoch in range(epochs):
        grad_w = [0.0] * num_features
        grad_b = 0.0
        for i in range(n):
            error = dot(w, X[i]) + b - y[i]
            for j in range(num_features):
                grad_w[j] += error * X[i][j]
            grad_b += error
        for j in range(num_features):
            w[j] -= lr * grad_w[j] / n
        b -= lr * grad_b / n
    return w, b


def predict_linear_regression(X, w, b):
    predictions = []
    for row in X:
        value = dot(w, row) + b
        if value >= 0.5:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions


def train_logistic_regression(X, y, lr=0.1, epochs=1000):
    n = len(X)
    w = [0.0] * num_features
    b = 0.0
    for epoch in range(epochs):
        grad_w = [0.0] * num_features
        grad_b = 0.0
        for i in range(n):
            error = sigmoid(dot(w, X[i]) + b) - y[i]
            for j in range(num_features):
                grad_w[j] += error * X[i][j]
            grad_b += error
        for j in range(num_features):
            w[j] -= lr * grad_w[j] / n
        b -= lr * grad_b / n
    return w, b


def predict_logistic_regression(X, w, b):
    predictions = []
    for row in X:
        probability = sigmoid(dot(w, row) + b)
        if probability >= 0.5:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions


def train_svm(X, y, lr=0.05, epochs=1000, lam=0.01):
    n = len(X)
    w = [0.0] * num_features
    b = 0.0
    for epoch in range(epochs):
        grad_w = []
        for j in range(num_features):
            grad_w.append(lam * w[j])
        grad_b = 0.0
        for i in range(n):
            if y[i] == 1:
                label = 1
            else:
                label = -1
            margin = label * (dot(w, X[i]) + b)
            if margin < 1:
                for j in range(num_features):
                    grad_w[j] -= label * X[i][j] / n
                grad_b -= label / n
        for j in range(num_features):
            w[j] -= lr * grad_w[j]
        b -= lr * grad_b
    return w, b


def predict_svm(X, w, b):
    predictions = []
    for row in X:
        value = dot(w, row) + b
        if value >= 0:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions


def train_naive_bayes(X, y):
    n = len(X)
    model = {}
    for c in [0, 1]:
        rows = []
        for i in range(n):
            if y[i] == c:
                rows.append(X[i])
        prior = len(rows) / n
        class_means = []
        class_variances = []
        for j in range(num_features):
            column = []
            for row in rows:
                column.append(row[j])
            mean = sum(column) / len(column)
            total = 0
            for value in column:
                total += (value - mean) ** 2
            class_means.append(mean)
            class_variances.append(total / len(column) + 1e-9)
        model[c] = {"prior": prior, "means": class_means, "variances": class_variances}
    return model


def class_log_probability(x, info):
    total = math.log(info["prior"])
    for j in range(num_features):
        mean = info["means"][j]
        variance = info["variances"][j]
        total += -0.5 * math.log(2 * math.pi * variance)
        total -= (x[j] - mean) ** 2 / (2 * variance)
    return total


def predict_naive_bayes(X, model):
    predictions = []
    for row in X:
        log_prob_0 = class_log_probability(row, model[0])
        log_prob_1 = class_log_probability(row, model[1])
        if log_prob_1 > log_prob_0:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions


def euclidean_distance(a, b):
    total = 0
    for i in range(len(a)):
        total += (a[i] - b[i]) ** 2
    return math.sqrt(total)


def predict_knn(X_train, y_train, X_test, k=5):
    predictions = []
    for test_row in X_test:
        distances = []
        for i in range(len(X_train)):
            distance = euclidean_distance(test_row, X_train[i])
            distances.append((distance, y_train[i]))
        distances.sort()
        ones = 0
        for distance, label in distances[:k]:
            ones += label
        if ones > k / 2:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions


w, b = train_linear_regression(X_train, y_train)
predictions = predict_linear_regression(X_test, w, b)
print("Linear Regression  :", round(accuracy(y_test, predictions), 3))

w, b = train_logistic_regression(X_train, y_train)
predictions = predict_logistic_regression(X_test, w, b)
print("Logistic Regression:", round(accuracy(y_test, predictions), 3))

w, b = train_svm(X_train, y_train)
predictions = predict_svm(X_test, w, b)
print("SVM                :", round(accuracy(y_test, predictions), 3))

model = train_naive_bayes(X_train, y_train)
predictions = predict_naive_bayes(X_test, model)
print("Naive Bayes        :", round(accuracy(y_test, predictions), 3))

predictions = predict_knn(X_train, y_train, X_test, k=5)
print("KNN                :", round(accuracy(y_test, predictions), 3))
