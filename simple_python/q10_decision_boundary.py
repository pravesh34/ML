import csv
import random
import math

def load_data():
    X, Y = [], []
    with open("iris_binary_dataset.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            # Use only petal_length and petal_width (features 2, 3)
            X.append([float(row[2]), float(row[3])])
            Y.append(1 if row[4] == "versicolor" else 0)
    return X, Y

def scale(X_train, X_test):
    means = []
    stds = []
    for j in range(2):
        col = [x[j] for x in X_train]
        mean = sum(col) / len(col)
        sd = (sum((v - mean)**2 for v in col) / len(col))**0.5 or 1
        means.append(mean)
        stds.append(sd)
    
    def apply(X):
        for i in range(len(X)):
            X[i][0] = (X[i][0] - means[0]) / stds[0]
            X[i][1] = (X[i][1] - means[1]) / stds[1]
        return X
    
    return apply(X_train), apply(X_test)

def accuracy(Y, P):
    return sum(y == p for y, p in zip(Y, P)) / len(Y)

# --- Logistic Regression ---
def sigmoid(z):
    if z >= 0: return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)

def lr_train(X, Y, lr=0.1, epochs=500):
    w = [0.0, 0.0]
    b = 0.0
    for _ in range(epochs):
        dw = [0.0, 0.0]
        db = 0.0
        for x, y in zip(X, Y):
            p = sigmoid(b + w[0]*x[0] + w[1]*x[1])
            err = p - y
            dw[0] += err * x[0]
            dw[1] += err * x[1]
            db += err
        w[0] -= lr * dw[0] / len(X)
        w[1] -= lr * dw[1] / len(X)
        b -= lr * db / len(X)
    return w, b

def lr_predict(w, b, x):
    return 1 if sigmoid(b + w[0]*x[0] + w[1]*x[1]) >= 0.5 else 0

# --- SVM ---
def svm_score(x, w, b):
    return b + w[0]*x[0] + w[1]*x[1]

def svm_train(X, Y, lr=0.02, epochs=400, C=1.0):
    w = [0.0, 0.0]
    b = 0.0
    indices = list(range(len(X)))
    for epoch in range(epochs):
        random.shuffle(indices)
        step = lr / (1 + epoch / 50)
        for i in indices:
            margin = Y[i] * svm_score(X[i], w, b)
            if margin >= 1:
                w[0] -= step * w[0]
                w[1] -= step * w[1]
            else:
                dw0 = w[0] - C * Y[i] * X[i][0]
                dw1 = w[1] - C * Y[i] * X[i][1]
                w[0] -= step * dw0
                w[1] -= step * dw1
                b += step * C * Y[i]
    return w, b

def svm_predict(w, b, x):
    return 1 if svm_score(x, w, b) >= 0 else 0

# --- KNN ---
def euclidean(x, y):
    return math.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2)

def knn_train(X, Y, k=3):
    return X, Y, k

def knn_predict(train_X, train_Y, k, x):
    dists = [(euclidean(x, tx), ty) for tx, ty in zip(train_X, train_Y)]
    dists.sort(key=lambda d: d[0])
    neighbors = [y for _, y in dists[:k]]
    return max(set(neighbors), key=neighbors.count)

# --- Decision Tree (CART) ---
def gini(Y):
    total = len(Y)
    if total == 0: return 0
    counts = {}
    for y in Y: counts[y] = counts.get(y, 0) + 1
    return 1 - sum((c/total)**2 for c in counts.values())

def cart_train(X, Y, depth=0, max_depth=5):
    if depth >= max_depth or len(set(Y)) == 1:
        return max(set(Y), key=Y.count)
    
    best_gain = 0
    best_idx = None
    best_thresh = None
    for j in range(2):
        values = sorted(set(x[j] for x in X))
        for a, b in zip(values, values[1:]):
            thresh = (a + b) / 2
            left_y = [Y[i] for i in range(len(Y)) if X[i][j] <= thresh]
            right_y = [Y[i] for i in range(len(Y)) if X[i][j] > thresh]
            if not left_y or not right_y: continue
            parent = gini(Y)
            w_left = len(left_y) / len(Y)
            w_right = len(right_y) / len(Y)
            gain = parent - w_left * gini(left_y) - w_right * gini(right_y)
            if gain > best_gain:
                best_gain = gain
                best_idx = j
                best_thresh = thresh
    
    if best_gain == 0:
        return max(set(Y), key=Y.count)
    
    left_X, left_Y = [], []
    right_X, right_Y = [], []
    for i in range(len(Y)):
        if X[i][best_idx] <= best_thresh:
            left_X.append(X[i])
            left_Y.append(Y[i])
        else:
            right_X.append(X[i])
            right_Y.append(Y[i])
    
    return {
        'idx': best_idx, 'thresh': best_thresh,
        'left': cart_train(left_X, left_Y, depth + 1, max_depth),
        'right': cart_train(right_X, right_Y, depth + 1, max_depth)
    }

def cart_predict(tree, x):
    if not isinstance(tree, dict):
        return tree
    if x[tree['idx']] <= tree['thresh']:
        return cart_predict(tree['left'], x)
    return cart_predict(tree['right'], x)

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

# Logistic
w_lr, b_lr = lr_train(list(X_train), list(Y_train))
P_lr = [lr_predict(w_lr, b_lr, x) for x in X_test]

# SVM (convert to -1/+1)
Y_svm = [1 if y == 1 else -1 for y in Y_train]
w_svm, b_svm = svm_train(list(X_train), Y_svm, C=1.0)
P_svm = [svm_predict(w_svm, b_svm, x) for x in X_test]

# KNN
P_knn = [knn_predict(list(X_train), list(Y_train), 3, x) for x in X_test]

# CART
tree = cart_train(list(X_train), list(Y_train))
P_cart = [cart_predict(tree, x) for x in X_test]

print("Logistic Regression Test Acc:", accuracy(Y_test, P_lr))
print("SVM Test Acc:", accuracy(Y_test, P_svm))
print("KNN Test Acc:", accuracy(Y_test, P_knn))
print("CART Test Acc:", accuracy(Y_test, P_cart))
