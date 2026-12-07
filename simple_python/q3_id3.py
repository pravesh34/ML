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

def entropy(Y):
    counts = {}
    for y in Y:
        counts[y] = counts.get(y, 0) + 1
    total = len(Y)
    return -sum((c/total) * math.log2(c/total) for c in counts.values())

def info_gain(X, Y, feature_idx, threshold):
    left_y = [Y[i] for i in range(len(Y)) if X[i][feature_idx] <= threshold]
    right_y = [Y[i] for i in range(len(Y)) if X[i][feature_idx] > threshold]
    if not left_y or not right_y:
        return 0
    parent = entropy(Y)
    w_left = len(left_y) / len(Y)
    w_right = len(right_y) / len(Y)
    return parent - w_left * entropy(left_y) - w_right * entropy(right_y)

def best_split(X, Y):
    best_gain = 0
    best_idx = None
    best_thresh = None
    for j in range(len(X[0])):
        values = sorted(set(x[j] for x in X))
        for a, b in zip(values, values[1:]):
            thresh = (a + b) / 2
            gain = info_gain(X, Y, j, thresh)
            if gain > best_gain:
                best_gain = gain
                best_idx = j
                best_thresh = thresh
    return best_idx, best_thresh, best_gain

def build_tree(X, Y, depth=0, max_depth=5):
    if depth >= max_depth or len(set(Y)) == 1:
        return max(set(Y), key=Y.count)
    
    idx, thresh, gain = best_split(X, Y)
    if gain == 0:
        return max(set(Y), key=Y.count)
    
    left_X, left_Y = [], []
    right_X, right_Y = [], []
    for i in range(len(Y)):
        if X[i][idx] <= thresh:
            left_X.append(X[i])
            left_Y.append(Y[i])
        else:
            right_X.append(X[i])
            right_Y.append(Y[i])
    
    return {
        'idx': idx, 'thresh': thresh,
        'left': build_tree(left_X, left_Y, depth + 1, max_depth),
        'right': build_tree(right_X, right_Y, depth + 1, max_depth)
    }

def predict_tree(tree, x):
    if not isinstance(tree, dict):
        return tree
    if x[tree['idx']] <= tree['thresh']:
        return predict_tree(tree['left'], x)
    return predict_tree(tree['right'], x)

def accuracy(Y, P):
    return sum(y == p for y, p in zip(Y, P)) / len(Y)

random.seed(42)
X, Y = load_data()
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

tree = build_tree(list(X_train), list(Y_train))
P = [predict_tree(tree, x) for x in X_test]

acc = accuracy(Y_test, P)
print("Test Accuracy:", acc)
print("Tree:", tree)
