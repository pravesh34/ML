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
            Y.append(1 if row[4] == "versicolor" else -1)  # -1, +1 for AdaBoost
    return X, Y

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

def accuracy(Y, P):
    return sum(y == p for y, p in zip(Y, P)) / len(Y)

# --- CART (for Bagging/RF) ---
def gini(Y):
    total = len(Y)
    if total == 0: return 0
    counts = {}
    for y in Y: counts[y] = counts.get(y, 0) + 1
    return 1 - sum((c/total)**2 for c in counts.values())

def build_cart(X, Y, depth=0, max_depth=5, mtry=None):
    if depth >= max_depth or len(set(Y)) == 1:
        return max(set(Y), key=Y.count)
    
    features = list(range(len(X[0])))
    if mtry:
        features = random.sample(features, min(mtry, len(features)))
    
    best_gain = 0
    best_idx = None
    best_thresh = None
    for j in features:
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
        'left': build_cart(left_X, left_Y, depth + 1, max_depth, mtry),
        'right': build_cart(right_X, right_Y, depth + 1, max_depth, mtry)
    }

def cart_predict(tree, x):
    if not isinstance(tree, dict):
        return tree
    if x[tree['idx']] <= tree['thresh']:
        return cart_predict(tree['left'], x)
    return cart_predict(tree['right'], x)

# --- Bagging ---
def bagging_train(X, Y, n_trees=15):
    trees = []
    for _ in range(n_trees):
        # Bootstrap sample
        indices = [random.randrange(len(X)) for _ in X]
        boot_X = [X[i] for i in indices]
        boot_Y = [Y[i] for i in indices]
        trees.append(build_cart(boot_X, boot_Y, max_depth=5))
    return trees

def bagging_predict(trees, x):
    votes = [cart_predict(t, x) for t in trees]
    return max(set(votes), key=votes.count)

# --- Random Forest ---
def rf_train(X, Y, n_trees=15):
    mtry = max(1, int(len(X[0])**0.5))
    trees = []
    for _ in range(n_trees):
        indices = [random.randrange(len(X)) for _ in X]
        boot_X = [X[i] for i in indices]
        boot_Y = [Y[i] for i in indices]
        trees.append(build_cart(boot_X, boot_Y, max_depth=5, mtry=mtry))
    return trees

# --- AdaBoost ---
def stump_predict(x, idx, thresh, direction):
    return direction if x[idx] > thresh else -direction

def adaboost_train(X, Y, n_rounds=15):
    n = len(X)
    weights = [1.0 / n] * n
    models = []
    
    for _ in range(n_rounds):
        best_err = float('inf')
        best_idx = best_thresh = best_dir = None
        
        for j in range(len(X[0])):
            values = sorted(set(x[j] for x in X))
            thresholds = [values[0]-1] + [(a+b)/2 for a,b in zip(values, values[1:])] + [values[-1]+1]
            for thresh in thresholds:
                for direction in [-1, 1]:
                    preds = [stump_predict(x, j, thresh, direction) for x in X]
                    err = sum(weights[i] for i in range(n) if preds[i] != Y[i])
                    if err < best_err:
                        best_err = err
                        best_idx, best_thresh, best_dir = j, thresh, direction
        
        if best_err >= 0.5:
            break
        
        e = max(best_err, 1e-12)
        alpha = 0.5 * math.log((1 - e) / e)
        models.append((alpha, best_idx, best_thresh, best_dir))
        
        if best_err == 0:
            break
        
        # Update weights
        preds = [stump_predict(x, best_idx, best_thresh, best_dir) for x in X]
        for i in range(n):
            weights[i] *= math.exp(-alpha * Y[i] * preds[i])
        total = sum(weights)
        weights = [w / total for w in weights]
    
    return models

def adaboost_predict(models, x):
    score = sum(alpha * stump_predict(x, idx, thresh, dir) for alpha, idx, thresh, dir in models)
    return 1 if score >= 0 else -1

random.seed(42)
X, Y = load_data()

# Convert Y to 0/1 for CART, -1/+1 for AdaBoost
Y_cart = [1 if y == 1 else 0 for y in Y]

# Split
data = list(zip(X, Y_cart, Y))
random.shuffle(data)
n = len(data)
a = int(0.6 * n)
b = int(0.8 * n)
train = data[:a]
test = data[b:]

X_train = [x for x, _, _ in train]
Y_train_cart = [y1 for _, y1, _ in train]
Y_train_ada = [y2 for _, _, y2 in train]

X_test = [x for x, _, _ in test]
Y_test_cart = [y1 for _, y1, _ in test]
Y_test_ada = [y2 for _, _, y2 in test]

X_train, X_test = scale(X_train, X_test)

# Single Tree
tree = build_cart(X_train, Y_train_cart, max_depth=5)
P_tree = [cart_predict(tree, x) for x in X_test]

# Bagging
bag_trees = bagging_train(X_train, Y_train_cart, 15)
P_bag = [bagging_predict(bag_trees, x) for x in X_test]

# Random Forest
rf_trees = rf_train(X_train, Y_train_cart, 15)
P_rf = [bagging_predict(rf_trees, x) for x in X_test]

# AdaBoost
ada_models = adaboost_train(X_train, Y_train_ada, 15)
P_ada = [adaboost_predict(ada_models, x) for x in X_test]

print("Single Tree Acc:", accuracy(Y_test_cart, P_tree))
print("Bagging Acc:", accuracy(Y_test_cart, P_bag))
print("Random Forest Acc:", accuracy(Y_test_cart, P_rf))
print("AdaBoost Acc:", accuracy(Y_test_ada, P_ada))
