import numpy as np
import pandas as pd

def read_csv(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return list(df.columns), df

def load_data(path, target=None, features=None, numeric=True):
    header, df = read_csv(path)
    target = target or header[-1]
    features = features or [h for h in header if h != target and h.lower() != "id"]
    X = df[features].to_numpy(dtype=float if numeric else str)
    if target in df.columns:
        Y = [v if v != "" else None for v in df[target]]
    else:
        Y = [None]*len(df)
    return X, Y
import random

def split_data(X, Y, tune=False, separate_test=False):
    # Stratified split: pandas groups the rows by label.
    random.seed(42)
    labels = pd.Series(Y)
    train, val, test = [], [], []
    for label, group in labels.groupby(labels, sort=True):
        indices = group.index.tolist()
        random.shuffle(indices)
        holdouts = int(tune) + int(not separate_test)
        if len(indices) <= holdouts:
            raise ValueError("Need more samples per class for the requested split")
        n = min(max(1, len(indices)//5), (len(indices)-1)//holdouts) if holdouts else 0
        if not separate_test:
            test += indices[:n]
            indices = indices[n:]
        if tune:
            val += indices[:n]
            indices = indices[n:]
        train += indices
    random.shuffle(train)
    X = np.asarray(X)
    def subset(indices):
        return X[indices], [Y[i] for i in indices]
    return subset(train), subset(val), subset(test)
def metrics(Y, P):
    # Confusion matrix with pandas, then per-class TP, FP, TN, FN and macro scores.
    Y = pd.Series(list(Y), name="Actual")
    P = pd.Series(list(P), name="Predicted")
    labels = sorted(set(Y) | set(P))
    matrix = pd.crosstab(Y, P).reindex(index=labels, columns=labels, fill_value=0)
    counts = {}
    precision = recall = f1 = 0
    for cls in labels:
        TP = int(matrix.loc[cls, cls])
        FP = int(matrix[cls].sum()) - TP
        FN = int(matrix.loc[cls].sum()) - TP
        TN = len(Y) - TP - FP - FN
        counts[cls] = (TP, FP, TN, FN)
        pre = TP/(TP+FP) if TP+FP else 0
        rec = TP/(TP+FN) if TP+FN else 0
        precision += pre
        recall += rec
        f1 += 2*pre*rec/(pre+rec) if pre+rec else 0
    accuracy = float((Y == P).mean())
    n = len(labels)
    return counts, accuracy, precision/n, recall/n, f1/n

def report(name, Y, P):
    print(name)
    print("Predictions:", P)
    actual = [y for y in Y if y is not None]
    predicted = [p for y, p in zip(Y, P) if y is not None]
    if not actual:
        print("No test labels; metrics cannot be calculated.")
        return
    counts, accuracy, precision, recall, f1 = metrics(actual, predicted)
    for cls, (TP, FP, TN, FN) in counts.items():
        print("Class", cls, "-> TP:", TP, "FP:", FP, "TN:", TN, "FN:", FN)
    print("Accuracy:", accuracy)
    print("Macro precision:", precision)
    print("Macro recall:", recall)
    print("Macro F1:", f1)

def plain(value):
    # Turn NumPy scalars into plain Python values for printing.
    return value.item() if hasattr(value, "item") else value

def categorical_NB(train, query):
    scores = {}
    for cls, group in train.groupby("label", sort=True):
        p = np.log(len(group)/len(train))
        for col, value in query.items():
            vocab = train[col].nunique()
            matches = (group[col] == value).sum()
            # Laplace smoothing, including an unseen category.
            p += np.log((matches+1)/(len(group)+vocab+1))
        scores[plain(cls)] = p
    return max(scores, key=scores.get)

def gaussian_NB(train, query):
    scores = {}
    for cls, group in train.groupby("label", sort=True):
        features = group.drop(columns="label")
        mean = features.mean()
        var = features.var(ddof=0).clip(lower=1e-8)
        p = np.log(len(group)/len(train))
        p -= 0.5*np.sum(np.log(2*np.pi*var) + (query-mean)**2/var)
        scores[plain(cls)] = p
    return max(scores, key=scores.get)

# Save test predictions for the metrics at the end.
results = []

CSV_PATH = ""          # e.g. "data.csv"; blank uses X and Y below
TEST_CSV = ""          # optional labeled or unlabeled test CSV
TARGET = None          # e.g. "Species"; None means final training column
FEATURES = None        # e.g. ["Glucose", "BMI"]; None means all except target/Id

X = np.array([["Sunny", "Warm", "Strong"], ["Sunny", "Cold", "Strong"],
              ["Rainy", "Warm", "Weak"], ["Sunny", "Warm", "Weak"],
              ["Rainy", "Cold", "Strong"], ["Sunny", "Cold", "Weak"]])
Y = ["Yes", "Yes", "No", "Yes", "No", "Yes"]

if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

(X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split_data(X, Y, tune=False, separate_test=bool(TEST_CSV))
if TEST_CSV:
    X_test, Y_test = load_data(TEST_CSV, TARGET, FEATURES, numeric=False)

columns = [f"x{j}" for j in range(X_train.shape[1])]
train = pd.DataFrame(X_train, columns=columns)
test = pd.DataFrame(X_test, columns=columns)

# Automatically choose Gaussian for numeric data, categorical otherwise.
try:
    train = train.astype(float)
except (ValueError, TypeError):
    train["label"] = Y_train
    P = [categorical_NB(train, row) for _, row in test.iterrows()]
    results.append(("Categorical Naive Bayes", P))
else:
    train["label"] = Y_train
    test = test.astype(float)
    P = [gaussian_NB(train, row) for _, row in test.iterrows()]
    results.append(("Gaussian Naive Bayes", P))

for name, P in results:
    report(name, Y_test, P)
