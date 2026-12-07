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

def find_s(data, target, features, positive):
    # Find-S keeps a value only where every positive example agrees; otherwise "?".
    positives = data.loc[data[target] == positive, features]
    if positives.empty:
        return None
    return tuple(col.iloc[0] if col.nunique() == 1 else "?" for _, col in positives.items())

def covers(h, row):
    return h is not None and all(a == "?" or a == b for a, b in zip(h, row))

CSV_PATH = ""          # e.g. "data.csv"; blank uses the table below
TARGET = None          # None means final column
FEATURES = None        # None means all except target/Id
POSITIVE = "Yes"
data = pd.DataFrame([["Sunny", "Warm", "Strong", "Yes"], ["Sunny", "Cold", "Strong", "Yes"],
                     ["Rainy", "Warm", "Weak", "No"], ["Sunny", "Warm", "Weak", "Yes"],
                     ["Rainy", "Cold", "Strong", "No"], ["Sunny", "Cold", "Weak", "Yes"]],
                    columns=["Sky", "Temp", "Wind", "Play"])
if CSV_PATH:
    header, data = read_csv(CSV_PATH)
TARGET = TARGET or data.columns[-1]
FEATURES = FEATURES or [c for c in data.columns if c != TARGET and c.lower() != "id"]

h = find_s(data, TARGET, FEATURES, POSITIVE)
print("Hypothesis:", h)

# Score the hypothesis on the training examples.
Y = data[TARGET].tolist()
NEGATIVE = next((y for y in Y if y != POSITIVE), "No")
P = [POSITIVE if covers(h, row) else NEGATIVE for row in data[FEATURES].itertuples(index=False)]
report("Find-S (training examples)", Y, P)
