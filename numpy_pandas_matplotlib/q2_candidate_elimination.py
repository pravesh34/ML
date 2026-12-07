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

def generalize(h, x):
    return tuple(a if a == b else "?" for a, b in zip(h, x))

def covers(h, x):
    return h is not None and all(a == "?" or a == b for a, b in zip(h, x))


def more_general(g, s):
    return s is None or (g is not None and covers(g, s))


def boundary(items, keep_general):
    unique = list(dict.fromkeys(items))
    if keep_general:
        return [h for h in unique if not any(g != h and more_general(g, h) for g in unique)]
    return [h for h in unique if not any(s != h and more_general(h, s) for s in unique)]


def candidate_elimination(rows, domains):
    specific = [None]
    general = [tuple("?" for values in domains)]
    for x, positive in rows:
        if positive:
            general = [g for g in general if covers(g, x)]
            candidates = [tuple(x) if s is None else generalize(s, x) for s in specific]
            specific = boundary([s for s in candidates if any(more_general(g, s)
                                 for g in general)], False)
        else:
            specific = [s for s in specific if not covers(s, x)]
            candidates = []
            for g in general:
                if not covers(g, x):
                    candidates.append(g)
                    continue
                for j, values in enumerate(domains):
                    if g[j] == "?":
                        for value in values:
                            if value != x[j]:
                                h = g[:j] + (value,) + g[j + 1:]
                                candidates.append(h)
                candidates.append(None)
            general = boundary([g for g in candidates if any(more_general(g, s)
                                for s in specific)], True)
    return specific, general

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

X = list(data[FEATURES].itertuples(index=False, name=None))
Y = data[TARGET].tolist()
rows = [(x, y == POSITIVE) for x, y in zip(X, Y)]
domains = [sorted(data[c].unique().tolist()) for c in FEATURES]
S, G = candidate_elimination(rows, domains)
print("Specific:", S)
print("General:", G)

# Score on the training examples: positive only when every Specific hypothesis covers it.
NEGATIVE = next((y for y in Y if y != POSITIVE), "No")
P = [POSITIVE if S and all(covers(s, x) for s in S) else NEGATIVE for x in X]
report("Candidate Elimination (training examples)", Y, P)
