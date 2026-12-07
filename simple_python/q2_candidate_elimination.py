import csv
import random

def load_data():
    X, Y = [], []
    with open("iris_binary_dataset.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            X.append([float(v) for v in row[:4]])
            Y.append(1 if row[4] == "versicolor" else 0)
    return X, Y

def generalize(h, x):
    return tuple(a if a == b else "?" for a, b in zip(h, x))

def covers(h, x):
    return h is not None and all(a == "?" or a == b for a, b in zip(h, x))

def more_general(g, s):
    return s is None or (g is not None and covers(g, s))

def boundary(hypotheses, keep_general):
    unique = list(dict.fromkeys(hypotheses))
    if keep_general:
        return [h for h in unique if not any(g != h and more_general(g, h) for g in unique)]
    return [h for h in unique if not any(s != h and more_general(h, s) for s in unique)]

def candidate_elimination(data):
    specific = [None]
    general = [tuple("?" for _ in data[0][0])]

    for x, y in data:
        if y == 1:  # positive
            general = [g for g in general if covers(g, x)]
            candidates = [tuple(x) if s is None else generalize(s, x) for s in specific]
            specific = boundary([s for s in candidates if any(more_general(g, s) for g in general)], False)
        else:  # negative
            specific = [s for s in specific if not covers(s, x)]
            candidates = []
            for g in general:
                if not covers(g, x):
                    candidates.append(g)
                    continue
                for j, val in enumerate(x):
                    if g[j] == "?":
                        for v in {row[j] for row, _ in data}:
                            if v != val:
                                h = g[:j] + (v,) + g[j+1:]
                                candidates.append(h)
                candidates.append(None)
            general = boundary([g for g in candidates if any(more_general(g, s) for s in specific)], True)

    return specific, general

random.seed(42)
X, Y = load_data()
data = list(zip(X, Y))
random.shuffle(data)

n = len(data)
a = int(0.6 * n)
b = int(0.8 * n)
train = data[:a]

S, G = candidate_elimination(train)
print("Specific:", S)
print("General:", G)
