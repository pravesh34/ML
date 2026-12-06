import csv

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, rows

def load_data(path, target=None, features=None, numeric=True):
    header, rows = read_csv(path)
    target = target or header[-1]
    features = features or [h for h in header if h != target and h.lower() != "id"]
    cols = [header.index(h) for h in features]
    j = header.index(target) if target in header else None
    X, Y = [], []
    for row in rows:
        x = [row[k] for k in cols]
        if numeric:
            x = [float(v) for v in x]
        X.append(x)
        Y.append(row[j] if j is not None and row[j] != "" else None)
    return X, Y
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

CSV_PATH = ""          # e.g. "data.csv"; blank uses X and Y below
TARGET = None
FEATURES = None
POSITIVE = "Yes"
X = [["Sunny", "Warm", "Strong"], ["Sunny", "Cold", "Strong"],
     ["Rainy", "Warm", "Weak"], ["Sunny", "Warm", "Weak"],
     ["Rainy", "Cold", "Strong"], ["Sunny", "Cold", "Weak"]]
Y = ["Yes", "Yes", "No", "Yes", "No", "Yes"]
if CSV_PATH:
    header, _ = read_csv(CSV_PATH)
    TARGET = TARGET or header[-1]
    FEATURES = FEATURES or [h for h in header if h != TARGET and h.lower() != "id"]
    X, Y = load_data(CSV_PATH, TARGET, FEATURES, numeric=False)

rows = [(x, y == POSITIVE) for x, y in zip(X, Y)]
domains = [sorted(set(col)) for col in zip(*X)]
S, G = candidate_elimination(rows, domains)
print("Specific:", S)
print("General:", G)