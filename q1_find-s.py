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

def find_s(X, Y, positive):
    h = None
    for x, y in zip(X, Y):
        if y == positive:
            h = tuple(x) if h is None else generalize(h, x)
    return h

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

print("Hypothesis:", find_s(X, Y, POSITIVE))