import pandas as pd

path = input("CSV file: ").strip('"')
df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
print(list(df.columns))
column = input("Column: ")
if column not in df.columns:
    raise ValueError("Unknown column")
first = input("First value: ")
second = input("Second value: ")
if first == second:
    raise ValueError("Choose distinct values")
for value, path in [(first, "first.csv"), (second, "second.csv")]:
    subset = df[df[column] == value]
    print(value, len(subset))
    subset.to_csv(path, index=False)
