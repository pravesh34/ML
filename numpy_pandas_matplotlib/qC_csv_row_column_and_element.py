import pandas as pd

path = input("CSV file: ").strip('"')
df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
print("Rows:", len(df), "Columns:", len(df.columns))
i = int(input("Data row (1-based): "))
j = int(input("Column (1-based): "))
if not (1 <= i <= len(df) and 1 <= j <= len(df.columns)):
    raise ValueError("Invalid row or column")
print(df.iloc[i-1, j-1])
