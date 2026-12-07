import csv
import numpy as np

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, np.array(rows, dtype=str)

path = input("CSV file: ").strip('"')
header, data = read_csv(path)
print("Rows:", len(data), "Columns:", len(header))
i = int(input("Data row (1-based): "))
j = int(input("Column (1-based): "))
if not (1 <= i <= len(data) and 1 <= j <= len(header)):
    raise ValueError("Invalid row or column")
print(data[i-1, j-1])
