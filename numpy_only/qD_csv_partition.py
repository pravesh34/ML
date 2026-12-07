import csv
import numpy as np

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, np.array(rows, dtype=str)

def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows.tolist())

path = input("CSV file: ").strip('"')
header, data = read_csv(path)
print(header)
j = header.index(input("Column: "))
first = input("First value: ")
second = input("Second value: ")
if first == second:
    raise ValueError("Choose distinct values")
for value, path in [(first, "first.csv"), (second, "second.csv")]:
    subset = data[data[:, j] == value]
    print(value, len(subset))
    write_csv(path, header, subset)
