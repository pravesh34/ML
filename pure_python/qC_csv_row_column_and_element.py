import csv

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, rows

path = input("CSV file: ").strip('"')
header, rows = read_csv(path)
print("Rows:", len(rows), "Columns:", len(header))
i = int(input("Data row (1-based): "))
j = int(input("Column (1-based): "))
if not (1 <= i <= len(rows) and 1 <= j <= len(header)):
    raise ValueError("Invalid row or column")
print(rows[i-1][j-1])
