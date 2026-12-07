import csv

path = input("CSV file: ").strip('"')

with open(path, newline="", encoding="utf-8-sig") as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = [row for row in reader if row]

print(header)
col_name = input("Column: ")
j = header.index(col_name)

first = input("First value: ")
second = input("Second value: ")

if first == second:
    raise ValueError("Choose distinct values")

for value, out_path in [(first, "first.csv"), (second, "second.csv")]:
    subset = [row for row in rows if row[j] == value]
    print(value, len(subset))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(subset)
