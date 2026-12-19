
import csv
from pathlib import Path

DATA_DIR = Path("dataset")

for letter in ["A", "B", "C"]:
    file_path = DATA_DIR / f"{letter}.csv"

    if not file_path.exists():
        print(f"{letter}: File not found")
        continue

    with open(file_path, "r", newline="") as file:
        rows = list(csv.reader(file))

    column_counts = set(len(row) for row in rows)

    print(f"\nLetter: {letter}")
    print("Samples:", len(rows))
    print("Column counts:", column_counts)

    if column_counts == {127}:
        print("Status: Correct")
    else:
        print("Status: Needs correction")
