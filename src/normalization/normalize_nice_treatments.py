import csv
import re

INPUT = "nice_treatments.csv"
OUTPUT = "nice_treatments_clean.csv"

def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[.;:]$", "", text)
    return text

rows = []

with open(INPUT, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        cleaned = normalize(row["treatment"])
        if len(cleaned) > 10:  # remove noise
            rows.append((row["nice_id"], row["disorder_name"], cleaned))

unique = list(set(rows))

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["nice_id", "disorder_name", "treatment"])
    writer.writerows(unique)

print("Original rows:", len(rows))
print("Unique cleaned rows:", len(unique))
