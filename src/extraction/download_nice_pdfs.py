import csv
from pathlib import Path
import requests
from tqdm import tqdm

CSV_INDEX = "NICE_guidelines/nice_guidelines.csv"
OUT_DIR = Path("NICE_guidelines/pdfs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CSV_INDEX, newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    print("Detected CSV headers:", reader.fieldnames)

    for row in tqdm(list(reader), desc="Downloading NICE PDFs"):
        nice_id = row["nice_id"]
        pdf_url = row["pdf_path"]

        pdf_path = OUT_DIR / f"{nice_id}.pdf"
        if pdf_path.exists():
            continue

        r = requests.get(pdf_url, timeout=60)
        r.raise_for_status()

        with open(pdf_path, "wb") as out:
            out.write(r.content)
