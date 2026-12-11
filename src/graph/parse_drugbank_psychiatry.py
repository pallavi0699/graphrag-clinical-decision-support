#!/usr/bin/env python3

import xml.etree.ElementTree as ET
import csv
from tqdm import tqdm

# 🔹 YOUR FILE NAME (with space handled correctly)
DRUGBANK_XML = "full database.xml"
OUTPUT_CSV = "drugbank_psychiatric.csv"

# DrugBank namespace
NS = {"db": "http://www.drugbank.ca"}

# Psychiatric keywords for indication filtering
PSYCH_KEYWORDS = [
    "schizophrenia",
    "depression",
    "bipolar",
    "anxiety",
    "obsessive",
    "ocd",
    "ptsd",
    "adhd",
    "psychosis",
    "autism",
    "mood disorder",
    "panic disorder"
]

def is_psychiatric(drug):
    # 1️⃣ Check ATC classification (most reliable)
    atc_codes = drug.findall("db:atc-codes/db:atc-code", NS)
    for atc in atc_codes:
        code = atc.attrib.get("code", "")
        if code.startswith("N05") or code.startswith("N06"):
            return True

    # 2️⃣ Check indication text
    indication = drug.find("db:indication", NS)
    if indication is not None and indication.text:
        text = indication.text.lower()
        for keyword in PSYCH_KEYWORDS:
            if keyword in text:
                return True

    return False


def main():
    print("Streaming DrugBank XML...")
    print("This may take 5–15 minutes for 2GB file.\n")

    context = ET.iterparse(DRUGBANK_XML, events=("end",))

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "drugbank_id",
            "name",
            "mechanism_of_action",
            "atc_codes"
        ])

        count = 0

        for event, elem in tqdm(context):
            # Drug tag in namespace-safe way
            if elem.tag.endswith("drug"):

                if is_psychiatric(elem):
                    drugbank_id = elem.find("db:drugbank-id[@primary='true']", NS)
                    name = elem.find("db:name", NS)
                    mechanism = elem.find("db:mechanism-of-action", NS)

                    atc_list = elem.findall("db:atc-codes/db:atc-code", NS)
                    atc_codes = ";".join(
                        [a.attrib.get("code", "") for a in atc_list]
                    )

                    writer.writerow([
                        drugbank_id.text if drugbank_id is not None else "",
                        name.text if name is not None else "",
                        mechanism.text if mechanism is not None else "",
                        atc_codes
                    ])

                    count += 1

                # 🔹 VERY IMPORTANT for large files
                elem.clear()

    print("\nExtraction complete.")
    print(f"Psychiatric drugs extracted: {count}")
    print(f"Saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
