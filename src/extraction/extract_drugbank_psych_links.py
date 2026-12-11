#!/usr/bin/env python3
"""
High-precision DrugBank → ICD psychiatric disorder linker

- Streams 2GB DrugBank XML safely
- Matches drugs to ICD disorders (Chapter 06)
- Uses strict token overlap threshold
- Outputs: drug_nodes.csv + drug_treats_links.csv
"""

import csv
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

# ---------------- CONFIG ----------------

DRUGBANK_XML = "full database.xml"
ICD_DISORDERS_CSV = "icd_disorders.csv"

OUTPUT_DRUGS = "drug_nodes.csv"
OUTPUT_LINKS = "drug_icd_links.csv"

OVERLAP_THRESHOLD = 0.6  # strict matching

# Stopwords removed from matching
STOPWORDS = {
    "disorder", "disease", "syndrome", "chronic", "acute",
    "mental", "behavioural", "behavioral", "condition",
    "associated", "related", "other", "specified",
    "primary", "secondary", "severe", "mild",
    "moderate", "unspecified"
}

# ---------------- NORMALIZATION ----------------

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def meaningful_tokens(text):
    tokens = set(text.split())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 3}

# ---------------- LOAD ICD DISORDERS ----------------

print("Loading ICD disorders...")

icd_list = []
with open(ICD_DISORDERS_CSV, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        icd_id = row["icd_id"]
        disorder_name = row["disorder"]
        icd_list.append((icd_id, disorder_name))

print(f"Loaded {len(icd_list)} ICD disorders")

# Precompute tokens for speed
icd_tokens_map = {}
for icd_id, disorder_name in icd_list:
    norm = normalize(disorder_name)
    icd_tokens_map[icd_id] = {
        "name": disorder_name,
        "norm": norm,
        "tokens": meaningful_tokens(norm)
    }

# ---------------- OUTPUT FILES ----------------

drug_csv = open(OUTPUT_DRUGS, "w", newline="", encoding="utf-8")
link_csv = open(OUTPUT_LINKS, "w", newline="", encoding="utf-8")

drug_writer = csv.writer(drug_csv)
link_writer = csv.writer(link_csv)

drug_writer.writerow(["drugbank_id", "name"])
link_writer.writerow(["drugbank_id", "icd_id", "confidence", "method"])

# ---------------- STREAM DRUGBANK XML ----------------

print("Streaming DrugBank XML...")

context = ET.iterparse(DRUGBANK_XML, events=("end",))
root = None

drug_count = 0
link_count = 0

for event, elem in context:

    if root is None:
        root = elem

    # Process only drug entries
    if elem.tag.endswith("drug"):

        drugbank_id = None
        drug_name = None
        indication_text = ""

        for child in elem:
            tag = child.tag.lower()

            if tag.endswith("drugbank-id") and child.attrib.get("primary") == "true":
                drugbank_id = child.text

            elif tag.endswith("name"):
                drug_name = child.text

            elif tag.endswith("indication"):
                if child.text:
                    indication_text = normalize(child.text)

        if not drugbank_id or not drug_name or not indication_text:
            elem.clear()
            continue

        drug_writer.writerow([drugbank_id, drug_name])
        drug_count += 1

        indication_tokens = meaningful_tokens(indication_text)

        # Match against ICD disorders
        for icd_id, data in icd_tokens_map.items():

            disorder_norm = data["norm"]
            disorder_tokens = data["tokens"]

            # 1️⃣ Exact match
            if disorder_norm == indication_text:
                link_writer.writerow([drugbank_id, icd_id, 0.95, "exact_match"])
                link_count += 1
                continue

            # 2️⃣ Contains match
            if disorder_norm in indication_text:
                link_writer.writerow([drugbank_id, icd_id, 0.85, "contains_match"])
                link_count += 1
                continue

            # 3️⃣ Strict semantic overlap
            if disorder_tokens:
                overlap = disorder_tokens.intersection(indication_tokens)
                overlap_ratio = len(overlap) / len(disorder_tokens)

                if overlap_ratio >= OVERLAP_THRESHOLD:
                    link_writer.writerow([drugbank_id, icd_id, 0.7, "semantic_overlap"])
                    link_count += 1

        elem.clear()

drug_csv.close()
link_csv.close()

print("\nExtraction complete.")
print(f"Drugs processed: {drug_count}")
print(f"Total links created: {link_count}")
