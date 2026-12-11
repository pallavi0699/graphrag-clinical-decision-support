#!/usr/bin/env python3
"""
normalize_llm_output.py

Reads llm_output/{symptoms.csv,treatments.csv,medications.csv,diagnostic_criteria.csv},
normalizes text, deduplicates concepts, and writes:

 - llm_output/llm_nodes.csv  (columns: id:ID,name,type)
 - llm_output/llm_rels.csv   (columns: :START_ID,:END_ID,:TYPE)

Run:
  python normalize_llm_output.py
"""
import csv
import os
import re
import hashlib

INPUT_DIR = "llm_output"
SYM_FILE = os.path.join(INPUT_DIR, "symptoms.csv")
TRT_FILE = os.path.join(INPUT_DIR, "treatments.csv")
MED_FILE = os.path.join(INPUT_DIR, "medications.csv")
CRIT_FILE = os.path.join(INPUT_DIR, "diagnostic_criteria.csv")

OUT_NODES = os.path.join(INPUT_DIR, "llm_nodes.csv")
OUT_RELS = os.path.join(INPUT_DIR, "llm_rels.csv")

def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    # replace underscores with spaces, collapse whitespace, fix multi-dashes
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    # fix obvious spacing issues around parentheses, commas
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*\(\s*", " (", s)
    s = re.sub(r"\s*\)\s*", ")", s)
    # trim again
    s = s.strip()
    return s

def id_for(name: str, kind: str) -> str:
    # stable id based on md5 of name+kind
    h = hashlib.md5((name + "|" + kind).encode("utf-8")).hexdigest()
    return f"{kind[:1].upper()}_{h}"

def read_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, newline="", encoding="utf-8") as fh:
        rdr = csv.reader(fh)
        headers = next(rdr, None)
        for r in rdr:
            if len(r) >= 2:
                rows.append((r[0], r[1]))
    return rows

def main():
    # load
    symptoms = read_rows(SYM_FILE)
    treatments = read_rows(TRT_FILE)
    medications = read_rows(MED_FILE)
    criteria = read_rows(CRIT_FILE)

    # mapping: normalized_name + type -> node_id
    nodes = {}  # (name, type) -> node_id
    nodes_meta = {}  # node_id -> (name, type)
    rels = []  # (start_entity_id, end_node_id, rel_type)

    def add_rows(rows, rel_type, kind_label):
        for ent_id, text in rows:
            norm = normalize_text(text)
            if not norm:
                continue
            key = (norm.lower(), kind_label)  # case-insensitive dedupe
            if key in nodes:
                nid = nodes[key]
            else:
                nid = id_for(norm.lower(), kind_label)
                nodes[key] = nid
                nodes_meta[nid] = (norm, kind_label)
            rels.append((ent_id, nid, rel_type))

    add_rows(symptoms, "HAS_SYMPTOM", "symptom")
    add_rows(treatments, "HAS_TREATMENT", "treatment")
    add_rows(medications, "HAS_MEDICATION", "medication")
    add_rows(criteria, "HAS_CRITERION", "criterion")

    # write nodes CSV
    with open(OUT_NODES, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id:ID", "name", "type"])
        for nid, (name, kind) in nodes_meta.items():
            writer.writerow([nid, name, kind])

    # write rels CSV
    with open(OUT_RELS, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([":START_ID", ":END_ID", ":TYPE"])
        for start, end, rtype in rels:
            writer.writerow([start, end, rtype])

    print("Wrote:", OUT_NODES, OUT_RELS)
    print("Concept nodes:", len(nodes_meta))
    print("Relationships:", len(rels))

if __name__ == "__main__":
    main()
