#!/usr/bin/env python3
"""
llm_extract_local.py

Extracts ONLY:
- Symptoms
- Diagnostic criteria

From ICD-11 definitions using a local LM Studio server.

Outputs:
- llm_output/symptoms.csv
- llm_output/diagnostic_criteria.csv
"""

import os
import json
import csv
import time
import re
import argparse
import requests
from tqdm import tqdm

# ================= CONFIG =================
LM_SERVER = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "qwen2.5-7b-instruct-q4_k_m"

# ================= PROMPT =================
PROMPT = """
You are extracting structured clinical information from ICD-11 definitions.

Input:
- Disorder name
- ICD-11 definition text

Task:
Extract ONLY the following fields if explicitly stated or strongly implied.

1. symptoms:
   Observable clinical features.

2. diagnostic_criteria:
   Formal diagnostic requirements, thresholds, or defining conditions.

Rules:
- DO NOT invent information
- DO NOT include treatments
- DO NOT include medications
- If information is missing, return an empty list
- Return VALID JSON ONLY
- No markdown, no explanations

Return JSON exactly in this format:

{
  "symptoms": [],
  "diagnostic_criteria": []
}
"""

# ================= JSON HELPERS =================
def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else None

# ================= LLM CALL =================
def call_llm(title, definition):
    payload = {
        "model": MODEL_NAME,
        "messages": [{
            "role": "user",
            "content": PROMPT + f"\n\nDisorder: {title}\nDefinition: {definition}"
        }],
        "temperature": 0.0,
        "max_tokens": 600
    }

    r = requests.post(LM_SERVER, json=payload, timeout=120)
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]

    raw_json = extract_json(content)
    if not raw_json:
        raise ValueError("No JSON found")

    return json.loads(raw_json)

# ================= MAIN =================
def main(input_file, out_dir, sleep):
    os.makedirs(out_dir, exist_ok=True)

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    entities = []
    for eid, obj in data.items():
        title = obj.get("title", {}).get("@value", "")
        definition = obj.get("definition", {}).get("@value", "")
        if title and definition:
            entities.append((eid.split("/")[-1], title, definition))

    print(f"Total entities loaded: {len(entities)}")

    sym_file = open(f"{out_dir}/symptoms.csv", "w", newline="", encoding="utf-8")
    crit_file = open(f"{out_dir}/diagnostic_criteria.csv", "w", newline="", encoding="utf-8")

    sym_writer = csv.writer(sym_file)
    crit_writer = csv.writer(crit_file)

    sym_writer.writerow(["entity_id", "symptom"])
    crit_writer.writerow(["entity_id", "criterion"])

    success = 0

    for eid, title, definition in tqdm(entities, desc="Extracting"):
        try:
            out = call_llm(title, definition)

            for s in out.get("symptoms", []):
                sym_writer.writerow([eid, s])

            for c in out.get("diagnostic_criteria", []):
                crit_writer.writerow([eid, c])

            success += 1
            time.sleep(sleep)

        except Exception as e:
            print(f"[SKIP] {eid} – {title}: {e}")

    sym_file.close()
    crit_file.close()

    print("\nExtraction complete")
    print(f"Entities processed successfully: {success}")

# ================= CLI =================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="chapter06_entities.json")
    parser.add_argument("--out", default="llm_output")
    parser.add_argument("--sleep", type=float, default=0.3)
    args = parser.parse_args()

    main(args.input, args.out, args.sleep)
