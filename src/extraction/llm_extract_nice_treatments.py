#!/usr/bin/env python3
"""
Enhanced NICE guideline treatment extractor
Uses LM Studio local server
Optimized for high recall extraction
"""

import os
import csv
import json
import time
import re
import requests
from tqdm import tqdm
from pypdf import PdfReader

# =========================
# CONFIG
# =========================

LM_SERVER = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "qwen2.5-7b-instruct-q4_k_m"

INDEX_CSV = "NICE_guidelines/NICE_guidelines.csv"
PDF_FOLDER = "NICE_guidelines/pdfs"
OUTPUT_CSV = "nice_treatments.csv"

CHUNK_SIZE = 4000  # Increased for better context

# =========================
# PROMPT
# =========================

PROMPT = """
You are extracting evidence-based treatment recommendations from NICE clinical guidelines.

The input text is from an official NICE guideline PDF.

Extract ALL treatment recommendations for the disorder mentioned.

NICE recommendations often start with:
- Offer
- Consider
- Do not offer
- Recommend
- Provide

Include:
- Psychological therapies
- Behavioural interventions
- Lifestyle interventions
- Service recommendations
- Pharmacological treatments (medications)
- Combined treatments

Exclude:
- Epidemiology
- Diagnostic descriptions
- Administrative statements
- References

Return ONLY valid JSON:

{
  "treatments": [
    "treatment 1",
    "treatment 2"
  ]
}
"""

# =========================
# PDF TEXT EXTRACTION
# =========================

def extract_pdf_text(path):
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

# =========================
# NICE FILTERING
# =========================

def filter_recommendations(text):
    triggers = ["offer", "consider", "recommend", "provide", "do not offer"]
    lines = text.split("\n")
    filtered = [l for l in lines if any(t in l.lower() for t in triggers)]
    return "\n".join(filtered)

# =========================
# JSON CLEANING
# =========================

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return None

# =========================
# LLM CALL
# =========================

def call_llm(disorder, text_chunk):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": f"Disorder: {disorder}\n\n{PROMPT}\n\nText:\n{text_chunk}"}
        ],
        "temperature": 0,
        "max_tokens": 800
    }

    try:
        r = requests.post(LM_SERVER, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        content = data["choices"][0]["message"]["content"]

        json_text = extract_json(content)
        if not json_text:
            return []

        parsed = json.loads(json_text)
        return parsed.get("treatments", [])

    except Exception as e:
        print("[WARN] LLM call failed:", e)
        return []

# =========================
# MAIN
# =========================

def main():
    if not os.path.exists(INDEX_CSV):
        print("CSV not found:", INDEX_CSV)
        return

    if not os.path.exists(PDF_FOLDER):
        print("PDF folder not found:", PDF_FOLDER)
        return

    treatments_written = 0
    all_rows = []

    print("Loading NICE guideline index...")

    with open(INDEX_CSV, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        print("Detected CSV headers:", headers)
        rows = list(reader)

    print(f"Loaded {len(rows)} NICE guidelines")

    for row in tqdm(rows, desc="Processing NICE PDFs"):
        nice_id = row.get("nice_id", "").strip()
        disorder = row.get("disorder_name", "").strip()

        if not nice_id:
            continue

        pdf_path = os.path.join(PDF_FOLDER, f"{nice_id}.pdf")

        if not os.path.exists(pdf_path):
            print(f"[SKIP] Missing PDF for {nice_id}")
            continue

        text = extract_pdf_text(pdf_path)

        if not text.strip():
            continue

        filtered_text = filter_recommendations(text)

        if not filtered_text.strip():
            continue

        # Chunking
        for i in range(0, len(filtered_text), CHUNK_SIZE):
            chunk = filtered_text[i:i+CHUNK_SIZE]
            treatments = call_llm(disorder, chunk)

            for t in treatments:
                cleaned = t.strip()
                if cleaned:
                    all_rows.append([nice_id, disorder, cleaned])
                    treatments_written += 1

            time.sleep(0.3)

    # Remove duplicates
    unique_rows = list({tuple(row) for row in all_rows})

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["nice_id", "disorder_name", "treatment"])
        writer.writerows(unique_rows)

    print("\nExtraction complete!")
    print("Treatments written:", len(unique_rows))
    print("Output file:", OUTPUT_CSV)

# =========================

if __name__ == "__main__":
    main()
