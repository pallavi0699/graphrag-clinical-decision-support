
"""
extract_case.py

Version 2

Pipeline

Published Psychotherapy Case Report
            ↓
PDF Text Extraction
            ↓
Rule-based Section Extraction
            ↓
Chunking
            ↓
Gemma Evidence Extraction
            ↓
Merge Evidence
            ↓
Gemma Narrative Generation
            ↓
clinical_narratives/*.txt
"""

import re
import time
from pathlib import Path

import requests
from tqdm import tqdm

from src.real_case_pipeline.config import REAL_CASES_DIR
from src.real_case_pipeline.prompts import (
    CLINICAL_EVIDENCE_PROMPT,
    CASE_NARRATIVE_PROMPT,
)

# ==========================================================
# Configuration
# ==========================================================

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

MODEL_NAME = "gemma-3-4b-instruct-psych8k"

INPUT_FOLDER = REAL_CASES_DIR / "extracted_text"

OUTPUT_FOLDER = REAL_CASES_DIR / "clinical_narratives"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# ==========================================================
# LLM Client
# ==========================================================

def call_llm(
    prompt,
    temperature=0.1,
    max_tokens=1200,
    retries=3,
):
    """
    Call LM Studio.
    """

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(retries):

        try:

            response = requests.post(
                LM_STUDIO_URL,
                json=payload,
                timeout=600
            )

            response.raise_for_status()

            return response.json()["choices"][0]["message"]["content"]

        except Exception as e:

            print(f"Retry {attempt+1}/{retries}")

            print(e)

            time.sleep(5)

    raise RuntimeError("LM Studio request failed.")

# ==========================================================
# File Helpers
# ==========================================================

def read_case(path: Path):

    with open(path, "r", encoding="utf-8") as f:

        return f.read()


def save_case(text, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as f:

        f.write(text)

# ==========================================================
# Rule-Based Section Extraction
# ==========================================================

START_MARKERS = {

    "case presentation":5,
    "case description":5,
    "client information":5,
    "client":4,
    "patient":4,
    "assessment":4,
    "background information":3,
    "presenting problem":5,
    "clinical history":5,
    "history":2,
}

END_MARKERS = {

    "discussion":5,
    "references":5,
    "appendix":5,
    "limitations":4,
    "conclusion":4,
}


def find_best_marker(text, markers):

    text_lower = text.lower()

    best_position = None
    best_score = -1
    best_marker = None

    for marker, score in markers.items():

        position = text_lower.find(marker)

        if position == -1:
            continue

        if best_position is None:

            best_position = position
            best_score = score
            best_marker = marker

            continue

        if score > best_score:

            best_position = position
            best_score = score
            best_marker = marker

        elif score == best_score:

            if position < best_position:

                best_position = position
                best_marker = marker

    return best_position, best_marker


def extract_case_section(text):

    """
    Remove theory, literature review,
    discussion and references.

    Keep only the patient section.
    """

    start_position, start_marker = find_best_marker(
        text,
        START_MARKERS
    )

    if start_position is not None:

        print(f"Starting at: {start_marker}")

        text = text[start_position:]

    end_position, end_marker = find_best_marker(
        text,
        END_MARKERS
    )

    if end_position is not None:

        print(f"Stopping before: {end_marker}")

        text = text[:end_position]

    print(
        f"Case section length: {len(text):,} characters"
    )

    return text

# ==========================================================
# Cleaning
# ==========================================================

def clean_case_text(text):

    text = re.sub(r"\n{3,}", "\n\n", text)

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(
        r"========== PAGE \d+ ==========",
        "",
        text
    )

    return text.strip()

# ==========================================================
# Chunking
# ==========================================================

def chunk_text(
    text,
    chunk_size=18000,
    overlap=1000,
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(
            text[start:end]
        )

        start += chunk_size - overlap

    print(f"Generated {len(chunks)} chunk(s).")

    return chunks

# ==========================================================
# Evidence Extraction
# ==========================================================

def extract_evidence(case_text):

    chunks = chunk_text(case_text)

    extracted_chunks = []

    for i, chunk in enumerate(chunks, start=1):

        print("\n" + "=" * 60)
        print(f"Chunk {i}/{len(chunks)}")
        print("=" * 60)

        prompt = CLINICAL_EVIDENCE_PROMPT.format(
            case_text=chunk
        )

        response = call_llm(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1200
        )

        response = response.strip()

        if response.upper() == "NO PATIENT INFORMATION":

            print("Skipped.")

            continue

        extracted_chunks.append(
            f"""

==============================
CHUNK {i}
==============================

{response}

"""
        )

    return extracted_chunks


# ==========================================================
# Merge Evidence
# ==========================================================

def merge_evidence(evidence_chunks):

    return "\n".join(evidence_chunks)


# ==========================================================
# Narrative Generation
# ==========================================================

def generate_case_narrative(merged_evidence):

    print("\nGenerating final narrative...\n")

    prompt = CASE_NARRATIVE_PROMPT.format(
        clinical_evidence=merged_evidence
    )

    narrative = call_llm(
        prompt=prompt,
        temperature=0.0,
        max_tokens=1400
    )

    return narrative.strip()


# ==========================================================
# Process One Paper
# ==========================================================

def process_case(case_file):

    print("\n" + "=" * 70)
    print(case_file.name)
    print("=" * 70)

    output_file = OUTPUT_FOLDER / case_file.name

    evidence_file = OUTPUT_FOLDER / f"{case_file.stem}_evidence.txt"

    # Resume support

    if output_file.exists():

        print("Already processed.")

        return

    # -------------------------------------------------

    text = read_case(case_file)

    text = extract_case_section(text)

    text = clean_case_text(text)

    if len(text) < 1000:

        print("Case section too small.")

        return

    evidence_chunks = extract_evidence(text)

    if len(evidence_chunks) == 0:

        print("No patient information extracted.")

        return

    merged = merge_evidence(evidence_chunks)

    save_case(
        merged,
        evidence_file
    )

    narrative = generate_case_narrative(
        merged
    )

    save_case(
        narrative,
        output_file
    )

    print("\nSaved.")

    print(output_file)


# ==========================================================
# Main
# ==========================================================

def main():


    case_files = sorted(
        INPUT_FOLDER.glob("*.txt")
    )

    print("\n")
    print("=" * 70)
    print(f"Found {len(case_files)} case(s)")
    print("=" * 70)

    for case in tqdm(case_files):

        try:

            process_case(case)

        except KeyboardInterrupt:

            print("\nInterrupted.")

            break

        except Exception as e:

            print("\nFailed.")

            print(e)

            continue

    print("\nDone.")


# ==========================================================
# Entry
# ==========================================================

if __name__ == "__main__":

    main()

