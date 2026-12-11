from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# data/real_cases
REAL_CASES_DIR = PROJECT_ROOT / "data" / "real_cases"

# Input PDFs
INPUT_PDF_DIR = REAL_CASES_DIR / "input_pdfs"

# Extracted text from PDFs
EXTRACTED_TEXT_DIR = REAL_CASES_DIR / "extracted_text"

# Final clinical narratives
CLINICAL_NARRATIVE_DIR = REAL_CASES_DIR / "clinical_narratives"

# Create folders if they don't exist
INPUT_PDF_DIR.mkdir(parents=True, exist_ok=True)
EXTRACTED_TEXT_DIR.mkdir(parents=True, exist_ok=True)
CLINICAL_NARRATIVE_DIR.mkdir(parents=True, exist_ok=True)