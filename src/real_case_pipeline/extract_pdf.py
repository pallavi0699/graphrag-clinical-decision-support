import re
from pathlib import Path

import fitz  # PyMuPDF
from tqdm import tqdm

from src.real_case_pipeline.config import (
    INPUT_PDF_DIR,
    EXTRACTED_TEXT_DIR,
)


def save_text(text: str, output_path: Path):
    """
    Save text to a UTF-8 encoded file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extract text from a PDF while preserving page boundaries.
    """
    doc = fitz.open(pdf_path)

    pages = []

    for page_num, page in enumerate(doc, start=1):

        page_text = page.get_text("text")

        pages.append(
            f"\n\n========== PAGE {page_num} ==========\n\n"
            + page_text
        )

    doc.close()

    return "\n".join(pages)


def clean_text(text: str) -> str:
    """
    Clean psychotherapy case reports while preserving
    clinically relevant information.
    """

    # ---------------------------------------------------------
    # Remove page markers
    # ---------------------------------------------------------
    text = re.sub(
        r"========== PAGE \d+ ==========",
        "",
        text,
    )

    # ---------------------------------------------------------
    # Remove email addresses
    # ---------------------------------------------------------
    text = re.sub(
        r"\S+@\S+",
        "",
        text,
    )

    # ---------------------------------------------------------
    # Remove URLs
    # ---------------------------------------------------------
    text = re.sub(
        r"http\S+",
        "",
        text,
    )

    # ---------------------------------------------------------
    # Remove copyright notices
    # ---------------------------------------------------------
    text = re.sub(
        r"\[copyright.*?\]",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # ---------------------------------------------------------
    # Remove standalone page numbers
    # ---------------------------------------------------------
    text = re.sub(
        r"\n\s*\d+\s*\n",
        "\n",
        text,
    )

    # ---------------------------------------------------------
    # Remove excessive blank lines
    # ---------------------------------------------------------
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    # ---------------------------------------------------------
    # Stop before references
    # ---------------------------------------------------------
    stop_patterns = [
        "\nREFERENCES",
        "\nReferences",
        "\nBIBLIOGRAPHY",
        "\nBibliography",
    ]

    for pattern in stop_patterns:
        if pattern in text:
            text = text.split(pattern)[0]
            break

    return text.strip()


def extract_all_pdfs():
    """
    Extract and clean all PDFs in the input directory.
    """

    pdf_files = sorted(INPUT_PDF_DIR.glob("*.pdf"))

    if len(pdf_files) == 0:
        print("❌ No PDF files found.")
        return

    print(f"\nFound {len(pdf_files)} PDF(s).\n")

    for pdf_path in tqdm(pdf_files):

        try:

            print(f"Processing: {pdf_path.name}")

            raw_text = extract_text_from_pdf(pdf_path)

            cleaned_text = clean_text(raw_text)

            output_file = EXTRACTED_TEXT_DIR / f"{pdf_path.stem}.txt"

            save_text(cleaned_text, output_file)

        except Exception as e:

            print(f"\n❌ Failed: {pdf_path.name}")

            print(e)

    print("\n========================================")
    print("✅ PDF extraction completed successfully!")
    print("========================================")


if __name__ == "__main__":
    extract_all_pdfs()