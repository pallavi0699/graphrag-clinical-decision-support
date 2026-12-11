from pathlib import Path
from pypdf import PdfReader
from tqdm import tqdm

PDF_DIR = Path("NICE_guidelines/pdfs")
OUT_DIR = Path("NICE_guidelines/text")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

for pdf in tqdm(list(PDF_DIR.glob("*.pdf")), desc="Extracting NICE text"):
    text = extract_pdf_text(pdf)
    out_path = OUT_DIR / f"{pdf.stem}.txt"
    out_path.write_text(text, encoding="utf-8")
