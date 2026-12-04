from pathlib import Path

from fpdf import FPDF


def create_text_pdf(output_path: Path, page_texts: list[str]) -> Path:
    pdf_document = FPDF()
    pdf_document.set_font("Helvetica", size=11)
    for page_text in page_texts:
        pdf_document.add_page()
        pdf_document.multi_cell(0, 6, page_text)
    pdf_document.output(str(output_path))
    return output_path
