import pdfplumber

def load_pdf_text(pdf_path: str) -> str:
    """Load and extract text from a PDF file."""
    text = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
    except Exception as e:
        print(f"Error loading PDF: {e}")
        return ""
    return "\n".join(text)
