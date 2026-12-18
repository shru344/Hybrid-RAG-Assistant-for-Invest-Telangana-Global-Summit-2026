import requests
import fitz
from rag.config import PDF_PATH, PDF_URL, DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def download_pdf():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not PDF_PATH.exists():
        response = requests.get(PDF_URL, timeout=60)
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise ValueError("The downloaded file does not look like a PDF.")
        PDF_PATH.write_bytes(response.content)
    return PDF_PATH

def load_pages():
    path = download_pdf()
    pages = []
    with fitz.open(path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_num, "text": text})
    if not pages:
        raise ValueError("No selectable text found in the PDF. It may require OCR.")
    return pages

def fixed_chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Fixed character windows with overlap; avoids losing boundary context."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0.")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks

def build_documents():
    documents = []
    for page in load_pages():
        for chunk_id, chunk in enumerate(fixed_chunk_text(page["text"])):
            documents.append({
                "text": chunk,
                "page": page["page"],
                "chunk_id": chunk_id,
                "source": PDF_PATH.name
            })
    return documents
