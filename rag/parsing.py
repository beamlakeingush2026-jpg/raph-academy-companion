from io import BytesIO
from pathlib import Path

from docx import Document
from pptx import Presentation
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt"}


def extract_pages(filename: str, content: bytes) -> list[dict]:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Supported file types are PDF, DOCX, PPTX, and TXT.")

    if extension == ".pdf":
        pages = []
        for number, page in enumerate(PdfReader(BytesIO(content)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"text": text, "page": number})
        return pages

    if extension == ".docx":
        document = Document(BytesIO(content))
        lines = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n".join(lines).strip()
        return [{"text": text, "page": None}] if text else []

    if extension == ".pptx":
        presentation = Presentation(BytesIO(content))
        pages = []
        for number, slide in enumerate(presentation.slides, start=1):
            lines = [
                shape.text.strip()
                for shape in slide.shapes
                if hasattr(shape, "text") and shape.text.strip()
            ]
            if lines:
                pages.append({"text": "\n".join(lines), "page": number})
        return pages

    text = content.decode("utf-8-sig", errors="replace").strip()
    return [{"text": text, "page": None}] if text else []
