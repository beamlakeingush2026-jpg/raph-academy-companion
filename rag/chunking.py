import re


def split_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    cleaned = re.sub(r"[^\S\r\n]+", " ", text).strip()
    if not cleaned:
        return []

    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_pages(pages: list[dict], chunk_size: int = 1200, overlap: int = 180) -> list[dict]:
    chunks = []
    for source_page in pages:
        for text in split_text(source_page["text"], chunk_size, overlap):
            chunks.append({"text": text, "page": source_page.get("page")})
    return chunks
