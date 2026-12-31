"""Document loaders for PDF, DOCX, TXT, and Markdown files."""

from pathlib import Path
from typing import List

from docx import Document as DocxDocument
from langchain_core.documents import Document as LCDocument
from pypdf import PdfReader

from app.core.exceptions import AppError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}


def load_document(file_path: str | Path) -> List[LCDocument]:
    """Load a supported file into LangChain Document objects."""
    path = Path(file_path)
    if not path.exists():
        raise AppError(f"File not found: {path.name}", status_code=404, code="FILE_NOT_FOUND")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise AppError(f"Unsupported file type '{ext}'", status_code=400, code="UNSUPPORTED_FILE_TYPE")

    if ext == ".pdf":
        reader = PdfReader(str(path))
        return [
            LCDocument(
                page_content=(page.extract_text() or "").strip(),
                metadata={"source": path.name, "source_type": "pdf", "page_number": i + 1},
            )
            for i, page in enumerate(reader.pages)
            if (page.extract_text() or "").strip()
        ]

    if ext == ".docx":
        doc = DocxDocument(str(path))
        text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        return [LCDocument(page_content=text, metadata={"source": path.name, "source_type": "docx"})] if text else []

    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [LCDocument(page_content=text, metadata={"source": path.name, "source_type": ext.lstrip(".")})] if text else []
