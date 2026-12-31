"""Text normalization and recursive chunking utilities for RAG ingestion."""

import re
from typing import List

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Normalize whitespace and strip null bytes before embedding."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_documents(
    documents: List[LCDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[LCDocument]:
    """Split documents into overlapping chunks while preserving metadata."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    cleaned: List[LCDocument] = []
    for doc in documents:
        normalized = clean_text(doc.page_content)
        if normalized:
            cleaned.append(LCDocument(page_content=normalized, metadata=dict(doc.metadata)))

    chunks = splitter.split_documents(cleaned)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks
