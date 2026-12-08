from typing import List, Dict, Any
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def parse_and_chunk_pdf(file_path: str, source_name: str) -> List[Dict[str, Any]]:
    reader = PdfReader(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        if not raw_text.strip():
            continue
        for piece in splitter.split_text(raw_text):
            chunks.append({
                "text": piece.strip(),
                "source": source_name,
                "page": page_num,
            })
    return chunks
