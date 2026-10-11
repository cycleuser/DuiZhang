"""PDF text extraction and processing."""

import re
from typing import List

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..core.errors import PDFExtractionError
from ..core.config import Config


class PDFProcessor:
    """Handles PDF text extraction and chunking."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.pdf_rag.chunk_size,
            chunk_overlap=self.config.pdf_rag.chunk_overlap,
            length_function=len,
            add_start_index=True,
        )

    def extract_text(self, pdf_path: str) -> str:
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text.strip()
        except Exception as e:
            raise PDFExtractionError(f"Failed to extract text from {pdf_path}: {e}", pdf_path)

    def split_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        return self._text_splitter.split_text(text)

    def clean_text(self, text: str) -> str:
        text = re.sub(r"\n\s*\n", "\n\n", text)
        text = re.sub(r" +", " ", text)
        return text.strip()

    def process_pdf(self, pdf_path: str) -> List[str]:
        raw_text = self.extract_text(pdf_path)
        if not raw_text:
            raise PDFExtractionError(f"No text could be extracted from {pdf_path}", pdf_path)
        cleaned_text = self.clean_text(raw_text)
        chunks = self.split_text(cleaned_text)
        if not chunks:
            raise PDFExtractionError(f"No text chunks could be created from {pdf_path}", pdf_path)
        return chunks
