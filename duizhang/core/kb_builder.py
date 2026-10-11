"""Knowledge base building and management using FAISS."""

import hashlib
import json
import os
import shutil
import tempfile
from typing import Dict, Optional, Tuple

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from ..core.config import Config
from ..core.errors import KnowledgeBaseError
from ..core.pdf_processor import PDFProcessor
from ..core.ollama_client import OllamaClient


class KnowledgeBaseBuilder:
    """Builds and manages FAISS-based knowledge bases from PDFs."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.config.ensure_directories()
        self._embeddings = OllamaEmbeddings(
            model=self.config.ollama.embed_model,
            base_url=self.config.ollama.base_url,
        )
        self._processor = PDFProcessor(self.config)
        self._filename_mapping: Dict[str, str] = {}
        self._load_mapping()

    def _load_mapping(self) -> None:
        mapping_file = os.path.join(self.config.paths.kb_dir, "filename_mapping.json")
        if os.path.exists(mapping_file):
            try:
                with open(mapping_file, "r", encoding="utf-8") as f:
                    self._filename_mapping = json.load(f)
            except Exception:
                self._filename_mapping = {}

    def _save_mapping(self) -> None:
        mapping_file = os.path.join(self.config.paths.kb_dir, "filename_mapping.json")
        with open(mapping_file, "w", encoding="utf-8") as f:
            json.dump(self._filename_mapping, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _create_safe_filename(text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()[:8]

    def _get_kb_path(self, safe_name: str) -> str:
        kb_path = os.path.join(self.config.paths.kb_dir, safe_name)
        if len(kb_path) > self.config.pdf_rag.max_path_length:
            kb_path = os.path.join(self.config.paths.kb_dir, safe_name[:4])
        return kb_path

    def build(self, pdf_path: str, force_rebuild: bool = False) -> Tuple[FAISS, str]:
        file_name = os.path.basename(pdf_path)
        base_name = os.path.splitext(file_name)[0]
        safe_name = self._create_safe_filename(file_name)

        self._filename_mapping[safe_name] = base_name
        self._save_mapping()

        kb_path = self._get_kb_path(safe_name)
        index_path = os.path.join(kb_path, "index.faiss")

        if os.path.exists(index_path) and not force_rebuild:
            try:
                vectordb = FAISS.load_local(kb_path, self._embeddings, allow_dangerous_deserialization=True)
                return vectordb, base_name
            except Exception:
                if os.path.exists(kb_path):
                    shutil.rmtree(kb_path)

        if force_rebuild and os.path.exists(kb_path):
            shutil.rmtree(kb_path)

        os.makedirs(kb_path, exist_ok=True)

        chunks = self._processor.process_pdf(pdf_path)
        vectordb = FAISS.from_texts(chunks, self._embeddings)

        try:
            vectordb.save_local(kb_path)
        except Exception:
            temp_kb_path = os.path.join(tempfile.gettempdir(), f"kb_{safe_name}")
            os.makedirs(temp_kb_path, exist_ok=True)
            vectordb.save_local(temp_kb_path)

        return vectordb, base_name

    def load_existing(self, pdf_path: str) -> Optional[Tuple[FAISS, str]]:
        file_name = os.path.basename(pdf_path)
        safe_name = self._create_safe_filename(file_name)
        kb_path = self._get_kb_path(safe_name)
        index_path = os.path.join(kb_path, "index.faiss")

        if os.path.exists(index_path):
            try:
                vectordb = FAISS.load_local(kb_path, self._embeddings, allow_dangerous_deserialization=True)
                base_name = self._filename_mapping.get(safe_name, os.path.splitext(file_name)[0])
                return vectordb, base_name
            except Exception:
                pass
        return None
