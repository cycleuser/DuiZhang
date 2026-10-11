"""CLI entry point for PDF RAG pipeline."""

import argparse
import glob
import time
from typing import List, Tuple

from tqdm import tqdm

from ..core.config import Config
from ..core.kb_builder import KnowledgeBaseBuilder
from ..core.summarizer import Summarizer
from .report_generator import ReportGenerator


class PDFRAGPipeline:
    """Orchestrates the full PDF-to-report RAG pipeline."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.config.ensure_directories()
        self._kb_builder = KnowledgeBaseBuilder(self.config)
        self._summarizer = Summarizer(self.config)
        self._report_generator = ReportGenerator(self.config)

    def run(
        self,
        force_rebuild: bool = False,
        force_regenerate: bool = False,
        force_report: bool = False,
    ) -> None:
        pdf_files = glob.glob(f"{self.config.paths.base_dir}/*.pdf")
        if not pdf_files:
            print(f"No PDF files found in {self.config.paths.base_dir}")
            return

        print(f"Found {len(pdf_files)} PDF files")

        summaries = {} if force_regenerate else self._summarizer.load_existing_summaries()
        processed_files: List[str] = []
        failed_files: List[Tuple[str, str]] = []

        for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
            try:
                base_name = self._get_base_name(pdf_file)
                if base_name in summaries and not force_regenerate:
                    continue

                vectordb, doc_name = self._kb_builder.build(pdf_file, force_rebuild=force_rebuild)
                summary = self._summarizer.generate(vectordb, doc_name, force_regenerate=force_regenerate)
                summaries[doc_name] = summary
                processed_files.append(doc_name)
                time.sleep(self.config.pdf_rag.request_delay)

            except Exception as e:
                failed_files.append((pdf_file, str(e)))

        if failed_files:
            with open(self.config.paths.failed_files_log, "w", encoding="utf-8") as f:
                for file_path, error in failed_files:
                    f.write(f"File: {file_path}\nError: {error}\n\n")
            print(f"{len(failed_files)} files failed, see {self.config.paths.failed_files_log}")

        if summaries or force_report:
            if not summaries:
                print("No summaries available, cannot generate report")
                return
            print("Generating final report...")
            self._report_generator.generate(summaries)
            print("Processing complete!")
            if processed_files:
                print(f"Processed {len(processed_files)} new documents")
            print(f"Integrated {len(summaries)} summaries, {len(failed_files)} failed")
        else:
            print("No documents were successfully processed")

    @staticmethod
    def _get_base_name(pdf_path: str) -> str:
        import os
        return os.path.splitext(os.path.basename(pdf_path))[0]


def main():
    parser = argparse.ArgumentParser(description="PDF RAG Pipeline for DuiZhang")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild knowledge bases")
    parser.add_argument("--force-regenerate", action="store_true", help="Force regenerate summaries")
    parser.add_argument("--force-report", action="store_true", help="Force regenerate final report")
    parser.add_argument("--data-dir", type=str, default=None, help="Data directory path")
    args = parser.parse_args()

    config = Config()
    if args.data_dir:
        config.paths._data_dir = args.data_dir
        config.ensure_directories()

    pipeline = PDFRAGPipeline(config)
    pipeline.run(
        force_rebuild=args.force_rebuild,
        force_regenerate=args.force_regenerate,
        force_report=args.force_report,
    )


if __name__ == "__main__":
    main()
