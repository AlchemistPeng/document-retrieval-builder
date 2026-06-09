from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from app.models.block import RawBlock


class BaseParser(ABC):
    supported_extensions: set[str] = set()

    @abstractmethod
    def parse(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        raise NotImplementedError

    def make_document_id(self, file_path: str) -> str:
        path = str(Path(file_path).expanduser().resolve())
        return uuid5(NAMESPACE_URL, path).hex


def get_parser_for_path(file_path: str) -> BaseParser:
    from app.parsers.csv_parser import CSVParser
    from app.parsers.docx_parser import DocxParser
    from app.parsers.epub_parser import EpubParser
    from app.parsers.excel_parser import ExcelParser
    from app.parsers.markdown_parser import MarkdownParser
    from app.parsers.pdf_parser import PDFParser

    suffix = Path(file_path).suffix.lower()
    parser_classes = [
        MarkdownParser,
        CSVParser,
        PDFParser,
        DocxParser,
        ExcelParser,
        EpubParser,
    ]
    for parser_class in parser_classes:
        if suffix in parser_class.supported_extensions:
            return parser_class()
    raise ValueError(f"Unsupported file extension: {suffix}")
