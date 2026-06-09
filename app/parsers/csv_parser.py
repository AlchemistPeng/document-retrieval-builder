from __future__ import annotations

import csv
from pathlib import Path

from app.models.block import RawBlock
from app.parsers.base import BaseParser


class CSVParser(BaseParser):
    supported_extensions = {".csv"}

    def parse(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        path = Path(file_path)
        document_id = document_id or self.make_document_id(file_path)
        encoding, text = self._read_text(path)
        sample = text[:4096]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(text.splitlines(), dialect))
        columns = rows[0] if rows else []
        data_rows = rows[1:] if columns else rows
        sample_rows = data_rows[:10]
        preview_lines = []
        if columns:
            preview_lines.append(" | ".join(columns))
        preview_lines.extend(" | ".join(row) for row in sample_rows)
        metadata = {
            "encoding": encoding,
            "delimiter": dialect.delimiter,
            "columns": columns,
            "row_count": len(data_rows),
            "column_count": max((len(row) for row in rows), default=0),
            "sample_rows": sample_rows,
        }
        return [
            RawBlock(
                block_id=f"{document_id}:block:000000",
                document_id=document_id,
                order=0,
                text="\n".join(preview_lines),
                block_type="table_region",
                metadata=metadata,
            )
        ]

    def _read_text(self, path: Path) -> tuple[str, str]:
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
            try:
                return encoding, path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        return "utf-8", path.read_text(encoding="utf-8", errors="replace")
