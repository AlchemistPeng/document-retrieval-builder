from __future__ import annotations

from pathlib import Path

from app.models.block import RawBlock
from app.parsers.base import BaseParser


class ExcelParser(BaseParser):
    supported_extensions = {".xlsx", ".xls"}

    def parse(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        suffix = Path(file_path).suffix.lower()
        if suffix == ".xlsx":
            return self._parse_xlsx(file_path, document_id)
        return self._parse_xls(file_path, document_id)

    def _parse_xlsx(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ImportError("openpyxl is required to parse .xlsx files.") from exc

        document_id = document_id or self.make_document_id(file_path)
        workbook = load_workbook(file_path, read_only=True, data_only=True)
        blocks: list[RawBlock] = []
        order = 0
        for sheet in workbook.worksheets:
            rows = []
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(value.strip() for value in values):
                    rows.append(values)
                if len(rows) >= 20:
                    break
            text = "\n".join(" | ".join(row) for row in rows)
            metadata = {
                "source": "openpyxl",
                "sheet_name": sheet.title,
                "used_range": sheet.calculate_dimension(),
                "row_count": sheet.max_row,
                "column_count": sheet.max_column,
                "sample_rows": rows[:10],
            }
            blocks.append(
                RawBlock(
                    block_id=f"{document_id}:block:{order:06d}",
                    document_id=document_id,
                    order=order,
                    text=text,
                    block_type="sheet",
                    metadata=metadata,
                )
            )
            order += 1
        workbook.close()
        return blocks

    def _parse_xls(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas and xlrd are required to parse .xls files.") from exc

        document_id = document_id or self.make_document_id(file_path)
        sheets = pd.read_excel(file_path, sheet_name=None, engine="xlrd")
        blocks: list[RawBlock] = []
        for order, (sheet_name, frame) in enumerate(sheets.items()):
            sample = frame.head(10).fillna("")
            text = sample.to_csv(index=False)
            blocks.append(
                RawBlock(
                    block_id=f"{document_id}:block:{order:06d}",
                    document_id=document_id,
                    order=order,
                    text=text,
                    block_type="sheet",
                    metadata={
                        "source": "pandas-xlrd",
                        "sheet_name": sheet_name,
                        "row_count": int(len(frame)),
                        "column_count": int(len(frame.columns)),
                        "columns": [str(column) for column in frame.columns],
                        "sample_rows": sample.astype(str).values.tolist(),
                    },
                )
            )
        return blocks
