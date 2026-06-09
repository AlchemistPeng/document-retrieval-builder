from __future__ import annotations

from pathlib import Path
from typing import Any

from app.models.block import RawBlock
from app.parsers.base import BaseParser


class PDFParser(BaseParser):
    supported_extensions = {".pdf"}

    def parse(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        try:
            import fitz
        except ImportError as exc:
            raise ImportError("PyMuPDF is required to parse PDF files. Install pymupdf>=1.24.") from exc

        document_id = document_id or self.make_document_id(file_path)
        blocks: list[RawBlock] = []
        order = 0
        with fitz.open(file_path) as doc:
            for page_index, page in enumerate(doc, start=1):
                page_table_regions = _extract_page_tables(page, page_index)
                page_dict = page.get_text("dict")
                page_items: list[dict] = []
                for raw_block in page_dict.get("blocks", []):
                    if raw_block.get("type") != 0:
                        continue
                    for line in raw_block.get("lines", []):
                        spans = [span for span in line.get("spans", []) if span.get("text", "").strip()]
                        if not spans:
                            continue
                        text = "".join(span.get("text", "") for span in spans).strip()
                        if not text:
                            continue
                        sizes = [float(span.get("size", 0.0)) for span in spans if span.get("size")]
                        font_size = max(sizes) if sizes else None
                        font_name = spans[0].get("font")
                        is_bold = any("bold" in str(span.get("font", "")).lower() for span in spans)
                        bbox = tuple(float(value) for value in line.get("bbox", raw_block.get("bbox", (0, 0, 0, 0))))
                        page_items.append(
                            {
                                "kind": "text_line",
                                "text": text,
                                "bbox": bbox,
                                "font_size": font_size,
                                "font_name": font_name,
                                "is_bold": is_bold,
                            }
                        )
                table_bboxes = [region["bbox"] for region in page_table_regions]
                text_items = [item for item in page_items if not _bbox_overlaps_any(item["bbox"], table_bboxes)]
                table_items = [_with_caption(region, text_items) for region in page_table_regions]
                all_items = sorted(text_items + table_items, key=lambda item: (_bbox_top(item["bbox"]), _bbox_left(item["bbox"])))
                for item in all_items:
                    if item["kind"] == "table_region":
                        metadata = {
                            "source": "pymupdf.find_tables",
                            "page_width": page.rect.width,
                            "page_height": page.rect.height,
                            "table_index": item["table_index"],
                            "caption": item.get("caption"),
                            "columns": item.get("columns", []),
                            "row_count": item.get("row_count", 0),
                            "column_count": item.get("column_count", 0),
                            "rows": item.get("rows", []),
                            "is_table": True,
                        }
                        blocks.append(
                            RawBlock(
                                block_id=f"{document_id}:block:{order:06d}",
                                document_id=document_id,
                                order=order,
                                text=item["text"],
                                block_type="table_region",
                                page_start=page_index,
                                page_end=page_index,
                                bbox=item["bbox"],
                                metadata=metadata,
                            )
                        )
                    else:
                        blocks.append(
                            RawBlock(
                                block_id=f"{document_id}:block:{order:06d}",
                                document_id=document_id,
                                order=order,
                                text=item["text"],
                                block_type="text_line",
                                page_start=page_index,
                                page_end=page_index,
                                bbox=item["bbox"],
                                font_size=item["font_size"],
                                font_name=item["font_name"],
                                is_bold=item["is_bold"],
                                metadata={"source": "pymupdf", "page_width": page.rect.width, "page_height": page.rect.height},
                            )
                        )
                    order += 1
        return blocks

    @staticmethod
    def extract_outline(file_path: str) -> list[dict]:
        try:
            import fitz
        except ImportError as exc:
            raise ImportError("PyMuPDF is required to extract PDF outline.") from exc
        if not Path(file_path).exists():
            return []
        with fitz.open(file_path) as doc:
            return [
                {"level": int(level), "title": str(title).strip(), "page": int(page)}
                for level, title, page in doc.get_toc(simple=True)
                if str(title).strip()
            ]


def _extract_page_tables(page: Any, page_index: int) -> list[dict]:
    try:
        finder = page.find_tables()
    except Exception:
        return []
    tables = getattr(finder, "tables", []) or []
    regions: list[dict] = []
    for table_index, table in enumerate(tables):
        try:
            rows = _normalize_table_rows(table.extract())
        except Exception:
            continue
        if not rows or not any(any(cell for cell in row) for row in rows):
            continue
        bbox = tuple(float(value) for value in getattr(table, "bbox", (0, 0, 0, 0)))
        columns = _infer_columns(rows)
        regions.append(
            {
                "kind": "table_region",
                "table_index": table_index,
                "bbox": bbox,
                "rows": rows,
                "columns": columns,
                "row_count": len(rows),
                "column_count": max((len(row) for row in rows), default=0),
                "text": _table_to_markdown(rows, caption=None, page_index=page_index),
            }
        )
    return regions


def _normalize_table_rows(rows: Any) -> list[list[str]]:
    normalized: list[list[str]] = []
    for row in rows or []:
        normalized_row = []
        for cell in row or []:
            text = "" if cell is None else " ".join(str(cell).split())
            normalized_row.append(text)
        if any(cell for cell in normalized_row):
            normalized.append(normalized_row)
    width = max((len(row) for row in normalized), default=0)
    if width:
        normalized = [row + [""] * (width - len(row)) for row in normalized]
    return normalized


def _infer_columns(rows: list[list[str]]) -> list[str]:
    if not rows:
        return []
    first = rows[0]
    if any(cell for cell in first):
        return [cell or f"column_{index + 1}" for index, cell in enumerate(first)]
    return [f"column_{index + 1}" for index in range(max((len(row) for row in rows), default=0))]


def _table_to_markdown(rows: list[list[str]], caption: str | None, page_index: int | None = None) -> str:
    if not rows:
        return ""
    width = max((len(row) for row in rows), default=0)
    padded_rows = [row + [""] * (width - len(row)) for row in rows]
    title = caption or "PDF 表格"
    lines = [f"表格: {title}"]
    if page_index is not None:
        lines.append(f"页码: {page_index}")
    header = padded_rows[0]
    lines.append("| " + " | ".join(_escape_markdown_cell(cell) for cell in header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in padded_rows[1:]:
        lines.append("| " + " | ".join(_escape_markdown_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _escape_markdown_cell(text: str) -> str:
    return (text or "").replace("|", "\\|")


def _with_caption(region: dict, text_items: list[dict]) -> dict:
    caption = _find_table_caption(region["bbox"], text_items)
    if caption:
        region = dict(region)
        region["caption"] = caption
        region["text"] = _table_to_markdown(region["rows"], caption=caption, page_index=None)
    return region


def _find_table_caption(table_bbox: tuple[float, float, float, float], text_items: list[dict]) -> str | None:
    x0, y0, x1, _ = table_bbox
    candidates: list[tuple[float, str]] = []
    for item in text_items:
        bbox = item["bbox"]
        text = item["text"].strip()
        if not text:
            continue
        _, _, _, text_y1 = bbox
        if text_y1 > y0 or y0 - text_y1 > 60:
            continue
        if _bbox_right(bbox) < x0 - 20 or _bbox_left(bbox) > x1 + 20:
            continue
        score = y0 - text_y1
        if "表" in text or len(text) <= 80:
            candidates.append((score, text))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _bbox_overlaps_any(bbox: tuple[float, float, float, float], table_bboxes: list[tuple[float, float, float, float]]) -> bool:
    return any(_bbox_intersection_ratio(bbox, table_bbox) >= 0.45 for table_bbox in table_bboxes)


def _bbox_intersection_ratio(bbox: tuple[float, float, float, float], other: tuple[float, float, float, float]) -> float:
    x0 = max(bbox[0], other[0])
    y0 = max(bbox[1], other[1])
    x1 = min(bbox[2], other[2])
    y1 = min(bbox[3], other[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1.0)
    return intersection / area


def _bbox_top(bbox: tuple[float, float, float, float]) -> float:
    return bbox[1]


def _bbox_left(bbox: tuple[float, float, float, float]) -> float:
    return bbox[0]


def _bbox_right(bbox: tuple[float, float, float, float]) -> float:
    return bbox[2]
