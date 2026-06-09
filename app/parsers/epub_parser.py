from __future__ import annotations

from app.models.block import RawBlock
from app.parsers.base import BaseParser


class EpubParser(BaseParser):
    supported_extensions = {".epub"}

    def parse(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        try:
            from bs4 import BeautifulSoup
            from ebooklib import ITEM_DOCUMENT, epub
        except ImportError as exc:
            raise ImportError("ebooklib and beautifulsoup4 are required to parse .epub files.") from exc

        document_id = document_id or self.make_document_id(file_path)
        book = epub.read_epub(file_path)
        blocks: list[RawBlock] = []
        order = 0
        for item in book.get_items_of_type(ITEM_DOCUMENT):
            soup = BeautifulSoup(item.get_content(), "html.parser")
            for element in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote"]):
                text = element.get_text(" ", strip=True)
                if not text:
                    continue
                tag = element.name.lower()
                heading_level = int(tag[1]) if tag.startswith("h") and tag[1:].isdigit() else None
                block_type = "heading" if heading_level else ("quote" if tag == "blockquote" else "paragraph")
                blocks.append(
                    RawBlock(
                        block_id=f"{document_id}:block:{order:06d}",
                        document_id=document_id,
                        order=order,
                        text=text,
                        block_type=block_type,
                        heading_level=heading_level,
                        metadata={"source": "ebooklib", "item_name": item.get_name(), "tag": tag},
                    )
                )
                order += 1
        if not blocks:
            raise NotImplementedError("EPUB parser found no readable document items; richer EPUB handling is TODO.")
        return blocks
