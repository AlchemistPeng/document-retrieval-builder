from __future__ import annotations

import re
from collections import Counter

STOPWORDS = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "与",
    "及",
    "或",
    "一个",
    "我们",
    "你们",
    "他们",
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "is",
    "are",
}


def tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    try:
        import jieba

        tokens = [token.strip().lower() for token in jieba.cut(text) if token.strip()]
    except ImportError:
        tokens = _fallback_tokenize(text)
    cleaned: list[str] = []
    for token in tokens:
        token = token.lower()
        if token in STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", token):
            continue
        if len(token) == 1 and not token.isdigit() and not _is_cjk(token):
            continue
        cleaned.append(token)
    return cleaned


def normalize_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def top_terms(text: str, n: int = 10) -> list[str]:
    counts = Counter(tokenize(text))
    return [term for term, _ in counts.most_common(n)]


def _fallback_tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    tokens.extend(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?", text.lower()))
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.extend("".join(pair) for pair in zip(cjk_chars, cjk_chars[1:]))
    if not tokens:
        tokens.extend(cjk_chars)
    return tokens


def _is_cjk(token: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in token)
