from __future__ import annotations

import re
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_COMPARABLE_RE = re.compile(r"[\s\-]+")


def normalize_optional_string(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None
    return text


def normalize_text(value: Any, *, collapse_internal_whitespace: bool = True) -> str | None:
    text = normalize_optional_string(value)
    if text is None:
        return None
    if collapse_internal_whitespace:
        text = _WHITESPACE_RE.sub(" ", text)
    return text


def normalize_token(value: Any) -> str | None:
    text = normalize_optional_string(value)
    if text is None:
        return None
    return _COMPARABLE_RE.sub("_", text).casefold()
