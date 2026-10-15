#!/usr/bin/env python3
"""Canonical, metadata-blind MAIDE-UP review renderer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


RENDERER_VERSION = "maideup_review_renderer_v1"


def render_review(upside_review: str | None, downside_review: str | None) -> str:
    """Render canonical sections without normalizing the supplied review text."""
    sections: list[str] = []
    if upside_review is not None:
        if not isinstance(upside_review, str):
            raise TypeError("upside_review must be a string or null")
        sections.append(f"Upside:\n{upside_review}")
    if downside_review is not None:
        if not isinstance(downside_review, str):
            raise TypeError("downside_review must be a string or null")
        sections.append(f"Downside:\n{downside_review}")
    if not sections:
        raise ValueError("at least one canonical review section must be present")
    return "\n\n".join(sections)


def rendered_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def implementation_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    args = parser.parse_args()
    record: dict[str, Any] = json.loads(args.input_json)
    print(render_review(record.get("upside_review"), record.get("downside_review")))


if __name__ == "__main__":
    main()
