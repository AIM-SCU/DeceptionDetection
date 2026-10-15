from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from render_maideup_review_v1 import RENDERER_VERSION, render_review


def test_both_present_and_single_section_rendering() -> None:
    assert RENDERER_VERSION == "maideup_review_renderer_v1"
    assert render_review("Bright room", "Noisy hall") == (
        "Upside:\nBright room\n\nDownside:\nNoisy hall"
    )
    assert render_review("Bright room", None) == "Upside:\nBright room"
    assert render_review(None, "Noisy hall") == "Downside:\nNoisy hall"


def test_unicode_is_preserved_exactly() -> None:
    korean = "객실이 깨끗했어요.\n직원이 친절해요."
    turkish = "Oda çok temizdi.\nÇalışanlar güler yüzlüydü."
    assert render_review(korean, None) == f"Upside:\n{korean}"
    assert render_review(None, turkish) == f"Downside:\n{turkish}"


def test_renderer_does_not_leak_metadata() -> None:
    rendered = render_review("good", "bad")
    forbidden = (
        "source_class",
        "generator",
        "score",
        "target_id",
        "split",
        "attempt",
        "provenance",
        "null",
    )
    assert all(token not in rendered for token in forbidden)

