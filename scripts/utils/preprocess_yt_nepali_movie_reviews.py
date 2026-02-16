import os
import re
import json
import argparse
import unicodedata
from typing import Dict

import pandas as pd

try:
    from datasets import load_dataset
except Exception as e:
    raise RuntimeError(
        "Missing dependency: datasets. Install with: pip install datasets pandas pyarrow"
    ) from e

try:
    from sklearn.model_selection import train_test_split
except Exception as e:
    raise RuntimeError(
        "Missing dependency: scikit-learn. Install with: pip install scikit-learn"
    ) from e


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def safe_utf8(s: str) -> str:
    """
    Remove/replace any problematic Unicode so we can always write safely.
    """
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)
    s = s.encode("utf-8", "replace").decode("utf-8")
    s = unicodedata.normalize("NFC", s)
    return s


def normalize_ws(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s) 
    return s.strip()


def is_devanagari_ok(text: str) -> int:
    """
    1 if: has at least one Devanagari char AND has no Latin letters.
    else 0
    """
    t = text or ""
    if LATIN_RE.search(t):
        return 0
    if not DEVANAGARI_RE.search(t):
        return 0
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="languages/nepali/datasets/yt_nepali_movie_reviews")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument(
        "--keep_non_devanagari",
        action="store_true",
        help="If set, don't filter out non-Devanagari/Latin-mixed rows; just flag them."
    )
    args = ap.parse_args()

    out_root = args.out_root
    raw_dir = os.path.join(out_root, "raw")
    proc_dir = os.path.join(out_root, "processed")
    split_dir = os.path.join(out_root, "splits")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs(split_dir, exist_ok=True)

    ds = load_dataset("manirai91/yt-nepali-movie-reviews")
    d = ds["train"] 
    df = d.to_pandas()

    if "text" not in df.columns or "label" not in df.columns:
        raise RuntimeError(f"Unexpected schema. Columns={list(df.columns)} (expected text,label).")

    raw_df = df[["text", "label"]].copy()
    raw_df["text"] = raw_df["text"].map(lambda x: normalize_ws(safe_utf8(x)))
    raw_df["label"] = raw_df["label"].map(lambda x: int(x))
    raw_path = os.path.join(raw_dir, "hf_train_as_loaded.csv")
    raw_df.to_csv(raw_path, index=False, encoding="utf-8", errors="replace")

    # ---- Process + add features ----
    proc = raw_df.copy()
    proc = proc.rename(columns={"text": "review_text", "label": "label"})
    proc.insert(0, "id", range(len(proc)))

    proc["has_latin"] = proc["review_text"].map(lambda s: 1 if LATIN_RE.search(s or "") else 0)
    proc["has_devanagari"] = proc["review_text"].map(lambda s: 1 if DEVANAGARI_RE.search(s or "") else 0)
    proc["is_devanagari_ok"] = proc["review_text"].map(is_devanagari_ok)

    # Common assumption (we will verify later by inspecting examples):
    # label=1 -> POS, label=0 -> NEG
    proc["sentiment"] = proc["label"].map(lambda x: "POS" if int(x) == 1 else "NEG")

    # Basic length stats (useful later for distribution matching)
    proc["len_chars"] = proc["review_text"].map(lambda s: len(s))
    proc["len_words"] = proc["review_text"].map(lambda s: len((s or "").split()))

    before_n = len(proc)

    removed = proc[proc["is_devanagari_ok"] != 1].copy()

    kept = proc.copy()
    if not args.keep_non_devanagari:
        kept = proc[proc["is_devanagari_ok"] == 1].copy()

    # Drop empty
    kept = kept[kept["review_text"].str.strip().ne("")]

    # Deduplicate exact duplicates
    kept_before_dedup = len(kept)
    kept = kept.drop_duplicates(subset=["review_text"]).copy()
    after_n = len(kept)

    removed_path = os.path.join(proc_dir, "removed_non_devanagari_or_latin.csv")
    removed.to_csv(removed_path, index=False, encoding="utf-8", errors="replace")

    processed_path = os.path.join(proc_dir, "processed_clean.csv")
    kept.to_csv(processed_path, index=False, encoding="utf-8", errors="replace")

    # ---- Split (sklearn stratified) ----
    label_counts = kept["label"].value_counts(dropna=False)
    can_stratify = (len(label_counts) >= 2) and (label_counts.min() >= 2)

    if can_stratify:
        train_df, test_df = train_test_split(
            kept,
            test_size=args.test_frac,
            random_state=args.seed,
            stratify=kept["label"],
        )
        split_mode = "stratified"
    else:
        train_df, test_df = train_test_split(
            kept,
            test_size=args.test_frac,
            random_state=args.seed,
            shuffle=True,
        )
        split_mode = "non_stratified_fallback"

    train_path = os.path.join(split_dir, "train.csv")
    test_path = os.path.join(split_dir, "test.csv")
    train_df.to_csv(train_path, index=False, encoding="utf-8", errors="replace")
    test_df.to_csv(test_path, index=False, encoding="utf-8", errors="replace")

    # ---- Stats ----
    stats: Dict[str, object] = {}
    stats["hf_dataset"] = "manirai91/yt-nepali-movie-reviews"
    stats["raw_rows"] = before_n
    stats["removed_rows"] = int(len(removed))
    stats["kept_before_dedup"] = int(kept_before_dedup)
    stats["kept_rows"] = after_n
    stats["split_mode"] = split_mode
    stats["label_counts_kept"] = kept["label"].value_counts().to_dict()
    stats["label_counts_train"] = train_df["label"].value_counts().to_dict()
    stats["label_counts_test"] = test_df["label"].value_counts().to_dict()
    stats["paths"] = {
        "raw": raw_path,
        "processed": processed_path,
        "removed": removed_path,
        "train": train_path,
        "test": test_path,
    }

    stats_path = os.path.join(out_root, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n=== Prepared yt-nepali-movie-reviews ===")
    print(f"Raw rows: {before_n}")
    print(f"Removed (non-Devanagari or Latin-mixed): {len(removed)}")
    print(f"Kept (after filter + dedup): {after_n} (before dedup: {kept_before_dedup})")
    print(f"Split mode: {split_mode} | test_frac={args.test_frac} | seed={args.seed}")
    print("Label counts (kept):", stats["label_counts_kept"])
    print("Wrote:")
    for k, v in stats["paths"].items():
        print(f"  - {k}: {v}")
    print(f"  - stats: {stats_path}")


if __name__ == "__main__":
    main()




