#!/usr/bin/env python3
import os
import glob
import argparse
import pandas as pd

REQ_COLS = [
    "gen_run",
    "judge_more_human",
    "judge_ai_probability_A_mean",
    "judge_ai_probability_B_mean",
    "judge_confidence_mean",
    "judge_status",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged_root", required=True, help="Directory containing judged_pairs__*.csv")
    ap.add_argument("--pattern", default="judged_pairs__*__qwen_pairwise_v1.csv",
                    help="Glob pattern under judged_root")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.judged_root, args.pattern)))
    if not files:
        raise SystemExit(f"No files matched: {os.path.join(args.judged_root, args.pattern)}")

    rows = []
    for fp in files:
        df = pd.read_csv(fp)

        missing = [c for c in REQ_COLS if c not in df.columns]
        if missing:
            raise SystemExit(
                f"Missing columns in {fp}:\n  missing={missing}\n  have={list(df.columns)}"
            )

        n = len(df)
        ok = int((df["judge_status"].astype(str) == "OK").sum())
        ok_rate = ok / n if n else 0.0

        more = df["judge_more_human"].astype(str)
        a_rate = float((more == "A").mean()) if n else 0.0
        b_rate = float((more == "B").mean()) if n else 0.0

        a_ai = pd.to_numeric(df["judge_ai_probability_A_mean"], errors="coerce")
        b_ai = pd.to_numeric(df["judge_ai_probability_B_mean"], errors="coerce")
        conf = pd.to_numeric(df["judge_confidence_mean"], errors="coerce")

        rows.append({
            "file": os.path.basename(fp),
            "gen_run": str(df["gen_run"].iloc[0]),
            "n": n,
            "ok": ok,
            "ok_rate": ok_rate,
            "more_human_A_rate": a_rate,   # A = real_review (as your pairs are built)
            "more_human_B_rate": b_rate,   # B = gen_review
            "ai_prob_A_mean": float(a_ai.mean()),
            "ai_prob_B_mean": float(b_ai.mean()),
            "ai_prob_B_minus_A": float((b_ai - a_ai).mean()),
            "confidence_mean": float(conf.mean()),
        })

    out = pd.DataFrame(rows).sort_values(["gen_run", "file"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    print(out.to_string(index=False))
    print(f"\nWrote: {args.out_csv}")

if __name__ == "__main__":
    main()
