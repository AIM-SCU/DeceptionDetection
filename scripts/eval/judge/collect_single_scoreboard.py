#!/usr/bin/env python3
import os, re, glob, argparse
import pandas as pd

def safe_read_csv(fp: str) -> pd.DataFrame:
    df = pd.read_csv(fp)

    # Drop any duplicated header rows that got appended as data
    if "target_id" in df.columns:
        df = df[df["target_id"].astype(str) != "target_id"]

        # Keep only rows with a numeric target_id (robust to weird rows)
        tid = pd.to_numeric(df["target_id"], errors="coerce")
        df = df[tid.notna()].copy()

    return df

def infer_gen_run_from_filename(fp: str) -> str:
    base = os.path.basename(fp)
    m = re.match(r"judged_single__(.+?)__.+\.csv$", base)
    return m.group(1) if m else base

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged_root", required=True, help="Directory containing judged_single__*.csv")
    ap.add_argument("--pattern", default="judged_single__*__qwen_single_v1.csv", help="Glob pattern under judged_root")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.judged_root, args.pattern)))
    if not paths:
        raise SystemExit(f"No files matched: {os.path.join(args.judged_root, args.pattern)}")

    rows = []
    for fp in paths:
        df = safe_read_csv(fp)

        if "judge_status" not in df.columns:
            raise RuntimeError(f"{fp}: missing judge_status column. Columns: {list(df.columns)}")

        ok_mask = df["judge_status"].astype(str) == "OK"
        n = len(df)
        ok = int(ok_mask.sum())
        ok_rate = (ok / n) if n else 0.0

        apv = pd.to_numeric(df.loc[ok_mask, "judge_ai_probability_mean"], errors="coerce") \
              if "judge_ai_probability_mean" in df.columns else pd.Series(dtype=float)
        cfv = pd.to_numeric(df.loc[ok_mask, "judge_confidence_mean"], errors="coerce") \
              if "judge_confidence_mean" in df.columns else pd.Series(dtype=float)

        ai_prob_mean = float(apv.dropna().mean()) if apv.dropna().size else None
        conf_mean    = float(cfv.dropna().mean()) if cfv.dropna().size else None

        # label rates among OK rows that have a non-null label
        ai_rate = None
        human_rate = None
        if "judge_label" in df.columns:
            labels = df.loc[ok_mask, "judge_label"].dropna().astype(str)
            if len(labels) > 0:
                ai_rate = float((labels == "AI").mean())
                human_rate = float((labels == "HUMAN").mean())

        rows.append({
            "file": os.path.basename(fp),
            "gen_run": infer_gen_run_from_filename(fp),
            "n": n,
            "ok": ok,
            "ok_rate": ok_rate,
            "ai_prob_mean": ai_prob_mean,
            "confidence_mean": conf_mean,
            "judge_label_AI_rate": ai_rate,
            "judge_label_HUMAN_rate": human_rate,
        })

    out = pd.DataFrame(rows).sort_values(["gen_run"]).reset_index(drop=True)
    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote: {args.out_csv}")

if __name__ == "__main__":
    main()
