#!/usr/bin/env python3
import argparse
import pandas as pd
from pathlib import Path

def read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize key column name
    if "gen_run" not in df.columns:
        # common alternates
        for alt in ["run", "name", "model_run"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "gen_run"})
                break
    if "gen_run" not in df.columns:
        raise RuntimeError(f"{path}: missing merge key 'gen_run'. Columns: {list(df.columns)}")

    df["gen_run"] = df["gen_run"].astype(str).str.strip()
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist_csv", required=True)
    ap.add_argument("--single_csv", required=True)
    ap.add_argument("--pairwise_csv", required=True)
    ap.add_argument("--detector_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    dist = read_csv(args.dist_csv)
    single = read_csv(args.single_csv)
    pair = read_csv(args.pairwise_csv)
    det = read_csv(args.detector_csv)

    # Keep only useful cols (and avoid duplicate column name collisions)
    dist_keep = [
        "gen_run","rows","usable_rows","usable_rate",
        "gen_wc_mean","delta_wc_mean_vs_real",
        "gen_sc_mean","delta_sc_mean_vs_real",
        "gen_hindiish_row_rate","delta_hindiish_row_rate_vs_real",
        "dup_exact_rate",
    ]
    single_keep = [
        "gen_run","ai_prob_mean","confidence_mean",
        "judge_label_AI_rate","judge_label_HUMAN_rate",
    ]
    pair_keep = [
        "gen_run","more_human_A_rate","more_human_B_rate",
        "ai_prob_A_mean","ai_prob_B_mean","ai_prob_B_minus_A",
        "confidence_mean",
    ]
    det_keep = [
        "gen_run","roc_auc","acc","f1","precision","recall","balanced_acc",
        "test_real_n","test_gen_n",
    ]

    # Some files may have a subset; filter to existing
    dist = dist[[c for c in dist_keep if c in dist.columns]]
    single = single[[c for c in single_keep if c in single.columns]]
    pair = pair[[c for c in pair_keep if c in pair.columns]]
    det = det[[c for c in det_keep if c in det.columns]]

    # Rename pairwise confidence to avoid collision with single
    if "confidence_mean" in pair.columns:
        pair = pair.rename(columns={"confidence_mean": "confidence_mean_pair"})

    # Merge
    out = dist.merge(single, on="gen_run", how="outer")
    out = out.merge(pair, on="gen_run", how="outer")
    out = out.merge(det, on="gen_run", how="outer")

    # Sort in a stable order (optional)
    order = ["llama31_fs5_nepali_v1","llama31_zs_nepali_v1","qwen3_fs5_nepali_v1","qwen3_zs_nepali_v1"]
    out["__ord"] = out["gen_run"].apply(lambda x: order.index(x) if x in order else 999)
    out = out.sort_values(["__ord","gen_run"]).drop(columns=["__ord"])

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    # pretty preview
    print("\n--- MASTER SCOREBOARD (preview) ---")
    with pd.option_context("display.max_columns", 200, "display.width", 200):
        print(out.to_string(index=False))

    print("\nWrote:", args.out_csv)

if __name__ == "__main__":
    main()
