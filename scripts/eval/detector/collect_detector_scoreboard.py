#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports_root", required=True, help="Directory containing per-run subdirs with report.json")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    root = Path(args.reports_root)
    rows = []
    for sub in sorted([p for p in root.iterdir() if p.is_dir()]):
        rp = sub / "report.json"
        if not rp.exists():
            continue
        obj = json.load(open(rp, "r", encoding="utf-8"))
        run = obj.get("run_name", sub.name)

        sizes = obj.get("sizes", {})
        m = obj.get("metrics", {})

        rows.append({
            "gen_run": run,
            "train_real_n": sizes.get("train_real_n"),
            "train_gen_n": sizes.get("train_gen_n"),
            "test_real_n": sizes.get("test_real_n"),
            "test_gen_n": sizes.get("test_gen_n"),
            "roc_auc": m.get("roc_auc"),
            "acc": m.get("acc"),
            "f1": m.get("f1"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "balanced_acc": m.get("balanced_acc"),
            "prob_mean": m.get("prob_mean"),
            "prob_std": m.get("prob_std"),
            "filter_mode_real_test": obj.get("filter_mode_real_test"),
        })

    df = pd.DataFrame(rows).sort_values("gen_run").reset_index(drop=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))
    print("Wrote:", args.out_csv)

if __name__ == "__main__":
    main()
