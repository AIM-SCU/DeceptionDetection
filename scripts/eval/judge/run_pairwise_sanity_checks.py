#!/usr/bin/env python3
import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def to_bool(x) -> bool:
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    return s in {"1", "true", "t", "yes", "y"}


def normalize_pair_role(x: object) -> str:
    s = str(x if x is not None else "").strip().lower()
    return s or "main"


def order_label_from_pair_order(x: object) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "single"
    s = str(x).strip()
    if not s:
        return "single"
    try:
        n = int(float(s))
        if n == 1:
            return "original"
        if n == 2:
            return "swapped"
        return f"order_{n}"
    except Exception:
        return f"order_{s}"


def side_choice_from_more_human(x: object) -> str:
    s = str(x if x is not None else "").strip().upper()
    if s == "A":
        return "LEFT"
    if s == "B":
        return "RIGHT"
    if s == "TIE":
        return "TIE"
    return "UNK"


def summarize_side_rates(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    grouped = df.groupby(group_cols, dropna=False, sort=False) if group_cols else [((), df)]
    for key, g in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        rec: Dict[str, object] = {}
        for c, v in zip(group_cols, key):
            rec[c] = v

        n = int(len(g))
        left_n = int((g["choice_side"] == "LEFT").sum())
        right_n = int((g["choice_side"] == "RIGHT").sum())
        tie_n = int((g["choice_side"] == "TIE").sum())
        unk_n = int((g["choice_side"] == "UNK").sum())

        rec.update(
            {
                "n": n,
                "left_choice_n": left_n,
                "right_choice_n": right_n,
                "tie_n": tie_n,
                "unk_n": unk_n,
                "decisive_n": int(left_n + right_n),
                "left_choice_rate": float(left_n / n) if n else np.nan,
                "right_choice_rate": float(right_n / n) if n else np.nan,
                "tie_rate": float(tie_n / n) if n else np.nan,
                "unk_rate": float(unk_n / n) if n else np.nan,
                "side_gap_left_minus_right": float((left_n - right_n) / n) if n else np.nan,
                "left_share_given_decisive": float(left_n / (left_n + right_n)) if (left_n + right_n) > 0 else np.nan,
            }
        )
        rows.append(rec)
    return pd.DataFrame(rows)


def classify_pair_decomp(winners: List[str]) -> str:
    wins = [str(w).strip().upper() for w in winners if str(w).strip()]
    if len(wins) < 2:
        return "OTHER"
    if all(w == "GEN" for w in wins):
        return "AGREE_GEN"
    if all(w == "REAL" for w in wins):
        return "AGREE_REAL"
    if all(w == "TIE" for w in wins):
        return "BOTH_TIE"
    has_gen = any(w == "GEN" for w in wins)
    has_real = any(w == "REAL" for w in wins)
    has_tie = any(w == "TIE" for w in wins)
    if has_gen and has_real and not has_tie:
        return "DISAGREE"
    if has_tie and (has_gen or has_real):
        return "MIXED_TIE"
    return "OTHER"


def decomposition_table(df: pd.DataFrame, group_name: Optional[str] = None) -> pd.DataFrame:
    per_base = (
        df.groupby("base_pair_uid", dropna=False, sort=False)["normalized_winner"]
        .apply(list)
        .reset_index(name="winners")
    )
    per_base["category"] = per_base["winners"].apply(classify_pair_decomp)
    n_base = int(len(per_base))
    if n_base == 0:
        return pd.DataFrame(
            columns=[
                "category",
                "count",
                "rate_of_base_pairs",
                "rate_within_ties",
                "group_name",
                "n_base_pairs",
            ]
        )

    cat_order = ["AGREE_GEN", "AGREE_REAL", "BOTH_TIE", "DISAGREE", "MIXED_TIE", "OTHER"]
    counts = per_base["category"].value_counts().to_dict()
    tie_cats = {"BOTH_TIE", "DISAGREE", "MIXED_TIE", "OTHER"}
    tie_n = int(sum(counts.get(c, 0) for c in tie_cats))

    rows: List[Dict[str, object]] = []
    for c in cat_order:
        cnt = int(counts.get(c, 0))
        rows.append(
            {
                "group_name": group_name if group_name is not None else "",
                "n_base_pairs": n_base,
                "category": c,
                "count": cnt,
                "rate_of_base_pairs": float(cnt / n_base),
                "rate_within_ties": (float(cnt / tie_n) if (c in tie_cats and tie_n > 0) else np.nan),
            }
        )
    return pd.DataFrame(rows)


def resolve_normalized_csv(run_name: str, normalized_root: Path, normalized_csv: str) -> Path:
    if normalized_csv:
        p = Path(normalized_csv)
        if not p.exists():
            raise RuntimeError(f"--normalized_csv not found: {p}")
        return p

    exact = normalized_root / f"judged_pairs__{run_name}__qwen_pairwise_v1__normalized.csv"
    if exact.exists():
        return exact

    pat = str(normalized_root / f"judged_pairs__{run_name}*__normalized.csv")
    candidates = glob.glob(pat)
    if not candidates:
        raise RuntimeError(f"No normalized CSV matched pattern: {pat}")
    candidates = sorted(candidates, key=lambda x: os.path.getmtime(x))
    return Path(candidates[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--normalized_root", default="languages/nepali/runs/yt_nepali_movie_reviews/eval/judge_outputs/common_subset_v2/qwen/pairwise_normalized_raw")
    ap.add_argument("--normalized_csv", default="")
    ap.add_argument("--scoreboard_csv", default="languages/nepali/runs/yt_nepali_movie_reviews/eval/judge_outputs/common_subset_v2/qwen/scoreboard_pairwise__qwen_pairwise_v1.csv")
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()

    normalized_root = Path(args.normalized_root)
    normalized_csv = resolve_normalized_csv(args.run_name, normalized_root, args.normalized_csv)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = normalized_root / "sanity_checks" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(normalized_csv)
    if "pair_role" not in df.columns:
        raise RuntimeError("normalized CSV missing pair_role")
    if "judge_more_human" not in df.columns:
        raise RuntimeError("normalized CSV missing judge_more_human")
    if "normalized_winner" not in df.columns:
        raise RuntimeError("normalized CSV missing normalized_winner")

    df["pair_role_norm"] = df["pair_role"].map(normalize_pair_role)
    df["order_label"] = df.get("pair_order", pd.Series([np.nan] * len(df))).map(order_label_from_pair_order)
    df["is_ok"] = df.get("judge_status", pd.Series([""] * len(df))).astype(str).str.upper().eq("OK")
    df["choice_side"] = df["judge_more_human"].map(side_choice_from_more_human)
    df["is_gen_left_bool"] = df.get("is_gen_left", pd.Series([False] * len(df))).map(to_bool)
    df["is_gen_left_group"] = np.where(df["is_gen_left_bool"], "gen_left", "gen_right")
    df["control_type_norm"] = df.get("control_type", pd.Series([""] * len(df))).fillna("").astype(str).str.strip().str.lower()

    # Sanity 1: main rows before aggregation.
    main_ok = df[(df["pair_role_norm"] == "main") & (df["is_ok"])].copy()
    main_order = summarize_side_rates(main_ok, ["order_label"])
    main_order["breakdown"] = "overall"
    main_order["is_gen_left_group"] = "ALL"

    main_order_side = summarize_side_rates(main_ok, ["order_label", "is_gen_left_group"])
    main_order_side["breakdown"] = "by_is_gen_left"

    sanity1 = pd.concat([main_order, main_order_side], ignore_index=True, sort=False)
    sanity1 = sanity1[
        [
            "breakdown",
            "order_label",
            "is_gen_left_group",
            "n",
            "left_choice_n",
            "right_choice_n",
            "tie_n",
            "unk_n",
            "decisive_n",
            "left_choice_rate",
            "right_choice_rate",
            "tie_rate",
            "unk_rate",
            "side_gap_left_minus_right",
            "left_share_given_decisive",
        ]
    ]
    sanity1_csv = out_dir / "sanity_left_bias_by_order.csv"
    sanity1.to_csv(sanity1_csv, index=False)

    # Sanity 2A: main-base decomposition.
    main_decomp = decomposition_table(main_ok, group_name="main")
    main_decomp_csv = out_dir / "sanity_tie_decomposition_main_base.csv"
    main_decomp.to_csv(main_decomp_csv, index=False)

    # Tie totals and aggregated tie fraction.
    tie_cats = {"BOTH_TIE", "DISAGREE", "MIXED_TIE", "OTHER"}
    n_base = int(main_decomp["n_base_pairs"].dropna().iloc[0]) if len(main_decomp) else 0
    tie_n = int(main_decomp[main_decomp["category"].isin(tie_cats)]["count"].sum()) if len(main_decomp) else 0
    agg_tie_rate = float(tie_n / n_base) if n_base else np.nan

    # Sanity 2B: control behavior.
    ctrl_ok = df[(df["pair_role_norm"] == "control") & (df["is_ok"])].copy()
    ctrl_side = summarize_side_rates(ctrl_ok, ["control_type_norm", "order_label"])
    ctrl_side_csv = out_dir / "sanity_controls_side_rates.csv"
    ctrl_side.to_csv(ctrl_side_csv, index=False)

    ctrl_side_by_pos = summarize_side_rates(ctrl_ok, ["control_type_norm", "order_label", "is_gen_left_group"])
    ctrl_side_by_pos_csv = out_dir / "sanity_controls_side_rates_by_is_gen_left.csv"
    ctrl_side_by_pos.to_csv(ctrl_side_by_pos_csv, index=False)

    ctrl_decomp_rows: List[pd.DataFrame] = []
    for ctype in sorted(ctrl_ok["control_type_norm"].dropna().unique().tolist()):
        d = ctrl_ok[ctrl_ok["control_type_norm"] == ctype].copy()
        # Decomposition only makes sense if controls are paired by base UID.
        max_group_n = int(d.groupby("base_pair_uid").size().max()) if len(d) else 0
        if max_group_n >= 2:
            tab = decomposition_table(d, group_name=ctype)
            tab["decomposition_applicable"] = True
        else:
            tab = pd.DataFrame(
                [
                    {
                        "group_name": ctype,
                        "n_base_pairs": int(d["base_pair_uid"].nunique()),
                        "category": "NOT_APPLICABLE_SINGLE_ORDER",
                        "count": int(len(d)),
                        "rate_of_base_pairs": np.nan,
                        "rate_within_ties": np.nan,
                        "decomposition_applicable": False,
                    }
                ]
            )
        ctrl_decomp_rows.append(tab)
    ctrl_decomp = pd.concat(ctrl_decomp_rows, ignore_index=True) if ctrl_decomp_rows else pd.DataFrame()
    ctrl_decomp_csv = out_dir / "sanity_controls_tie_decomposition.csv"
    ctrl_decomp.to_csv(ctrl_decomp_csv, index=False)

    # Optional scoreboard reference.
    scoreboard_ref = {}
    if args.scoreboard_csv and Path(args.scoreboard_csv).exists():
        sc = pd.read_csv(args.scoreboard_csv)
        sr = sc[sc["gen_run"].astype(str) == str(args.run_name)]
        if len(sr):
            r = sr.iloc[-1]
            scoreboard_ref = {
                "scoreboard_gen_win_rate": r.get("gen_win_rate", np.nan),
                "scoreboard_tie_rate": r.get("tie_rate", np.nan),
                "scoreboard_H": r.get("human_likeness_H", np.nan),
                "scoreboard_judge_reliable_flag": r.get("judge_reliable_flag", np.nan),
            }

    # Printed summaries.
    print("=== INPUT FILE ===")
    print(f"normalized_csv={normalized_csv}")
    print(f"rows_total={len(df)}")
    print(f"rows_main_ok={len(main_ok)}")
    print(f"rows_control_ok={len(ctrl_ok)}")
    if scoreboard_ref:
        print("scoreboard_ref=", scoreboard_ref)

    print("\n=== SANITY CHECK 1: PRE-AGG LEFT/RIGHT CHOICE BIAS (MAIN, OK) ===")
    print(main_order.sort_values(["order_label"]).to_string(index=False))
    print("\nBreakdown by is_gen_left:")
    print(main_order_side.sort_values(["order_label", "is_gen_left_group"]).to_string(index=False))

    print("\n=== SANITY CHECK 2A: MAIN BASE-PAIR TIE DECOMPOSITION ===")
    print(main_decomp.to_string(index=False))
    print(f"\naggregated_tie_rate_from_decomp={agg_tie_rate:.6f} (tie_base_pairs={tie_n}/{n_base})")
    if tie_n > 0:
        ties_only = main_decomp[main_decomp["category"].isin(["BOTH_TIE", "DISAGREE", "MIXED_TIE", "OTHER"])][
            ["category", "count", "rate_within_ties"]
        ]
        print("\nTie composition:")
        print(ties_only.to_string(index=False))

    print("\n=== SANITY CHECK 2B: CONTROL PER-ORDER BEHAVIOR (OK) ===")
    print(ctrl_side.sort_values(["control_type_norm", "order_label"]).to_string(index=False))
    print("\nControl breakdown by is_gen_left:")
    print(ctrl_side_by_pos.sort_values(["control_type_norm", "order_label", "is_gen_left_group"]).to_string(index=False))
    print("\nControl decomposition:")
    print(ctrl_decomp.sort_values(["group_name", "category"]).to_string(index=False))

    print("\n=== WRITTEN ARTIFACTS ===")
    print(f"{sanity1_csv}")
    print(f"{main_decomp_csv}")
    print(f"{ctrl_side_csv}")
    print(f"{ctrl_side_by_pos_csv}")
    print(f"{ctrl_decomp_csv}")


if __name__ == "__main__":
    main()
