#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


STAGES = [
    "register",
    "validate",
    "subset",
    "dist",
    "judge",
    "detector",
    "master",
    "compare",
]


def utc_now_iso() -> str:
    return dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not path.exists():
        return {} if default is None else dict(default)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run_cmd(cmd: List[str]) -> None:
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def infer_model_family(run_name: str) -> str:
    rn = run_name.lower()
    if "qwen" in rn:
        return "qwen"
    if "llama" in rn:
        return "llama"
    return "unknown"


def infer_prompt_variant(run_name: str) -> str:
    rn = run_name.lower()
    if "fs5" in rn:
        return "fs5"
    if "zs" in rn:
        return "zs"
    return "custom"


def naming_warnings(run_name: str) -> List[str]:
    ws: List[str] = []
    if infer_model_family(run_name) == "unknown":
        ws.append("Could not infer model family from run_name; expected token like qwen/llama")
    if infer_prompt_variant(run_name) == "custom":
        ws.append("Could not infer prompt variant token (fs5/zs); treating as custom")
    return ws


def read_manifest(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        cols = [
            "run_name",
            "model_family",
            "prompt_variant",
            "dataset",
            "cohort",
            "gen_csv",
            "subset_csv",
            "created_at",
            "updated_at",
            "status",
            "notes",
        ]
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path)


def upsert_manifest_row(path: Path, row: Dict[str, Any]) -> None:
    df = read_manifest(path)
    mask = (df["run_name"].astype(str) == str(row["run_name"])) & (df["cohort"].astype(str) == str(row["cohort"])) if len(df) else pd.Series([], dtype=bool)

    if len(df) and mask.any():
        idx = df[mask].index[0]
        for k, v in row.items():
            df.at[idx, k] = v
    else:
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

    ensure_parent(path)
    df.to_csv(path, index=False)


def expected_previous(stage: str) -> Optional[str]:
    i = STAGES.index(stage)
    if i == 0:
        return None
    return STAGES[i - 1]


def assert_stage_ready(state: Dict[str, Any], stage: str) -> None:
    prev = expected_previous(stage)
    if prev is None:
        return
    s = state.get("stage_status", {})
    if s.get(prev) != "done":
        raise RuntimeError(f"Stage '{stage}' requires previous stage '{prev}' to be done. Current '{prev}' status={s.get(prev)}")


def mark_stage(state: Dict[str, Any], stage: str, status: str, details: Dict[str, Any]) -> None:
    state.setdefault("stage_status", {})[stage] = status
    state.setdefault("stage_outputs", {})[stage] = details
    state["updated_at"] = utc_now_iso()

def parse_judge_backends(raw: str) -> List[str]:
    items = [x.strip().lower() for x in str(raw or "qwen").split(",") if x.strip()]
    if not items:
        items = ["qwen"]
    allowed = {"qwen", "llama"}
    bad = [x for x in items if x not in allowed]
    if bad:
        raise RuntimeError(f"Unsupported judge backend(s): {bad}. Allowed={sorted(allowed)}")
    # preserve order while deduping
    out: List[str] = []
    seen = set()
    for x in items:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def baseline_run_names(model_family: str) -> Tuple[str, str]:
    if model_family == "qwen":
        return ("qwen3_fs5_nepali_v1", "qwen3_zs_nepali_v1")
    if model_family == "llama":
        return ("llama31_fs5_nepali_v1", "llama31_zs_nepali_v1")
    return ("", "")


def validate_gen_csv(gen_csv: Path) -> Dict[str, Any]:
    if not gen_csv.exists():
        raise RuntimeError(f"gen_csv does not exist: {gen_csv}")

    df = pd.read_csv(gen_csv)
    required = ["target_id", "Review", "sentiment", "status"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns in gen_csv: {missing}")

    rows = len(df)
    target_id_nunique = int(pd.to_numeric(df["target_id"], errors="coerce").dropna().astype(int).nunique())
    ok_mask = df["status"].astype(str).isin(["OK", "OK_SALVAGED"])
    review = df["Review"].fillna("").astype(str)

    devanagari_rate = float(df.get("is_devanagari_ok", pd.Series([None] * rows)).fillna(0).astype(float).eq(1).mean()) if rows else 0.0
    blank_rate = float(review.str.strip().eq("").mean()) if rows else 0.0

    return {
        "rows": int(rows),
        "target_id_unique": target_id_nunique,
        "usable_rows": int(ok_mask.sum()),
        "usable_rate": float(ok_mask.mean()) if rows else 0.0,
        "blank_review_rate": blank_rate,
        "devanagari_ok_rate": devanagari_rate,
        "status_counts": df["status"].astype(str).value_counts().to_dict(),
        "sentiment_counts": df["sentiment"].astype(str).value_counts().to_dict(),
    }


def build_subset(gen_csv: Path, common_ids_csv: Path, out_csv: Path) -> Dict[str, Any]:
    gen = pd.read_csv(gen_csv)
    cdf = pd.read_csv(common_ids_csv)
    id_col = "target_id" if "target_id" in cdf.columns else cdf.columns[0]
    common_ids = set(pd.to_numeric(cdf[id_col], errors="coerce").dropna().astype(int).tolist())

    gen_tid = pd.to_numeric(gen["target_id"], errors="coerce").astype("Int64")
    sub = gen[gen_tid.isin(common_ids)].copy()

    ensure_parent(out_csv)
    sub.to_csv(out_csv, index=False)

    return {
        "subset_rows": int(len(sub)),
        "common_ids_n": int(len(common_ids)),
        "missing_common_ids_in_run": int(len(common_ids - set(pd.to_numeric(sub["target_id"], errors="coerce").dropna().astype(int).tolist()))),
        "subset_csv": str(out_csv),
    }


def build_pairwise_input(real_test_csv: Path, subset_gen_csv: Path, out_csv: Path, gen_run: str, domain_default: str = "movie") -> Dict[str, Any]:
    rt = pd.read_csv(real_test_csv)
    gen = pd.read_csv(subset_gen_csv)

    if "target_id" not in gen.columns:
        raise RuntimeError("subset_gen_csv missing target_id")

    # Resolve real_test target id mapping
    if "target_id" in rt.columns:
        rt2 = rt.copy()
        rt2["target_id"] = pd.to_numeric(rt2["target_id"], errors="coerce").astype("Int64")
    elif "id" in rt.columns:
        rt2 = rt.copy()
        rt2["target_id"] = pd.to_numeric(rt2["id"], errors="coerce").astype("Int64")
    else:
        rt2 = rt.reset_index().rename(columns={"index": "target_id"})
        rt2["target_id"] = pd.to_numeric(rt2["target_id"], errors="coerce").astype("Int64")

    real_col = None
    for c in ["review_text", "text", "Review", "review"]:
        if c in rt2.columns:
            real_col = c
            break
    if real_col is None:
        raise RuntimeError(f"No real text column found in {real_test_csv}. Have {list(rt2.columns)}")

    gen_tid = pd.to_numeric(gen["target_id"], errors="coerce").astype("Int64")
    gen = gen.copy()
    gen["target_id"] = gen_tid

    merged = gen.merge(
        rt2[["target_id", real_col]],
        on="target_id",
        how="left",
        validate="many_to_one",
    )

    if merged[real_col].isna().any():
        miss = int(merged[real_col].isna().sum())
        raise RuntimeError(f"Missing real_review match for {miss} rows by target_id")

    out = pd.DataFrame({
        "pair_id": list(range(len(merged))),
        "target_id": merged["target_id"].astype(int),
        "sentiment": merged.get("sentiment", pd.Series([""] * len(merged))).astype(str),
        "domain": merged.get("domain", pd.Series([domain_default] * len(merged))).fillna(domain_default).astype(str),
        "real_review": merged[real_col].fillna("").astype(str),
        "gen_review": merged["Review"].fillna("").astype(str),
        "gen_run": [gen_run] * len(merged),
    })

    ensure_parent(out_csv)
    out.to_csv(out_csv, index=False)
    return {
        "rows": int(len(out)),
        "pair_input_csv": str(out_csv),
        "real_text_col": real_col,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Staged baseline-anchored Nepali eval pipeline")
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--gen_csv", required=True)

    ap.add_argument("--dataset", default="yt_nepali_movie_reviews")
    ap.add_argument("--cohort", default="common_subset_v1")

    ap.add_argument("--dataset_root", default="languages/nepali/datasets/yt_nepali_movie_reviews")
    ap.add_argument("--runs_root", default="languages/nepali/runs/yt_nepali_movie_reviews")

    ap.add_argument("--model_family", default="")
    ap.add_argument("--prompt_variant", default="")

    ap.add_argument("--common_ids_csv", default="")
    ap.add_argument("--real_train_csv", default="")
    ap.add_argument("--real_test_csv", default="")

    ap.add_argument("--judge_single_config", default="configs/nepali/judge/judge_single_v1.json")
    ap.add_argument("--judge_pairwise_config", default="configs/nepali/judge/judge_pairwise_v1.json")
    ap.add_argument("--judge_backends", default="qwen")
    ap.add_argument("--judge_n_samples", type=int, default=1)
    ap.add_argument("--judge_seed_base", type=int, default=12345)

    ap.add_argument("--state_json", default="")
    ap.add_argument("--manifest_csv", default="")
    ap.add_argument("--comparison_csv", default="")
    args = ap.parse_args()

    stage = args.stage
    run_name = args.run_name
    gen_csv = Path(args.gen_csv)

    runs_root = Path(args.runs_root)
    dataset_root = Path(args.dataset_root)

    common_ids_csv = Path(args.common_ids_csv) if args.common_ids_csv else runs_root / "gen" / args.cohort / "common_target_ids.csv"
    real_train_csv = Path(args.real_train_csv) if args.real_train_csv else dataset_root / "splits" / "train.csv"
    real_test_csv = Path(args.real_test_csv) if args.real_test_csv else dataset_root / "splits" / "test.csv"

    manifest_csv = Path(args.manifest_csv) if args.manifest_csv else runs_root / "eval" / "pipeline" / "pipeline_manifest.csv"
    state_json = Path(args.state_json) if args.state_json else runs_root / "eval" / "pipeline" / "states" / f"{run_name}__{args.cohort}.json"

    model_family = args.model_family.strip().lower() or infer_model_family(run_name)
    prompt_variant = args.prompt_variant.strip().lower() or infer_prompt_variant(run_name)

    subset_csv = runs_root / "gen" / args.cohort / f"{run_name}__common.csv"

    state = read_json(state_json, default={})
    if not state:
        state = {
            "run_name": run_name,
            "dataset": args.dataset,
            "cohort": args.cohort,
            "created_at": utc_now_iso(),
            "stage_status": {},
            "stage_outputs": {},
        }

    assert_stage_ready(state, stage)

    if stage == "register":
        warnings = naming_warnings(run_name)

        info = {
            "run_name": run_name,
            "model_family": model_family,
            "prompt_variant": prompt_variant,
            "dataset": args.dataset,
            "cohort": args.cohort,
            "gen_csv": str(gen_csv),
            "subset_csv": str(subset_csv),
            "common_ids_csv": str(common_ids_csv),
            "real_train_csv": str(real_train_csv),
            "real_test_csv": str(real_test_csv),
            "warnings": warnings,
        }

        mark_stage(state, stage, "done", info)
        write_json(state_json, state)

        now = utc_now_iso()
        upsert_manifest_row(
            manifest_csv,
            {
                "run_name": run_name,
                "model_family": model_family,
                "prompt_variant": prompt_variant,
                "dataset": args.dataset,
                "cohort": args.cohort,
                "gen_csv": str(gen_csv),
                "subset_csv": str(subset_csv),
                "created_at": state.get("created_at", now),
                "updated_at": now,
                "status": "registered",
                "notes": " | ".join(warnings),
            },
        )

    elif stage == "validate":
        stats = validate_gen_csv(gen_csv)
        out = {
            "validated_gen_csv": str(gen_csv),
            "stats": stats,
        }
        mark_stage(state, stage, "done", out)
        write_json(state_json, state)

        upsert_manifest_row(
            manifest_csv,
            {
                "run_name": run_name,
                "model_family": model_family,
                "prompt_variant": prompt_variant,
                "dataset": args.dataset,
                "cohort": args.cohort,
                "gen_csv": str(gen_csv),
                "subset_csv": str(subset_csv),
                "created_at": state.get("created_at", utc_now_iso()),
                "updated_at": utc_now_iso(),
                "status": "validated",
                "notes": f"rows={stats['rows']} usable={stats['usable_rows']}",
            },
        )

    elif stage == "subset":
        if not common_ids_csv.exists():
            raise RuntimeError(f"common_ids_csv not found: {common_ids_csv}")
        out = build_subset(gen_csv, common_ids_csv, subset_csv)
        mark_stage(state, stage, "done", out)
        write_json(state_json, state)

        upsert_manifest_row(
            manifest_csv,
            {
                "run_name": run_name,
                "model_family": model_family,
                "prompt_variant": prompt_variant,
                "dataset": args.dataset,
                "cohort": args.cohort,
                "gen_csv": str(gen_csv),
                "subset_csv": str(subset_csv),
                "created_at": state.get("created_at", utc_now_iso()),
                "updated_at": utc_now_iso(),
                "status": "subset_ready",
                "notes": f"subset_rows={out['subset_rows']}",
            },
        )

    elif stage == "dist":
        dist_dir = runs_root / "eval" / "dist" / args.cohort / run_name
        dist_reports_root = runs_root / "eval" / "dist" / args.cohort
        dist_score_csv = dist_reports_root / f"scoreboard_dist_{args.cohort}.csv"

        run_cmd([
            sys.executable,
            "scripts/eval/dist/generated_reviews_report.py",
            "--gen_csv", str(subset_csv),
            "--real_train_csv", str(real_train_csv),
            "--real_test_csv", str(real_test_csv),
            "--out_dir", str(dist_dir),
        ])

        run_cmd([
            sys.executable,
            "scripts/eval/dist/collect_dist_scoreboard.py",
            "--reports_root", str(dist_reports_root),
            "--glob", "*/report.json",
            "--out_csv", str(dist_score_csv),
            "--sort_by", "run",
        ])

        out = {
            "dist_report": str(dist_dir / "report.json"),
            "dist_scoreboard": str(dist_score_csv),
        }
        mark_stage(state, stage, "done", out)
        write_json(state_json, state)

    elif stage == "judge":
        judge_inputs_root = runs_root / "eval" / "judge_inputs" / args.cohort
        judge_outputs_root = runs_root / "eval" / "judge_outputs" / args.cohort

        pair_in_csv = judge_inputs_root / f"judge_pairs__{run_name}.csv"
        pair_meta = build_pairwise_input(real_test_csv, subset_csv, pair_in_csv, run_name)
        backend_outputs: Dict[str, Any] = {}
        for backend in parse_judge_backends(args.judge_backends):
            backend_root = judge_outputs_root / backend
            single_out_csv = backend_root / f"judged_single__{run_name}__{backend}_single_v1.csv"
            pair_out_csv = backend_root / f"judged_pairs__{run_name}__{backend}_pairwise_v1.csv"
            single_score_csv = backend_root / f"scoreboard_single__{backend}_single_v1.csv"
            pair_score_csv = backend_root / f"scoreboard_pairwise__{backend}_pairwise_v1.csv"

            run_cmd([
                sys.executable,
                "scripts/eval/judge/llm_judge_single.py",
                "--in_csv", str(subset_csv),
                "--out_csv", str(single_out_csv),
                "--prompt_config", args.judge_single_config,
                "--judge_backend", backend,
                "--n_samples", str(args.judge_n_samples),
                "--seed_base", str(args.judge_seed_base),
                "--resume",
            ])

            run_cmd([
                sys.executable,
                "scripts/eval/judge/llm_judge_pairwise.py",
                "--in_csv", str(pair_in_csv),
                "--out_csv", str(pair_out_csv),
                "--prompt_config", args.judge_pairwise_config,
                "--judge_backend", backend,
                "--n_samples", str(args.judge_n_samples),
                "--seed_base", str(args.judge_seed_base),
                "--resume",
            ])

            run_cmd([
                sys.executable,
                "scripts/eval/judge/collect_single_scoreboard.py",
                "--judged_root", str(backend_root),
                "--pattern", f"judged_single__*__{backend}_single_v1.csv",
                "--out_csv", str(single_score_csv),
            ])

            run_cmd([
                sys.executable,
                "scripts/eval/judge/collect_pairwise_scoreboard.py",
                "--judged_root", str(backend_root),
                "--pattern", f"judged_pairs__*__{backend}_pairwise_v1.csv",
                "--out_csv", str(pair_score_csv),
            ])

            backend_outputs[backend] = {
                "single_output_csv": str(single_out_csv),
                "pair_output_csv": str(pair_out_csv),
                "single_scoreboard": str(single_score_csv),
                "pair_scoreboard": str(pair_score_csv),
            }

        out = {
            "pair_input": pair_meta,
            "backends": backend_outputs,
        }
        mark_stage(state, stage, "done", out)
        write_json(state_json, state)

    elif stage == "detector":
        det_run_dir = runs_root / "eval" / "det" / args.cohort / run_name
        det_root = runs_root / "eval" / "det" / args.cohort
        det_score_csv = det_root / "scoreboard_detector__tfidf_lr_v1.csv"

        run_cmd([
            sys.executable,
            "scripts/eval/detector/tfidf_lr.py",
            "--real_train_csv", str(real_train_csv),
            "--real_test_csv", str(real_test_csv),
            "--gen_csv", str(subset_csv),
            "--out_dir", str(det_run_dir),
            "--run_name", run_name,
            "--common_target_ids_csv", str(common_ids_csv),
        ])

        run_cmd([
            sys.executable,
            "scripts/eval/detector/collect_detector_scoreboard.py",
            "--reports_root", str(det_root),
            "--out_csv", str(det_score_csv),
        ])

        out = {
            "detector_report": str(det_run_dir / "report.json"),
            "detector_scoreboard": str(det_score_csv),
        }
        mark_stage(state, stage, "done", out)
        write_json(state_json, state)

    elif stage == "master":
        dist_csv = runs_root / "eval" / "dist" / args.cohort / f"scoreboard_dist_{args.cohort}.csv"
        det_csv = runs_root / "eval" / "det" / args.cohort / "scoreboard_detector__tfidf_lr_v1.csv"
        out_csv = runs_root / "eval" / "master" / args.cohort / "master_scoreboard__v1.csv"

        qwen_single_csv = runs_root / "eval" / "judge_outputs" / args.cohort / "qwen" / "scoreboard_single__qwen_single_v1.csv"
        qwen_pair_csv = runs_root / "eval" / "judge_outputs" / args.cohort / "qwen" / "scoreboard_pairwise__qwen_pairwise_v1.csv"
        # Backward compatibility: old flat paths.
        if not qwen_single_csv.exists():
            qwen_single_csv = runs_root / "eval" / "judge_outputs" / args.cohort / "scoreboard_single__qwen_single_v1.csv"
        if not qwen_pair_csv.exists():
            qwen_pair_csv = runs_root / "eval" / "judge_outputs" / args.cohort / "scoreboard_pairwise__qwen_pairwise_v1.csv"

        llama_single_csv = runs_root / "eval" / "judge_outputs" / args.cohort / "llama" / "scoreboard_single__llama_single_v1.csv"
        llama_pair_csv = runs_root / "eval" / "judge_outputs" / args.cohort / "llama" / "scoreboard_pairwise__llama_pairwise_v1.csv"

        cmd = [
            sys.executable,
            "scripts/eval/collect_master_scoreboard.py",
            "--dist_csv", str(dist_csv),
            "--detector_csv", str(det_csv),
            "--out_csv", str(out_csv),
        ]
        if qwen_single_csv.exists():
            cmd.extend(["--single_csv_qwen", str(qwen_single_csv)])
        if qwen_pair_csv.exists():
            cmd.extend(["--pairwise_csv_qwen", str(qwen_pair_csv)])
        if llama_single_csv.exists():
            cmd.extend(["--single_csv_llama", str(llama_single_csv)])
        if llama_pair_csv.exists():
            cmd.extend(["--pairwise_csv_llama", str(llama_pair_csv)])

        run_cmd(cmd)

        out = {
            "master_scoreboard": str(out_csv),
            "single_csv_qwen": str(qwen_single_csv) if qwen_single_csv.exists() else None,
            "pairwise_csv_qwen": str(qwen_pair_csv) if qwen_pair_csv.exists() else None,
            "single_csv_llama": str(llama_single_csv) if llama_single_csv.exists() else None,
            "pairwise_csv_llama": str(llama_pair_csv) if llama_pair_csv.exists() else None,
        }
        mark_stage(state, stage, "done", out)
        write_json(state_json, state)

    elif stage == "compare":
        master_csv = runs_root / "eval" / "master" / args.cohort / "master_scoreboard__v1.csv"
        if not master_csv.exists():
            raise RuntimeError(f"master scoreboard not found: {master_csv}")

        comparison_csv = Path(args.comparison_csv) if args.comparison_csv else runs_root / "eval" / "master" / args.cohort / f"comparison__{run_name}__vs_baselines.csv"

        run_cmd([
            sys.executable,
            "scripts/eval/pipeline/write_baseline_comparison.py",
            "--master_csv", str(master_csv),
            "--run_name", run_name,
            "--model_family", model_family,
            "--out_csv", str(comparison_csv),
        ])

        fs5, zs = baseline_run_names(model_family)
        out = {
            "comparison_csv": str(comparison_csv),
            "baseline_runs_expected": [fs5, zs],
        }
        mark_stage(state, stage, "done", out)
        write_json(state_json, state)

        upsert_manifest_row(
            manifest_csv,
            {
                "run_name": run_name,
                "model_family": model_family,
                "prompt_variant": prompt_variant,
                "dataset": args.dataset,
                "cohort": args.cohort,
                "gen_csv": str(gen_csv),
                "subset_csv": str(subset_csv),
                "created_at": state.get("created_at", utc_now_iso()),
                "updated_at": utc_now_iso(),
                "status": "completed",
                "notes": f"comparison={comparison_csv}",
            },
        )

    print("\n=== Stage Complete ===")
    print(f"stage={stage}")
    print(f"state_json={state_json}")
    print(json.dumps(state.get("stage_outputs", {}).get(stage, {}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
