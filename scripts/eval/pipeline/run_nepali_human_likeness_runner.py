#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def run_cmd(cmd):
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_dry_targets_csv(targets_csv: Path, out_csv: Path, n: int) -> Path:
    df = pd.read_csv(targets_csv)
    if "target_id" in df.columns:
        df = df.sort_values("target_id")
    df = df.head(n).copy()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return out_csv


def build_dry_gen_csv(gen_csv: Path, out_csv: Path, n: int) -> Path:
    df = pd.read_csv(gen_csv)
    if "target_id" in df.columns:
        df = df.sort_values("target_id")
    df = df.head(n).copy()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return out_csv


def build_common_ids_from_gen(gen_csv: Path, out_csv: Path) -> Path:
    df = pd.read_csv(gen_csv)
    if "target_id" not in df.columns:
        raise RuntimeError(f"gen_csv missing target_id: {gen_csv}")
    ids = pd.to_numeric(df["target_id"], errors="coerce").dropna().astype(int).drop_duplicates().sort_values()
    out = pd.DataFrame({"target_id": ids.tolist()})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command generation-human-likeness evaluation runner")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--cohort", default="common_subset_v2")
    ap.add_argument("--exp_tag", default="")
    ap.add_argument("--dataset", default="yt_nepali_movie_reviews")
    ap.add_argument("--dataset_root", default="languages/nepali/datasets/yt_nepali_movie_reviews")
    ap.add_argument("--runs_root", default="languages/nepali/runs/yt_nepali_movie_reviews")

    ap.add_argument("--skip_generate", action="store_true")
    ap.add_argument("--generator_backend", choices=["qwen", "llama"], default="qwen")
    ap.add_argument("--targets_csv", default="")
    ap.add_argument("--gen_prompt_config", default="")
    ap.add_argument("--gen_csv", default="")
    ap.add_argument("--prompt_lang", choices=["nepali", "english"], default="nepali")
    ap.add_argument("--domain", default="movie")
    ap.add_argument("--gen_max_tries", type=int, default=3)
    ap.add_argument("--gen_resume", action="store_true")

    ap.add_argument("--common_ids_csv", default="")

    ap.add_argument("--judge_single_config", default="configs/nepali/judge/judge_single_v1.json")
    ap.add_argument("--judge_pairwise_config", default="configs/nepali/judge/judge_pairwise_v2_tie.json")
    ap.add_argument("--judge_backends", default="qwen")
    ap.add_argument("--judge_n_samples", type=int, default=1)
    ap.add_argument("--judge_seed_base", type=int, default=12345)

    ap.add_argument("--pair_k_matches", type=int, default=3)
    ap.add_argument("--pair_match_seed", type=int, default=12345)
    ap.add_argument("--pair_swap_fraction", type=float, default=0.20)
    ap.add_argument("--pair_retest_fraction", type=float, default=0.20)
    ap.add_argument("--pair_control_n_each", type=int, default=12)
    ap.add_argument("--pair_control_real_template_n", type=int, default=60)
    ap.add_argument("--pair_control_real_real_n", type=int, default=60)
    ap.add_argument("--pair_control_gen_gen_n", type=int, default=60)
    ap.add_argument("--pairwise_debias_swap_all", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pair_exact_balance_lr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pair_bootstrap_iters", type=int, default=2000)
    ap.add_argument("--pair_bootstrap_seed", type=int, default=12345)
    ap.add_argument("--pair_bootstrap_unit", default="cluster", choices=["cluster", "pair", "both"])

    ap.add_argument("--position_bias_max_abs", type=float, default=0.05)
    ap.add_argument("--swap_consistency_min", type=float, default=0.80)
    ap.add_argument("--test_retest_agreement_min", type=float, default=0.75)
    ap.add_argument("--control_real_template_min", type=float, default=0.80)
    ap.add_argument("--control_real_template_gen_max", type=float, default=0.05)
    ap.add_argument("--control_balanced_max_gap", type=float, default=0.15)
    ap.add_argument("--control_balanced_min_tie", type=float, default=0.20)
    ap.add_argument("--single_mu_real_drift_threshold", type=float, default=0.05)
    ap.add_argument("--judge_dedupe_exact", action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument("--dry_run_n", type=int, default=0)
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    exp_tag = str(args.exp_tag or "").strip().strip("/")
    cohort_dir = Path(args.cohort)

    tmp_root = runs_root / "eval" / "pipeline" / "tmp" / args.cohort / (exp_tag if exp_tag else "default") / args.run_name
    tmp_root.mkdir(parents=True, exist_ok=True)

    if args.skip_generate:
        if not args.gen_csv:
            raise RuntimeError("--skip_generate requires --gen_csv")
        gen_csv = Path(args.gen_csv)
        if not gen_csv.exists():
            raise RuntimeError(f"gen_csv does not exist: {gen_csv}")
    else:
        if not args.targets_csv:
            raise RuntimeError("Generation requires --targets_csv")
        if not args.gen_prompt_config:
            raise RuntimeError("Generation requires --gen_prompt_config")

        targets_csv = Path(args.targets_csv)
        if not targets_csv.exists():
            raise RuntimeError(f"targets_csv does not exist: {targets_csv}")

        if args.dry_run_n > 0:
            targets_csv = build_dry_targets_csv(targets_csv, tmp_root / f"targets_dry{args.dry_run_n}.csv", args.dry_run_n)

        if args.gen_csv:
            gen_csv = Path(args.gen_csv)
        else:
            if exp_tag:
                gen_csv = runs_root / "gen" / cohort_dir / exp_tag / f"{args.run_name}.csv"
            else:
                gen_csv = runs_root / "gen" / f"{args.run_name}.csv"
        gen_csv.parent.mkdir(parents=True, exist_ok=True)

        gen_script = (
            "scripts/gen/qwen/generate_qwen_nepali_reviews.py"
            if args.generator_backend == "qwen"
            else "scripts/gen/llama/generate_llama_nepali_reviews.py"
        )
        gen_cmd = [
            sys.executable,
            gen_script,
            "--targets_csv",
            str(targets_csv),
            "--out_csv",
            str(gen_csv),
            "--run_id",
            args.run_name,
            "--domain",
            args.domain,
            "--prompt_lang",
            args.prompt_lang,
            "--prompt_config",
            args.gen_prompt_config,
            "--max_tries",
            str(args.gen_max_tries),
        ]
        if args.gen_resume:
            gen_cmd.append("--resume")
        run_cmd(gen_cmd)

    if args.dry_run_n > 0:
        gen_csv = build_dry_gen_csv(gen_csv, tmp_root / f"{args.run_name}__dry{args.dry_run_n}.csv", args.dry_run_n)
        common_ids_csv = build_common_ids_from_gen(gen_csv, tmp_root / f"common_target_ids__dry{args.dry_run_n}.csv")
    else:
        common_ids_csv = Path(args.common_ids_csv) if args.common_ids_csv else (runs_root / "gen" / cohort_dir / "common_target_ids.csv")

    stage_script = "scripts/eval/pipeline/run_nepali_eval_pipeline.py"

    common_cmd = [
        sys.executable,
        stage_script,
        "--run_name",
        args.run_name,
        "--gen_csv",
        str(gen_csv),
        "--dataset",
        args.dataset,
        "--cohort",
        args.cohort,
        "--dataset_root",
        args.dataset_root,
        "--runs_root",
        args.runs_root,
        "--common_ids_csv",
        str(common_ids_csv),
        "--judge_single_config",
        args.judge_single_config,
        "--judge_pairwise_config",
        args.judge_pairwise_config,
        "--judge_backends",
        args.judge_backends,
        "--judge_n_samples",
        str(args.judge_n_samples),
        "--judge_seed_base",
        str(args.judge_seed_base),
        "--pair_k_matches",
        str(args.pair_k_matches),
        "--pair_match_seed",
        str(args.pair_match_seed),
        "--pair_swap_fraction",
        str(args.pair_swap_fraction),
        "--pair_retest_fraction",
        str(args.pair_retest_fraction),
        "--pair_control_n_each",
        str(args.pair_control_n_each),
        "--pair_control_real_template_n",
        str(args.pair_control_real_template_n),
        "--pair_control_real_real_n",
        str(args.pair_control_real_real_n),
        "--pair_control_gen_gen_n",
        str(args.pair_control_gen_gen_n),
        "--pair_bootstrap_iters",
        str(args.pair_bootstrap_iters),
        "--pair_bootstrap_seed",
        str(args.pair_bootstrap_seed),
        "--pair_bootstrap_unit",
        str(args.pair_bootstrap_unit),
        "--position_bias_max_abs",
        str(args.position_bias_max_abs),
        "--swap_consistency_min",
        str(args.swap_consistency_min),
        "--test_retest_agreement_min",
        str(args.test_retest_agreement_min),
        "--control_real_template_min",
        str(args.control_real_template_min),
        "--control_real_template_gen_max",
        str(args.control_real_template_gen_max),
        "--control_balanced_max_gap",
        str(args.control_balanced_max_gap),
        "--control_balanced_min_tie",
        str(args.control_balanced_min_tie),
        "--single_mu_real_drift_threshold",
        str(args.single_mu_real_drift_threshold),
    ]

    if exp_tag:
        common_cmd.extend(["--exp_tag", exp_tag])

    if args.judge_dedupe_exact:
        common_cmd.append("--judge_dedupe_exact")
    else:
        common_cmd.append("--no-judge_dedupe_exact")
    if args.pairwise_debias_swap_all:
        common_cmd.append("--pairwise_debias_swap_all")
    else:
        common_cmd.append("--no-pairwise_debias_swap_all")
    if args.pair_exact_balance_lr:
        common_cmd.append("--pair_exact_balance_lr")
    else:
        common_cmd.append("--no-pair_exact_balance_lr")

    for stage in ["register", "validate", "subset", "dist", "judge", "detector", "master"]:
        cmd = common_cmd + ["--stage", stage]
        run_cmd(cmd)

    print("\nCompleted full human-likeness pipeline through stage=master")
    print(f"run_name={args.run_name}")
    print(f"gen_csv={gen_csv}")


if __name__ == "__main__":
    main()
