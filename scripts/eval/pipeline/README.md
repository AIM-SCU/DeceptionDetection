# Nepali Human-Likeness Eval Pipeline

This pipeline supports research-grade generation human-likeness evaluation for Nepali movie reviews.

## Stages

1. `register`
2. `validate`
3. `subset`
4. `dist`
5. `judge`
6. `detector`
7. `master`
8. `compare`

State is persisted in:

- `languages/nepali/runs/yt_nepali_movie_reviews/eval/pipeline/states/<cohort>/<run>.json`

Manifest is persisted in:

- `languages/nepali/runs/yt_nepali_movie_reviews/eval/pipeline/pipeline_manifest.csv`

## Required generated-run contract

Input generated CSV must contain at least:

- `target_id`
- `Review`
- `sentiment`
- `status`

## Research-grade judge behavior (stage=`judge`)

- Exact dedupe on generated `Review` can be enabled before judging (`--judge_dedupe_exact`).
- Pairwise input is built with:
  - K-matching by sentiment bucket (`--pair_k_matches`, default `3`)
  - exact-balanced left-right assignment (`--pair_exact_balance_lr`, default ON; difference <= 1)
  - swap-all debias for main pairs (`--pairwise_debias_swap_all`, default ON), emitting two orders per conceptual pair
  - swap subset (`pair_role=swap`) for invariance checks
  - retest subset (`pair_role=retest`) for reliability checks
  - controls (`control_type`): `real_vs_template`, `real_vs_real`, `gen_vs_gen`, each with configurable counts and balanced sides
  - `real_vs_template` gate is tie-aware: pass requires high real-like score (`real_win + 0.5*tie`) and low template-win rate
- Single judging runs on both generated and real references (`source_type=gen|real`).

## Pairwise headline metrics

Collector outputs include:

- `gen_win_rate`
- `tie_rate`
- `human_likeness_H = gen_win_rate + 0.5 * tie_rate`
- `real_win_rate`
- `net_advantage_delta = gen_win_rate - real_win_rate`
- 95% bootstrap CIs (default unit: gen-item cluster)
- supporting signals (`mean_confidence`, `mean_margin`)
- reliability gates: position bias, swap consistency, test-retest, controls

## Single supporting metrics

Collector outputs include:

- `mu_gen`
- `mu_real`
- `gap_G = mu_gen - mu_real`
- `ks_stat`
- `wasserstein_dist`
- `mu_real_drift_vs_prev` and drift alert flag
- clarity aliases: `ai_prob_mean_gen`, `label_AI_rate_gen`, `label_HUMAN_rate_gen`

## Raw outputs

- Pairwise judged CSVs remain in `eval/judge_outputs/...`.
- Normalized pairwise raw exports are written by collector into `pairwise_normalized_raw/` as CSV + JSONL (Parquet optional).

## Staged usage

From repo root, run sequentially:

```bash
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage register --run_name qwen3_fs5_nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv --cohort common_subset_v2
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage validate --run_name qwen3_fs5_nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv --cohort common_subset_v2
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage subset   --run_name qwen3_fs5_nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv --cohort common_subset_v2
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage dist     --run_name qwen3_fs5_nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv --cohort common_subset_v2
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage judge    --run_name qwen3_fs5_nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv --cohort common_subset_v2 --judge_backends qwen,llama --judge_pairwise_config configs/nepali/judge/judge_pairwise_v2_tie.json --pair_k_matches 3 --pairwise_debias_swap_all --pair_exact_balance_lr --pair_control_real_template_n 60 --pair_control_real_real_n 60 --pair_control_gen_gen_n 60 --pair_bootstrap_iters 2000 --control_real_template_min 0.80 --control_real_template_gen_max 0.05 --judge_dedupe_exact
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage detector --run_name qwen3_fs5_nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv --cohort common_subset_v2
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage master   --run_name qwen3_fs5_nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv --cohort common_subset_v2
```

## One-command runner

Use the wrapper to run generation (optional) and full eval through `master`:

```bash
python scripts/eval/pipeline/run_nepali_human_likeness_runner.py \
  --run_name qwen3_fs5_nepali_v2_hl \
  --generator_backend qwen \
  --targets_csv languages/nepali/datasets/yt_nepali_movie_reviews/targets/gen_targets_testmatch.csv \
  --gen_prompt_config configs/nepali/gen/fs5_nepali_v2.json \
  --cohort common_subset_v2 \
  --judge_backends qwen \
  --judge_single_config configs/nepali/judge/judge_single_qwen_v2.json \
  --judge_pairwise_config configs/nepali/judge/judge_pairwise_qwen_v2_tie.json
```

Use an existing generated run:

```bash
python scripts/eval/pipeline/run_nepali_human_likeness_runner.py \
  --skip_generate \
  --run_name qwen3_fs5_nepali_v2 \
  --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv \
  --cohort common_subset_v2 \
  --judge_backends qwen \
  --judge_pairwise_config configs/nepali/judge/judge_pairwise_qwen_v2_tie.json
```

Dry run (20 items):

```bash
python scripts/eval/pipeline/run_nepali_human_likeness_runner.py \
  --skip_generate \
  --run_name qwen3_fs5_nepali_v2_dry20 \
  --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_fs5_nepali_v2.csv \
  --cohort common_subset_v2 \
  --judge_backends qwen \
  --dry_run_n 20
```

## Matrix runner with go/no-go gates

For reproducible 8-run human-likeness execution with mandatory
`dist -> gate -> judge -> gate` flow, use:

```bash
scripts/eval/run_hl_matrix.sh --help
```

Examples:

```bash
# Remaining 7 runs (baseline already done), in requested order
scripts/eval/run_hl_matrix.sh --only qwen3_zs_nepali_v2_en_hl,llama31_fs5_nepali_v2_en_hl,llama31_zs_nepali_v2_en_hl,qwen3_fs5_nepali_v2_hl,qwen3_zs_nepali_v2_hl,llama31_fs5_nepali_v2_hl,llama31_zs_nepali_v2_hl

# Batch A only (English prompt runs)
scripts/eval/run_hl_matrix.sh --batch A

# Batch B only (Nepali prompt runs)
scripts/eval/run_hl_matrix.sh --batch B

# Resume style run using existing generated CSVs
scripts/eval/run_hl_matrix.sh --batch A --skip-generate
```

The matrix runner enforces:

- Dist gates before judge:
  - usable rate threshold
  - zero leakage
  - duplicate/Latin-rate thresholds
  - word/sentence-length delta thresholds
- Judge reliability gates after non-recursive recollection:
  - reliable flag
  - position-bias pass
  - swap-consistency pass
  - test-retest pass
  - controls pass

## Llama ZS remediation workflow (post DIST_FAIL)

When `llama31_zs_nepali_v2_en_hl` or `llama31_zs_nepali_v2_hl` fails dist gates,
use the dedicated two-pass remediation runner with Llama-specific ZS configs:

- `configs/nepali/gen/zs_nepali_v2_llama_fix1.json` (format-first, lower temperature)
- `configs/nepali/gen/zs_nepali_v2_llama_fix2.json` (diversity tune + anti-dup)

Run both failed slots:

```bash
python scripts/eval/run_llama_zs_remediation.py
```

Enable third attempt (`fix3`) with generator-side duplicate rejection:

```bash
python scripts/eval/run_llama_zs_remediation.py \
  --enable_fix3 \
  --gen_enforce_unique_review \
  --gen_duplicate_retry_budget 24 \
  --gen_duplicate_seed_stride 37
```

Run English slot only:

```bash
python scripts/eval/run_llama_zs_remediation.py --only_slot en
```

Run Nepali slot only:

```bash
python scripts/eval/run_llama_zs_remediation.py --only_slot hl
```

Use existing generated CSVs for reruns:

```bash
python scripts/eval/run_llama_zs_remediation.py --skip_generate
```

Write canonical mapping only (no new generation/eval):

```bash
python scripts/eval/run_llama_zs_remediation.py --write_canonical_only
```

Artifacts written:

- Canonical mapping:
  - `languages/nepali/runs/yt_nepali_movie_reviews/eval/master/common_subset_v2/canonical_run_map__v2_hl.csv`
- Remediation attempts log:
  - `languages/nepali/runs/yt_nepali_movie_reviews/eval/master/common_subset_v2/remediation_log__llama_zs_v2.csv`
