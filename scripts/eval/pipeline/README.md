# Nepali Baseline-Anchored Eval Pipeline

This pipeline runs staged evaluation for one generated run and anchors comparison to frozen same-model FS5/ZS baselines.

## Stages

Run one stage at a time and wait for review before moving forward:

1. `register`
2. `validate`
3. `subset`
4. `dist`
5. `judge`
6. `detector`
7. `master`
8. `compare`

State is persisted in:

- `languages/nepali/runs/yt_nepali_movie_reviews/eval/pipeline/states/<run>__<cohort>.json`

Run registration manifest:

- `languages/nepali/runs/yt_nepali_movie_reviews/eval/pipeline/pipeline_manifest.csv`

## Required run contract

Input generated CSV must contain at least:

- `target_id`
- `Review`
- `sentiment`
- `status`

## Example usage

From repo root:

```bash
python scripts/eval/pipeline/run_nepali_eval_pipeline.py \
  --stage register \
  --run_name qwen3_prompt-nepali_v2 \
  --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
```

Then continue with the same `run_name` and `gen_csv`:

```bash
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage validate --run_name qwen3_prompt-nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage subset   --run_name qwen3_prompt-nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage dist     --run_name qwen3_prompt-nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage judge    --run_name qwen3_prompt-nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage detector --run_name qwen3_prompt-nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage master   --run_name qwen3_prompt-nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
python scripts/eval/pipeline/run_nepali_eval_pipeline.py --stage compare  --run_name qwen3_prompt-nepali_v2 --gen_csv languages/nepali/runs/yt_nepali_movie_reviews/gen/qwen3_prompt-nepali_v2.csv
```

## Notes

- Pinned subset defaults to: `languages/nepali/runs/yt_nepali_movie_reviews/gen/<cohort>/common_target_ids.csv`
- Pairwise judge input is built via `target_id` join against real test split.
- No composite score is computed. Output remains metric-first.
