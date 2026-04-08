# CLAUDE.md -- AI Assistant Context

## Project Identity

**DeceptionDetection** -- Multilingual deception detection of AI-generated fake reviews.
Extends the MAiDE-up paper (arXiv:2404.12938) to low-resource languages.

- **PI**: Oana Ignat (SCU, AIM Lab director, oignat@scu.edu)
- **Amazon contact**: Aman Goel (goelaman)
- **GitHub org**: AIM-SCU
- **Primary languages**: Nepali, Korean, Hausa (active); Swahili, Igbo (planned)

## Repository Layout

```
configs/
  nepali/gen/*.json           # Prompt configs (system prompt, user templates, fewshot)
  nepali/judge/*.json         # LLM-as-Judge configs (single + pairwise evaluation)

scripts/
  gen/qwen/                   # Qwen3-14B Nepali generation (seq + batch_ctx modes)
  gen/llama/                  # Llama 3.1-8B-Instruct Nepali generation
  eval/pipeline/              # End-to-end eval pipeline (1,400+ lines)
  eval/detector/              # TF-IDF + LR detector + scoreboard collector
  eval/dist/                  # Distribution analysis (word count, Hindi drift, duplicates)
  eval/judge/                 # LLM judge scripts (single, pairwise, Qwen, Llama variants)
  utils/                      # Dataset preprocessing

languages/                    # Datasets + outputs + eval results (gitignored)

DeceptionDetection_Weekly_Updates.md   # Team meeting notes (tracked)
CONTEXT.md                             # Detailed research context with all results
CHANGELOG.md                           # Version history
```

## Key Conventions

### Prompt Config Format (JSON)
```json
{
  "prompt_version": "nepali_movie_fs2_v3",
  "system_prompt": { "nepali": "...", "english": "..." },
  "user_prompt_templates": {
    "POS": { "nepali": "...", "english": "..." },
    "NEG": { "nepali": "...", "english": "..." }
  },
  "fewshot": { "enabled": true, "k": 2, "train_csv": "...", ... }
}
```

### Generation Output CSV Columns
`run_id`, `target_id`, `seed`, `label`, `sentiment`, `domain`, `prompt_lang`,
`Review`, `Review_Score`, `is_devanagari_ok`, `raw_model_output`, `status`, ...

### Devanagari Validation
- Regex: `[\u0900-\u097F]` for Devanagari, `[A-Za-z]` for Latin
- Reject if any Latin characters found; require at least one Devanagari character
- Retry up to `max_tries` with seed increment on failure

### Score Ranges
- POS sentiment: Review_Score 7-10
- NEG sentiment: Review_Score 1-6

## Compute Environment

- **WAVE HPC** at Santa Clara University
- Model paths: `/WAVE/datasets/oignat_lab/QWEN3`, `/WAVE/datasets/oignat_lab/Meta-Llama-3.1-8B-Instruct`
- Working dirs: `/WAVE/projects/oignat_lab/`
- Nepali fewshot pool: `languages/nepali/datasets/yt_nepali_movie_reviews/splits/train.csv`

## Active Branches

| Branch | Owner | Focus |
|--------|-------|-------|
| `main` | -- | Merged stable code |
| `Jeromy` | Jeromy Chang | Nepali generation, eval pipeline, v2/v3 configs |
| `jay` | Jay Im | Hausa/Swahili eval, Llama judge, multi-language pipeline |
| `pr-qwen-v3-only` | -- | Merged PR for Qwen v3 prompts |

## Important Technical Details

- Qwen3 with English prompt produces **Hindi** instead of Nepali (similar Devanagari scripts) -- always use Nepali prompts
- Llama 3.1 has extra salvage logic for malformed JSON (doubled quotes, freeform text, Devanagari digits)
- v3 prompts are the current best: colloquial, 12-35 words, no movie names, ASCII digits for score
- LLM judges exhibit **self-model bias** -- lenient on their own model's output
- Sentiment-based filtering with high confidence thresholds causes **class imbalance** (human reviews filtered out disproportionately)

## Related Projects

- **MAiDE-up**: https://github.com/MichiganNLP/multilingual_reviews_deception
