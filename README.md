# DeceptionDetection

Multilingual deception detection of AI-generated fake reviews, extending the [MAiDE-up](https://arxiv.org/abs/2404.12938) framework to **low-resource languages** not covered in the original 10-language dataset. A research collaboration between Santa Clara University's AIM Lab and Amazon.

## Research Goal

Detect AI-generated fake reviews across languages where both datasets and detectors are scarce. We generate fake reviews using open-source LLMs (Qwen3, Llama 3.1), evaluate their quality against real human-written reviews, and build classifiers to distinguish them.

### Core Research Questions

1. What are the linguistic markers of AI-generated reviews in low-resource languages?
2. How well can we detect AI-generated reviews with limited training data?
3. How do different LLM generators vary in detectability across languages?
4. How robust are detectors to paraphrase/rewrite attacks?

## Languages

| Language | Domain | Real Data Source | Status |
|----------|--------|-----------------|--------|
| **Nepali** | Movie reviews | YouTube comments (602 reviews, Devanagari) | Active -- generation + evaluation pipeline complete |
| **Korean** | Hotel reviews | Booking.com | Active -- 4 LLMs tested (Qwen3, Naver, LG, Kakao) |
| **Hausa** | Movie reviews | YouTube/Kannywood (5,000+ comments) | Active -- generation + judge evaluation |
| **Swahili** | Mixed/hotel | Twitter corpus (1.5M tweets) | Planned -- keyword mining needed |
| **Igbo** | Market sentiment | NaijaSenti (~30K tweets) | Planned -- keyword filtering needed |

## Project Structure

```
configs/
  nepali/gen/                 # Prompt configs for Nepali review generation
    zs_nepali_v1.json         # Zero-shot v1 (basic)
    fs2_nepali_v3.json        # 2-shot v3 (best -- colloquial, short)
    zs_nepali_v3.json         # Zero-shot v3 (improved)
  nepali/judge/               # LLM-as-Judge configs (single + pairwise)

scripts/
  gen/
    qwen/generate_qwen_nepali_reviews.py    # Qwen3-14B generation
    llama/generate_llama_nepali_reviews.py   # Llama 3.1-8B-Instruct generation
  eval/
    pipeline/run_nepali_eval_pipeline.py     # End-to-end evaluation pipeline
    detector/tfidf_lr.py                     # TF-IDF + Logistic Regression detector
    dist/generated_reviews_report.py         # Distribution analysis
    judge/                                   # LLM-as-Judge (single, pairwise, Qwen, Llama)
  utils/
    preprocess_yt_nepali_movie_reviews.py    # Dataset preprocessing

languages/                    # Datasets, targets, generated outputs, eval results (gitignored)
```

## Generation Pipeline

1. Load prompt config JSON (system prompt + user templates + few-shot settings)
2. Load targets CSV (`target_id`, `seed`, `sentiment`, `domain`)
3. For each target: build chat messages -> generate with LLM -> parse JSON response -> validate script/language
4. Output CSV with review text, score, quality status, and full metadata

### Models

| Model | Size | Nepali Support | Notes |
|-------|------|---------------|-------|
| Qwen3 | 14B | Good (with Nepali prompt) | Supports seq + batch generation modes |
| Llama 3.1 Instruct | 8B | Limited (not official) | Extra JSON salvage logic for malformed output |

### Prompt Versions (Nepali)

| Version | Style | Length | Key Changes |
|---------|-------|--------|-------------|
| v1 | Formal "real user" | 25-80 words | Basic, allows movie names |
| v2 | Intermediate | Closer to real | Reduced Hindi drift, better distribution |
| v3 | Colloquial "native moviegoer" | 12-35 words | No movie names, ASCII digits, concrete details |

## Evaluation

### Detection Methods
- **TF-IDF + Logistic Regression** -- primary lightweight classifier
- **XLM-RoBERTa** -- fine-tuned multilingual transformer (94.8% on original MAiDE-up)
- **LLM-as-Judge** -- rubric-based scoring (human_likeness, ai_probability, confidence)
- **Raidar** -- rewrite-based detection using Levenshtein/Jaccard similarity features
- **Combined (Rubric + Rewrite)** -- best overall (ROC AUC 0.9136)

### Key Metrics
- `down_empty_diff` -- gap between real and generated downside-empty rates
- `distinct2` -- lexical diversity (distinct bigram ratio)
- `det80_acc/f1` -- detection accuracy on 80/20 split
- `few20_acc/f1` -- detection accuracy on few-shot (20 per class) split

## Foundational Paper

**MAiDE-up: Multilingual Deception Detection of GPT-generated Hotel Reviews**
Oana Ignat, Xiaomeng Xu, Rada Mihalcea (University of Michigan)
[arXiv:2404.12938](https://arxiv.org/abs/2404.12938) | [GitHub](https://github.com/MichiganNLP/multilingual_reviews_deception) | NAACL 2025

- 20,000 hotel reviews (10K real from Booking.com + 10K GPT-4 generated)
- 10 languages, 10 cities, balanced POS/NEG sentiment
- XLM-RoBERTa: 94.8% accuracy; Human: 71.5% accuracy

## Team

| Name | Role | Focus |
|------|------|-------|
| **Oana Ignat** | PI (SCU, AIM Lab) | Research direction, multilingual NLP |
| **Aman Goel** | Amazon Liaison | Advisory, coordination |
| **Jay Im** | Graduate RA | Korean, Hausa, Swahili/Igbo, low-resource pipeline |
| **Jeromy Chang** | Graduate RA | Nepali generation/evaluation, shared pipeline |

## Compute

- **WAVE HPC** at Santa Clara University
- Model checkpoints: `/WAVE/datasets/oignat_lab/`
- GPU instances with local Qwen3 and Llama 3.1 weights

## Documentation

- [`CLAUDE.md`](CLAUDE.md) -- AI assistant context and project conventions
- [`CONTEXT.md`](CONTEXT.md) -- Deep research context with all experimental results
- [`CHANGELOG.md`](CHANGELOG.md) -- Version history and notable changes
- [`DeceptionDetection_Weekly_Updates.md`](DeceptionDetection_Weekly_Updates.md) -- Full team meeting notes

## License

Research use. See ethical considerations in the [MAiDE-up paper](https://arxiv.org/abs/2404.12938).
