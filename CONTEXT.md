# DeceptionDetection: Full Research Context

## 1. Research Problem

Online review platforms (Booking.com, Yelp, Amazon) are increasingly targeted by AI-generated fake reviews. While detection methods exist for English, **low-resource languages lack both datasets and detectors**. This project extends the MAiDE-up framework to languages underrepresented in NLP research.

### Core Research Questions

1. What are the linguistic markers of AI-generated reviews in low-resource languages?
2. How well can we detect AI-generated reviews in these languages with limited training data?
3. How do different LLM generators (Qwen3, Llama, Naver, LG EXAONE, Kakao) vary in detectability?
4. How robust are detectors to paraphrase/rewrite attacks?

---

## 2. MAiDE-up Foundation (arXiv:2404.12938v2)

**MAiDE-up: Multilingual Deception Detection of GPT-generated Hotel Reviews**
Oana Ignat, Xiaomeng Xu, Rada Mihalcea -- University of Michigan, NAACL 2025

### Dataset: 20,000 hotel reviews

- 10 languages: Chinese, English, French, German, Italian, Korean, Romanian, Russian, Spanish, Turkish
- 10 cities: Ankara, Beijing, Berlin, Bucharest, Madrid, New Delhi, Paris, Rome, Seoul, Washington
- Balanced: 500 POS + 500 NEG per language, real and generated
- Real: scraped from Booking.com (upside/downside format, scores 1-10)
- Generated: GPT-4 with few-shot prompting, JSON output (`Upside_Review`, `Downside_Review`, `Review_Score`)

### Key Findings

| Finding | Detail |
|---------|--------|
| AI text is longer | Real mean 48.9 words vs generated 83.1 (Qwen3) |
| AI text is less readable | More wordy, more formal |
| AI text is more descriptive | Higher adjective ratio |
| AI mentions cities more | Real 7.7% vs Qwen3 54.1% |
| Real reviews have "human errors" | Lowercase "i", typos -- AI has zero |
| AI always fills in downsides | Real POS reviews often leave downside blank (41.2%) |
| AI uses repeated phrasing | "The staff was unfriendly and unresponsive to our [requests/concerns/complaints]" |
| Best detector: XLM-RoBERTa | 94.8% accuracy (default split), 76.6% (few-shot) |
| Human accuracy | 71.5% overall |
| GPT-4 best at English/Korean | Lowest detection = best imitation |
| GPT-4 worst at German/Romanian | Highest detection |

### Classification Results (All Languages)

| Features | Setup | Accuracy | F1 |
|----------|-------|----------|-----|
| TF-IDF (Random Forest) | default | 87.7 | 86.9 |
| All features (Random Forest) | default | 89.3 | 89.2 |
| XLM-RoBERTa | default | **94.8** | **94.9** |
| XLM-RoBERTa | few-shot | 76.6 | 80.1 |
| Human | -- | 71.5 | 69.1 |

---

## 3. Current Language Extensions

### 3.1 Nepali (Primary Focus)

**Data source**: YouTube comments on full Nepali movies (602 reviews, HuggingFace)
- Preprocessed: 553 clean reviews (343 POS, 210 NEG) after dedup + non-Devanagari removal
- Split: 443 train / 111 test
- Labeled for sentiment (0=neg, 1=pos), Devanagari script

**Generation challenges**:
- Qwen3 with English prompt produces **Hindi** instead of Nepali (similar Devanagari scripts)
- Qwen3 with Nepali prompt: better but still occasional Hindi vocabulary
- Llama 3.1 doesn't officially support Nepali; worse results, more repetition
- v3 prompts (colloquial, shorter, no movie names) improved quality significantly

**Prompt evolution**:

| Version | Style | Length | Hindi Drift | Key Changes |
|---------|-------|--------|-------------|-------------|
| v1 | Formal "real user" | 25-80 words | +21.6% | Basic, allows movie names |
| v2 | Intermediate | ~14 words | +4.5% | Closer to real distribution |
| v3 | Colloquial "native moviegoer" | 12-35 words | Low | No movie names, ASCII digits, concrete details |

**Distribution evaluation (delta vs real)**:

| Config | delta_wc_mean | delta_sc_mean | delta_hindiish_row | dup_exact |
|--------|-------------|-------------|-------------------|-----------|
| Qwen3_zs v1 | +14.88 | +2.05 | +0.216 | 0.009 |
| Qwen3_zs v2 | +1.94 | +0.96 | +0.045 | 0.000 |
| Qwen3_fs v2 | -0.46 | +0.15 | +0.045 | 0.000 |
| Llama31_fs v1 | +1.14 | +0.13 | -0.027 | 0.000 |
| Llama31_fs v2 | -2.14 | -0.15 | -0.018 | 0.000 |

**LLM Judge evaluation (Nepali)**:
- Qwen few-shot: most human-like to single judge (~9% flagged AI)
- Llama few-shot: most AI-like (~57% flagged AI)
- Pairwise: Llama31 FS5 best separated (real wins 73.7% of comparisons)
- Qwen judge prefers Qwen-generated text (self-model bias confirmed)

**Detector evaluation (TF-IDF + LR)**:

| Config | ROC AUC | Accuracy | Notes |
|--------|---------|----------|-------|
| Qwen3_zs v1 | 1.000 | 1.000 | Trivially detectable |
| Qwen3_fs v2 | 0.989 | 0.870 | Much harder to detect |
| Llama31_fs v1 | 0.989 | 0.717 | Hardest for detector |
| Llama31_fs v2 | 0.885 | 0.739 | Few-shot makes detection harder |

### 3.2 Korean (Jay's Work)

**LLMs tested for Korean generation**:

| Model | Sentiment Acc | Deception Acc | Notes |
|-------|--------------|---------------|-------|
| Qwen3 (Samsung/Alibaba) | 85.0% | 98.2% (F1 0.95) | Best overall |
| Naver AI (HyperCLOVAX) | 86.5% | 100% (F1 1.0) | Perfect but suspicious |
| LG EXAONE | 86.0% | 97.4% (F1 0.94) | Strong |
| Kakao | 86.0% | 100% (F1 1.0) | Perfect but suspicious |

**Key issue**: Sentiment-based filtering (`min_sent_conf=0.70`) creates severe class imbalance -- human reviews get filtered out more (lower confidence mean=0.625) while AI reviews pass through (mean=0.845), inflating deception accuracy. At 0.70 threshold: only 73 human vs 494 AI survive.

### 3.3 Hausa (Low-Resource African)

**Dataset**: HausaMovieReview -- 5,000+ YouTube comments on Kannywood/Labarina series
- Distribution: POS 1304, NEG 924, NEU 688 (dropped neutral)
- Sentiment baseline accuracy: 87.2% (TF-IDF + LR)

**Robustness pipeline**:
1. Build dataset -> 2. Generate AI texts -> 3. Rewrite all texts -> 4. Extract rewrite features -> 5. Evaluate detector
- mT5-base **failed** at Hausa paraphrasing (produced English/gibberish)
- Fixed with: deterministic generation (`do_sample=False`, `num_beams=4`), Hausa-only prompt, quality gate + retry
- Root cause: mT5-base not trained for instruction-following

**AI Detection results (rewrite-based)**:

| Rewriter | Prompt | Accuracy | ROC AUC |
|----------|--------|----------|---------|
| mT5 | Hausa | 88.3% | 0.92 |
| mT5 | English | 75.0% | 0.91 |
| Qwen | Hausa | 98.7% | 1.00 |
| Qwen | English | 97.5% | 0.99 |

---

## 4. English Prompt Engineering (Qwen3 Hotel Reviews)

Systematic evaluation of prompt configs for English hotel review generation.

### Setup
- Split real_English.csv: 800 train (80/20) + 200 benchmark
- 200 targets: 100 POS + 100 NEG, 100 unique hotels, 10 cities
- Evaluation: TF-IDF + Logistic Regression

### Scoreboard Results

| Config | down_empty_diff | distinct2 | det80_acc | det80_f1 | few20_acc | few20_f1 |
|--------|----------------|-----------|-----------|----------|-----------|----------|
| C0 (baseline) | 0.282 | 0.172 | 0.975 | 0.975 | 0.907 | 0.913 |
| C1 | 0.215 | 0.141 | 0.982 | 0.983 | 0.952 | 0.954 |
| C2 | 0.215 | 0.167 | 0.985 | 0.985 | 0.949 | 0.952 |
| C3 (best) | **0.018** | 0.172 | 0.970 | 0.970 | 0.948 | 0.949 |

**Key insight**: C3 dramatically improved `down_empty_diff` (0.018 vs 0.282) by making empty downsides sentiment-aware (allowed only for POS) and using few-shot conditioning with empty downside examples.

---

## 5. LLM-as-Judge Evaluation

### Rubric-based Judge (Llama + Qwen)
- Outputs: `human_likeness`, `ai_probability`, `confidence`, `rationale`
- Problem: poorly calibrated -- flags short messy real reviews as "AI", long coherent generated reviews as "human"
- ROC AUC ~0.475 (worse than random)

### Raidar Methodology
- Rewrite reviews with LLM, then compare original vs rewrite
- Features: Levenshtein normalized distance, Jaccard similarity, length ratio
- Ensemble: Qwen rewrite + Llama rewrite + disagreement
- Rewrite-only: ROC AUC 0.8953, ACC 0.8333

### Combined (Rubric + Rewrite)
- Best overall: **ROC AUC 0.9136, ACC 0.8500, F1 0.8548**

---

## 6. Hausa Cross-Model Judge Evaluation

Comprehensive evaluation comparing Qwen3 vs LLaMA3 as both generators and judges.

### Key Findings
- **LLaMA3 is the best generator for human-likeness** -- consistently passes as human
- **Qwen3 judge is much stricter** than LLaMA3 judge (self-model bias)
- **Hausa prompts produce more human-like output** than English prompts
- **FS8 > FS5 for avoiding detection**; ZS best for raw content quality

### Single Judge Results (Hausa prompt, judged by Qwen3)

| Generator | Setting | AI Prob Mean | AI Rate | Human Rate |
|-----------|---------|-------------|---------|------------|
| LLaMA3 | FS5 | 0.290 | 17.6% | 82.4% |
| LLaMA3 | ZS | 0.332 | 25.5% | 74.5% |
| Qwen3 | FS5 | 0.610 | 62.6% | 37.4% |
| Qwen3 | ZS | 0.886 | 100% | 0% |

### Trade-off Summary

| Feature | LLaMA3 (FS8) | LLaMA3 (ZS) | Qwen3 (Any) |
|---------|-------------|-------------|-------------|
| Passes as Human? | Best | Good | Poor |
| Content Quality? | Acceptable | Best | Good |
| Stability (Eng/Hausa)? | Very Stable | Stable | Unstable |

---

## 7. Planned Expansions

### Swahili
- **Source**: michsethowusu/swahili-sentiments-corpus on HuggingFace
- 1.5M tweets (72.3MB), 53.9% POS / 46.1% NEG
- Need to mine ~5,000 rows with hotel/food/service keywords (Hoteli, Chakula, Huduma)

### Igbo
- **Source**: NaijaSenti (predecessor to AfriSenti) on HuggingFace
- ~30K tweets with sentiment labels (6.68MB)
- Market-heavy sentiment; filter for: ego (money), ahja (market), izu (buy)

---

## 8. Related Work

- **Raidar**: LLM rewriting for detection (equivariance transform)
- **DeTeCtive**: Contrastive learning with independent LLMs as authors
- **"Combat AI with AI"**: Generate AI reviews by prompting with Yelp reviews; human accuracy ~57%
- Fake reviews in Roman Urdu, Korean deception detection
- Gen-Review dataset (AI-generated peer reviews)
- Code-switching curriculum learning for multilingual transfer
- Multilingual tokenizer design impact on generation quality
- Hybrid feature extraction: TF-IDF x FastText for Nepali COVID-19 tweet classification

---

## 9. Infrastructure & Paths

| Resource | Path |
|----------|------|
| HPC | WAVE cluster at SCU |
| Qwen3 checkpoint | `/WAVE/datasets/oignat_lab/QWEN3` |
| Llama checkpoint | `/WAVE/datasets/oignat_lab/Meta-Llama-3.1-8B-Instruct` |
| Working dirs | `/WAVE/projects/oignat_lab/` |
| Nepali fewshot pool | `languages/nepali/datasets/yt_nepali_movie_reviews/splits/train.csv` |
| Hausa results | `/WAVE/projects/oignat_lab/Jay/LOW_RESOURCE_DECEPTION/HAUSA/RESULTS/` |

---

## 10. Next Steps

- Human evaluation with native speakers (SCU + Prolific)
- Back-translation evaluation for LLMs
- Use instruction-tuned models (GPT/Qwen/Llama) instead of mT5 for rewriting
- Cross-generator evaluation (train on one LLM's output, test on another's)
- RoBERTa_Nepali_125M for Nepali-specific detection
- Expand Swahili/Igbo experiments with same pipeline
- FS8 experiments for all languages
- Design self-evaluation methodology

