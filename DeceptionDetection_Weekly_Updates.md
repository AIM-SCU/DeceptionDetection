# Deception Detection Weekly Updates

---

## Meeting Updates 01/21

### Deception Detection Updates: 1/21

- Related Works
- Qwen3 Experiments
- Llama 3.1 Experiments
- Next Week

---

### Related Work (Summary)

**Evaluation Methods:**
- Raidar (LLM rewriting)
- DeTeCtive (Contrastive Learning)
  - Independent LLMs as authors

**Generation:**
- Combat AI With AI
  - Generate AI reviews by prompting with Yelp reviews
  - Human accuracy (~57%)

---

### Qwen 3-14B

Generated 1,000 English reviews

**Empirical Observations:**
- Longer generated reviews
- Less variability, essay like
- Repeated phrasing
- Human error
  - Lowercase "i" mistakes: real has them; generated has zero

**Data analysis:**
- Mean words: real 48.9 vs generated 83.1
- Real POS downside contains content: 59.6%
  - Generated POS downside contains content: 86.0%
- POS upside mean words: real 24.4 vs generated 65.6
- Mentioning city name: real: 7.7%, generated: 54.1%

---

### Llama 3.1-8B-Instruct

Generated 1,000 English reviews

**Empirical Observations:**
- Longer generated reviews
- Easier to read than Qwen
- Less repetition

**Data analysis:**
- Mean words: real 48.9 vs generated 66.27
- POS downside blank: real 41.2% vs Llama 15.6%
- NEG downside blank: real 2.4% vs Llama 0%
- Mentioning city name: real: 7.7%, generated: 14.0%

---

### Next Week

- More LLM as a Judge
  - Multiple LLMs/ensemble method
- Prompt engineering
- Spanish LLMs
- Human evaluation

---

### Jay - Updates 01/21/2026

**Related Works:**

- [Genuine or Fake? Explaining Consumers' Perception and Detection of AI-Generated Fake Reviews](https://core.ac.uk/reader/636615326)
  - Both investigate AI-generated text and human interaction with it, focusing on how humans perceive, evaluate, and struggle to distinguish AI-generated content from human-generated content. Both acknowledge the growing impact of LLMs (e.g., ChatGPT) on real-world decision-making and incorporate human-centered evaluation rather than relying solely on automated metrics.

- [Identification of Real and Fake Reviews Written in Roman Urdu](https://core.ac.uk/reader/595724514)
  - Both study AI-generated or deceptive textual content and aim to improve trust in online information systems. Both recognize the growing role of automation and machine learning in handling large-scale user-generated text. The work also aligns with my research in addressing non-English / low-resource language contexts, highlighting the importance of multilingual robustness.

- [Multilingual Multimodal Digital Deception Detection and Disinformation Spread across Social Platforms](https://arxiv.org/pdf/1909.05838)
  - Both address multilingual AI-generated or deceptive content and emphasize that language diversity is essential for real-world robustness. Both move beyond English-only settings.

- [Detecting Deception by Analyzing Written Statements in Korean](https://lesli-journal.library.pitt.edu/ojs/lesli/article/view/13)
  - Both analyze written language across linguistic boundaries and explicitly address cross-linguistic challenges in applying text analysis methods beyond English. Both emphasize that linguistic structure and language-specific properties critically affect model or rule effectiveness.

Experimenting with Qwen3 (Alibaba/SAMSUNG) model

---

### Jay - Next Week (01/21)

- Experiment with other LLMs
  - EXAONE, HyperCLOVAX (Naver AI)
- Relative researches

---

## Meeting Updates 01/28

### Jay - Updates 01/28/2026

Realized there are a lot of typos from generation. Tried to find the way to improve typo:

**Related Works:**

- [Gen-Review: A Large-scale Dataset of AI-Generated (and Human-written) Peer Reviews](https://www.alphaxiv.org/abs/2510.21192)
  - Both are dataset-driven efforts designed to enable systematic study of AI-generated reviews versus human-written ones. Both datasets are structured to support downstream analysis of bias, detectability, and quality differences between AI and human text.

- [Code-Switching Curriculum Learning for Multilingual Transfer in LLMs](https://aclanthology.org/2025.findings-acl.407.pdf)
  - Highly relevant to improving broken Korean generation; focuses on improving multilingual transfer into Korean using curriculum learning.

- [The Art of Breaking Words: Rethinking Multilingual Tokenizer Design](https://arxiv.org/pdf/2508.06533)
  - Directly relevant to gibberish multilingual outputs; studies tokenizer fragmentation and efficiency across languages.

**"Balanced creativity" settings (for more fluent/varied text):**
- TEMPERATURE = 0.6
- TOP_P = 0.9
- MAX_NEW_TOKENS = 1024–2048

---

**Likely root causes (diagnosis checklist):**
- Tokenizer/model mismatch: wrong tokenizer files or incompatible vocab merges; can yield strange syllable sequences.
- Poor Korean subword coverage: tokenizer fragments Korean heavily → higher token-to-word ratio → weaker conditioning and more noise.
- Decoding instability: high temperature/top-p, low repetition penalties, or small context can cause drift into nonsense.
- Language transfer gap: base model may be English/Chinese-heavy; Korean competence may be weak without adaptation.
- Data / pre-processing issues: Unicode normalization, invisible characters, or corrupted training/inference text.

**High-impact mitigations (without retraining):**
- Verify tokenizer pairing: ensure the exact tokenizer released for the model checkpoint is used (same vocab/merges/sentence piece model).
- Unicode normalization: normalize inputs/outputs (e.g., NFC) and remove control characters before prompting and after decoding.
- Conservative decoding baseline: compare greedy or low-temperature (e.g., 0–0.3) vs sampling; add repetition penalty and max_new_tokens bounds.
- Language constraints: add a system/prompt constraint ("Respond in natural Korean"), and optionally post-filter with language ID + retry.
- Log tokenization stats: track token-to-word ratio for Korean prompts/outputs to identify fragmentation and compare tokenizers.

---

**Korean LLM Results:**

- Qwen3 - Samsung Research LLM model (Alibaba LLM but Samsung also used)
- EXAONE - LG LLM model
- Naver AI - Naver (Korean Google) LLM model

---

### Jay - Next Week (01/28)

- Continue to work on experiment but start small
  - QWEN, NAVER, LG
- Experiment with other LLMs
  - ChatGPT, Gemini, Llama
- Relative researches

---

### Qwen 3 (Prompt Engineering)

**Goal:** Build a repeatable pipeline to generate English hotel reviews with Qwen then evaluate whether changes to prompts/configs make the outputs more like real reviews.

**Setup:**
- Split real_English.csv into 80/20 for generation and evaluation
  - real_English_fewshot.csv: 800 (400 POS, 400 NEG)
  - real_English_benchmark.csv: 200 (100 POS, 100 NEG)
- Bench targets:
  - Targets: 200, Unique hotels: 100, Unique cities: 10
  - Sentiment: POS 100 / NEG 100
  - For each target, generate k samples for the same (Hotel, City, Sentiment)

**Evaluation:**
- Create evaluation dataset with 200 real / 200 generated reviews
- Train TF-IDF + Logistic Regression Classifier under:
  - Default_80_20, Fewshot_20_per_class

**Key Metrics:**
- Down_empty_diff (Real reviews sometimes have no downside)
- distinct2
- det80_acc, det80_f1
- few20_acc, few20_f1

---

**Prompt 0 (Baseline):**
- Intuition: Original prompt had "Reviews you write are always in consistent styles, tone, and sentence structures."
- Results:
  - down_empty_diff: 0.282
  - distinct2: 0.172
- Issue:
  - Downside empty rate was ~0.50
  - Real benchmark downside-empty was ~0.215
  - So downside_empty_rate_diff was 0.282 (large mismatch)

**Prompt 1/2:**
- Intuition: improve prompt constraints around downsides and style
- Results:
  - down_empty_diff improved to 0.215, but for the wrong reason:
    - generated downside-empty rate became 0.0
    - so abs diff = |0.0 - 0.215| = 0.215
  - C1 diversity dropped hard (distinct2 0.141) → too templated
  - C2 recovered diversity (distinct2 0.167)
- Interpretation: prompt changes increased "always include a downside"

**Prompt 3:**
- Intuition: fix sentiment-aware policy + few-shot conditioning
- Changes:
  - Empty downsides allowed only for POS (never for NEG)
  - When "empty downside", force at least one few-shot example that has Downside_Review=" "
- Result:
  - down_empty_diff dropped: 0.018
  - distinct2 recovered to 0.172

---

### LLM as Judge (Llama + Qwen)

- Created single judge scripts for both Llama and Qwen
  - Outputs human_likeness, ai_probability, confidence, rationale
- Created pairwise judge for Llama
  - Uses two passes: pass1 A is REAL, B is GEN; pass2 A is GEN, B is REAL
  - pass1 and pass2 winners and probabilities
  - p_gen_more_human (combined probability derived from both passes)

---

### LLM as Judge (Raidar)

**Goal:** Implement Raidar methodology

- LLM-generated text often shows distinctive behavior under paraphrase / rewrite
- Generate rewrites and then compute similarity between original and rewrite:
  - Levenshtein normalized distance
  - Jaccard similarity/word overlap
  - length ratio
- Do this with multiple rewriters and ensemble them:
  - Qwen rewrite
  - Llama rewrite
  - ensemble summary (mean/min/max)
  - disagreement between rewriters

---

### LLM as Judge (Evaluation)

- Create evaluation dataset
  - combine generated CSV + real CSV for labeled dataset (is_generated = 1 or 0)
  - 400 rows total (200 gen / 200 real)
- LLM as a Judge (No raidar):
  - Key failure: generated review that the rubric judge labeled ai_probability = 0.0
  - ai_probability was poorly calibrated for human text
  - ROC AUC ~0.475 using the judge's ai_probability
  - Flags short messy real reviews as "AI" but long coherent generated reviews "human"

---

### LLM as Judge (Combined)

- Combine Raidar and LLM as Judge
  - join judged + rewrite files
  - train Logistic Regression detector
  - Compare: judge-only, rewrite-only, combined
- Results:
  - Judge-only: ROC AUC: 0.6408, ACC: 0.6417
    - High recall, many false positives
  - Rewrite-only: ROC AUC: 0.8953, ACC: 0.8333
    - Strong detector
  - Combined: ROC AUC: 0.9136, ACC: 0.8500
    - Best overall

---

### Next Week

- Nepali | Swahili/Hausa | Igbo
- Real Reviews
- LLM as a Judge

---

## Meeting Updates 02/04

### Jay - Updates 02/04/2026

**Research:** How do AI-generated Korean hotel reviews differ from human-written reviews?

Specifically:
1. How well do AI-generated reviews preserve sentiment polarity (POS/NEG)?
2. Can we automatically distinguish HUMAN vs AI Reviews?
3. How does sentiment-based filtering affect classification performance and data quality?

**Core Idea:**
- AI Review generation → Sentiment preservation validation → HUMAN VS AI classification
- All stages are controlled under the same experimental conditions and the same model architecture (TF-IDF + Logistic Regression)

**End-to-End Experimental Pipeline:**
1. Collect real Korean hotel reviews (Human) → will be replaced with Swahili/Hausa/Igbo future
2. Generate Korean hotel reviews using LLMs (AI, with controlled POS/NEG sentiment)
   - Ex: Language, City Name, Hotel Name, Review_Text, Sentiment
3. Combined two files (HUMAN and AI)
4. Estimate sentiment confidence using a sentiment classifier
5. Classify HUMAN vs AI (TF-IDF + Logistic Regression)
6. Analyze Accuracy / Macro-F1 / Confusion Matrix

---

**Korean LLM Results:**

- Jay - QWEN: Sentiment Classifier & Deception Classifier
- Jay - NAVER: Sentiment Classifier & Deception Classifier
- Jay - LG: Sentiment Classifier & Deception Classifier
- Jay - Kakao: Sentiment Classifier & Deception Classifier

---

### Jay - Review of Results

**Sentiment Classifier (Step 3):**
- 86.5% accuracy - Good but not perfect:
  - NEG: 86.1% precision, 87% recall
  - POS: 86.9% precision, 86% recall
  - Only 27 errors out of 200 test samples
  - This is realistic and usable

**Deception Classifier (Step 4):**
- 100% accuracy - This is suspicious and likely inflated due to:
  1. Severe class imbalance post-filter:
     - HUMAN: 73/500 kept (14.6%) ← Most filtered out
     - AI: 494/500 kept (98.8%) ← Almost all kept
  2. Why HUMAN filtered out?
     - Sentiment model has lower confidence on HUMAN (mean=0.625)
     - AI has higher confidence (mean=0.845)
     - At 0.70 threshold, only 73 HUMAN survive vs 494 AI
  3. Test split is still imbalanced:
     - HUMAN: 15 samples
     - AI: 99 samples
     - 6.6:1 ratio makes perfect accuracy easy

---

### Jay - Next Week (02/04)

- Experiment with other LLMs (ChatGPT, Gemini, Llama)
- Going to grab random data (POS/NEG and HUMAN/AI)
- Relative researches
- Recommendations: Lower confidence threshold

---

### Jeromy - Nepali

**Datasets:**
- Nepali Movie Reviews (HF) (602 reviews, 117KB)
  - Collected manually from YouTube comments written by users under full Nepalese movies on YouTube.
  - Labeled dataset for sentiment analysis (0 neg; 1 pos)
- NepaliDevanagariSentimentAnalysis (HF) (92.6k rows, 20.6 MB)
  - Labeled dataset for sentiment analysis (0 neg, 1 neutral, 2 pos)
  - Unsure of where the data is coming from
- Nepali Romanized Restaurant Reviews (607 reviews, 71.4KB)
  - Romanized Nepali
  - Occasional English reviews
- Nepali Datasets (Github)
  - Collection of Nepali Datasets (news, articles, songs/lyrics, sentiment analysis, classification)
  - Nepali-Text-Corpus

---

### Related Works (Nepali)

- A Hybrid Feature Extraction Method for Nepali COVID-19-Related Tweets Classification
  - Covid-19 Nepali Tweet Sentiment Analysis
  - Hybrid Feature Extraction: TF-IDF + Word Embedding (FastText)
  - Logistic Regression, Random Forest, Naive Bayes, KNN, Decision Tree, Extra Tree Classifier, AdaBoost, Multilayer Perceptron-Neural network MLP-NN, and Support Vector Machine

---

### Nepali Generation (Qwen3)

**English Prompt → Nepali Output:**
- ChatGPT 5.2 output: "The cleanliness is excellent, the bed is comfortable, and check-in is easy. The sleeping room is quiet and nice. The food is 'some cook' (nonsense)."

**Pros:**
- More specific hotel details appear more often
- Score diversity is slightly better

**Cons:**
- Significantly more Hindi grammar/vocab
- More English loanwords ("ब्रेकफास्ट", "चेक-इन", "स्टाफ तेज")
- More awkward phrasing

**Nepali Prompt:**
- English prompts translated into Nepali
- Somewhat awkward phrasing
- Still has Hindi words, but less than EN prompt

---

### Nepali Generation (Llama)

**Nepali Prompt:**
- Nepali not officially supported by Llama
- Same prompts as Qwen3 but worse results
- Lots of repetition
- Reviews it did generate sounded more human

---

### Evaluation Metrics/Methods

**Original Paper:**
- Token counts, TF-IDF, Analytic Writing, Descriptiveness, and Readability scores
- Classifiers: Naive Bayes, Random Forest, XLM-RoBERTa, RoBERTa_Nepali_125M

**LLM as a Judge:**
- Fluency/grammar, Naturalness/Human-like, Descriptiveness, Coherence & structure, Sentiment/score
- Pairwise Ranking (Real vs Generated)
- Multiple models (ensemble method)

**Raidar:**
- LLM rewriting, Equivariance Transform
  - Bag of Words, Levenshtein Score
- Maybe combine LLM as a Judge and Raidar?
- Hybrid Feature Extractor: TF-IDF × FastText

---

### Next Week

- Nepali | Swahili/Hausa | Igbo
- Send Aman Nepali Scripts
- Nepali speakers/students
- Back Translation for LLMs
- Check for Nepalese speakers - SCU and Prolific

---

### Jay - Low Resources Robustness Pipeline

1. Dataset inspection → analyze distribution (POS/NEG)
2. Train a classifier → Need to have baseline to compare f(x) = f(T(x))
   - f(x) = classifier
   - T(x) = paraphrase transformation
3. Paraphrase → original text to rewritten text
4. Robustness test → Original vs rewritten = accuracy drop?

---

### Jay - Hausa Dataset

**HausaMovieReview:**
- Dataset: HausaMovieReview
- Source: 5,000+ real comments from YouTube on "Kannywood" movies (specifically the Labarina series)
- Why it's good to use: it's people explicitly reviewing movies ("The actor was bad," "The story is boring")
- Language: Hausa
- Format: Episodic radio drama
- Audience: East Africa (Kenya, Tanzania, Uganda)
- Content: Everyday life stories (relationships, family, money, health, ethics, trust)
- Data contains Neutral but dropped them to make it simple

References:
- https://www.researchgate.net/publication/395724610_HausaMovieReview_A_Benchmark_Dataset_for_Sentiment_Analysis_in_Low-Resource_African_Language
- https://github.com/AsiyaZanga/HausaMovieReview

---

**Model: Google/mt5-base**
- These are not Hausa, not paraphrases, and often not even related to the original meaning
- mT5-base, with our current prompting/generation settings, is failing at Hausa paraphrasing and producing off-task outputs

**After updating Step 3 properly:**
- Deterministic generation: do_sample = False, num_beams = 4
- Hausa-only hard constraint: prompt is written in Hausa / no English
- Quality gate with retry: if output is not Hausa → retry once; if still bad → keep original text (no paraphrase) and mark it
- No more English paraphrased
- Accuracy went up little bit but still not efficient
- Issue (root cause): mT5-base is not trained to follow instructions like "paraphrase this while preserving sentiment"
- For next experiment: use a model that is actually trained for instruction / rewriting (GPT/QWEN/Llama…)

---

### Jay - Low Resources AI-Detector Pipeline

- Step 0 → Build dataset
- Step 1 → Generate AI texts
- Step 2 → Rewrite all texts
- Step 3 → Extract rewrite features
- Step 4 → Evaluate detector (group-safe + cross-generator)

**Google mT5 - AI Detector (HAUSA prompt and ENGLISH prompt)**

**QWEN - AI Detector (HAUSA prompt and ENGLISH prompt)**

---

### Jay - Swahili Dataset

- Extract reviews from the Twitter (X)/Web datasets
- Source: michsethowusu/swahili-sentiments-corpus (The massive 1.5M dataset & 72.3 MB)
- Action: must run the "Mining Script" to find the ~5,000 rows that contain words like Hoteli, Chakula, Huduma (Hotel, Food, Service)
- Dataset Statistics:
  - Total samples: 1,500,000
  - Positive sentiment: 808,179 (53.9%)
  - Negative sentiment: 691,821 (46.1%)
- https://huggingface.co/datasets/michsethowusu/swahili-sentiments-corpus

---

### Jay - Igbo Dataset

- Source: NaijaSenti (The predecessor to AfriSenti) - 6.68 MB
- There is a lot of Market Sentiment - "People complaining about prices, traders and banks."
- Action: Download NaijaSenti, filter for keywords like ego (money), ahja (market), izu (buy)
- Dataset Statistics: ~30K tweets with sentiment labels
- https://huggingface.co/datasets/HausaNLP/NaijaSenti-Twitter
- https://aclanthology.org/2022.lrec-1.63.pdf

---

### Jay - Next Week

From our experiments with two models, we observed that prompts written in Hausa were more effective than those written in English. However, prior work ([NAACL 2025](https://aclanthology.org/2025.naacl-short.55.pdf)) reports that LLaMA models tend to perform better with English prompts, likely because they are predominantly trained on English data.

Therefore, our next set of experiments will evaluate LLaMA and additional models using prompts in Swahili and Igbo to further investigate the impact of prompt language across different low-resource settings.

---

### Jeromy Updates 2/11

- Updated Experiments and Evaluations Tab
  - Evaluation Metrics can be put in the Evaluations tab with a corresponding experiment number to keep track
- Setup Github to share scripts/prompts with Aman
  - Need Github user
- Nepali Movie Review Generation

---

### Nepali Movie Review Generation

**Dataset:** Nepali Movie Reviews (HF) (602 reviews, 117KB)
- Preprocessed by removing duplicates and reviews with Latin letters/numbers
- Clean dataset: 553 reviews; 343 POS, 210 NEG
- Split into train/test for evaluation later

**Generation:**
- Used both Qwen3 and Llama3.1 × 2 prompting methods (zero shot and few shot)
  - Qwen3_zs_nepali_v1, qwen3_fs5_nepali_v1, llama31_zs_nepali_v1, llama31_fs5_nepali_v1
  - Fs5 = few shot with 5 examples
- Issue: llama31_zs_nepali_v1 had fewer usable rows due to strict JSON/formatting failures
- Common usable across all 4 runs = 99 target_ids

---

### Nepali - Distribution Evaluation

- Real dataset distribution metrics: wc_mean ≈ 13.93, sc_mean ≈ 1.315, hindiish_row_rate ≈ 0.162, hindiish_token_fraction ≈ 0.0149
- Closest length match: llama31_fs5_nepali_v1 (wc_mean ~13.18, sc_mean ~1.38)
- Longest: qwen3_zs_nepali_v1 and llama31_zs_nepali_v1 (wc_mean ~28+)
- Most Hindi-ish drift: qwen3_zs_nepali_v1 (hindiish_row_rate ~0.394)
- Duplication found: llama31_zs_nepali_v1 (dup_exact_rate ~0.242)
- ZS outputs are much longer and more multi-sentence than real
- Few shot shows improvement on matching sentence structure
- row_rate = how many reviews have Hindi-ish signal
- Token_fraction = hindi-ish tokens/all tokens

---

### Nepali - LLM Judge Evaluation

**Single-review judge (classify one review as AI vs HUMAN):**
- qwen3_fs5_nepali_v1: ~9% judged AI, qwen3_zs_nepali_v1: ~35% judged AI
- llama31_zs_nepali_v1: ~54% judged AI, llama31_fs5_nepali_v1: ~57% judged AI
- Qwen few-shot looks most human-like, and Llama runs look more AI-like

**Pairwise Judge (A,B):**
- Forces the model to compare reviews side-by-side not just what it's trained on
- Llama31 FS5 looks most "correctly separated" by the judge
  - more_human_A_rate = 0.737 (REAL wins most)
- Qwen runs: judge frequently prefers GEN over REAL
  - Qwen FS5: more_human_B_rate = 0.758, B_minus_A = -0.069
  - Qwen ZS: more_human_B_rate = 0.778, B_minus_A = -0.106
  - Most likely due to using same model for generation

---

### Nepali - Detector Evaluation

**TF/IDF + LR (small test set):**
- qwen3_zs_nepali_v1 AUC=1.0 / acc=1.0 means the detector found strong character-level signal separating that generator's text from real text
- llama31_fs5_nepali_v1 is weaker (AUC ~0.935, acc 0.725), meaning generated text is harder for the detector to separate from real

---

### Jeromy - Next Week

- Run same pipeline for different prompts/experiments
  - English prompt to nepali output
  - Prompt to match youtube sentence structure
  - Backtranslation (asking LLM to translate)
- Better detection evaluation (Nepali specific Roberta, Hybrid Feature Extraction)
- Find Nepali speakers

---

### Jay - Hausa Dataset (Generation & Evaluation)

**Generate and evaluate Hausa Movie Reviews using LLMs (Qwen3) and Llama:**

Compare:
- Zero-shot (ZS) generation
- Few-shot (FS5) generation
- Human-likeness and AI detectability
- Distribution similarity to real datasets
- Pipeline reliability

**Hausa review generation Using Qwen3 + Llama:**
- Language-constrained prompts (Hausa only)
- Structure JSON output format
- Sentiment control (POS/NEG)
- Retry Mechanism for invalid outputs
- Language validation (Hausa filter)

**Zero-shot setup:**
- No training examples
- prompt-only generation

**Few-shot setup (FS5):**
- Uses 5 examples from training dataset
- Examples matched by sentiment
- Randomized example selection with seed
- Score range constraints applied

**Dataset usage:**
- train.csv → few-shot example pool
- targets.csv → generation targets
- Removed Neutral reviews
- Binary sentiment dataset prepared

---

### Jay - Hausa Evaluation Pipeline

**Single judge evaluation:**
- AI probability
- Confidence
- Human vs AI classification

**Pairwise judge evaluation:**
- ZS vs FS5 outputs
- Which looks more human
- Human-likeness preference rate

**Few-shot reduces AI signals but not fully:**
- FS5 AI probability ~0.686
- ZS AI probability ~0.898

---

### Jay - Hausa Dataset: Single Evaluation Report

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|
| LLaMa3 | FS5 | 444 | 0.81 | 0.073 | 0.920 | 0.00 |
| LLaMa3 | ZS | 444 | 0.96 | 0.078 | 0.908 | 0.00 |
| Qwen3 | FS5 | 444 | 1.00 | 0.686 | 0.775 | 0.736 |
| Qwen3 | ZS | 444 | 1.00 | 0.686 | 0.830 | 1.00 |

- Qwen3 model → strong AI detection
- Llama3 model → classify mostly as human
- Few-shot (fs5) → improves performance vs zero-shot (zs)

---

### Jay - Hausa Dataset: Pairwise Evaluation Report

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 131 | 1.00 | 0.553 | 0.447 | 0.497 | 0.483 | 0.908 |
| LLaMa3 | ZS | 181 | 1.00 | 0.149 | 0.851 | 0.192 | 0.791 | 0.912 |
| Qwen3 | FS5 | 444 | 1.00 | 0.757 | 0.144 | 0.344 | 0.763 | 0.748 |
| Qwen3 | ZS | 444 | 0.998 | 0.888 | 0.109 | 0.272 | 0.845 | 0.844 |

---

### Jay - Next Week

- Need to display what was the Judge Model vs ZS/FS5 → increase the sample
- Use English prompt on Llama and see the difference
- Separate Groups by What model to generate, what model to judge, …
- need to put experiment setup + task + explanation
- .csv file (to display what we used for the sample 5-8)
- design self eval

---

### Jeromy Updates 2/11

- Creating shared generation and evaluation pipeline
- Reached out to find native speakers for human evaluation
- Nepali Movie Review Generation — Better Nepali Prompt

---

### Nepali Movie Review Generation - Distribution Evaluation

| Metric | delta_wc_mean_vs_real | delta_sc_mean_vs_real | delta_hindiish_row_rate_vs_real | dup_exact_rate |
|--------|----------------------|----------------------|-------------------------------|---------------|
| Qwen3_zs v1 | +14.883 | +2.054 | +0.216 | 0.009 |
| Qwen3_zs v2 | +1.937 | +0.964 | +0.045 | 0.000 |
| Qwen3_fs v1 | +5.171 | +0.766 | +0.117 | 0.000 |
| Qwen3_fs v2 | -0.459 | +0.153 | +0.045 | 0.000 |
| Llama31_zs v1 | +20.874 | +3.000 | -0.099 | 0.027 |
| Llama31_zs v2 | +3.766 | +0.505 | -0.018 | 0.432 |
| Llama31_fs v1 | +1.135 | +0.126 | -0.027 | 0.000 |
| Llama31_fs v2 | -2.135 | -0.153 | -0.018 | 0.000 |

---

### Nepali - LLM Judge Evaluation (Judge: Qwen)

| Metric | ai_prob_mean | AI_rate | more_human_B_rate |
|--------|-------------|---------|------------------|
| Qwen3_zs v1 | 0.4072 | 0.3423 | 0.7928 |
| Qwen3_zs v2 | 0.2410 | 0.0811 | 0.6937 |
| Qwen3_fs v1 | 0.2356 | 0.0631 | 0.7297 |
| Qwen3_fs v2 | 0.2288 | 0.0541 | 0.6847 |
| Llama31_zs v1 | 0.3306 | 0.2342 | 0.8649 |
| Llama31_zs v2 | 0.4509 | 0.4234 | 0.3333 |
| Llama31_fs v1 | 0.5203 | 0.4955 | 0.2613 |
| Llama31_fs v2 | 0.4356 | 0.3694 | 0.1892 |

---

### Nepali - LLM Judge Evaluation (Judge: Llama)

| Metric | ai_prob_mean | AI_rate | more_human_B_rate |
|--------|-------------|---------|------------------|
| Qwen3_zs v1 | 0.2358 | 0.0000 | 0.8468 |
| Qwen3_zs v2 | 0.0959 | 0.0721 | 0.7297 |
| Qwen3_fs v1 | 0.1608 | 0.0000 | 0.7477 |
| Qwen3_fs v2 | 0.1275 | 0.1261 | 0.6847 |
| Llama31_zs v1 | 0.2493 | 0.0000 | 0.9279 |
| Llama31_zs v2 | 0.1108 | 0.0991 | 0.5946 |
| Llama31_fs v1 | 0.0568 | 0.0000 | 0.5496 |
| Llama31_fs v2 | 0.0604 | 0.0541 | 0.4685 |

---

### Nepali - Detector Evaluation

| Metric | roc_auc | acc | f1 | Precision | Recall |
|--------|---------|-----|-----|-----------|--------|
| Qwen3_zs v1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Qwen3_zs v2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Qwen3_fs v1 | 1.000 | 0.978 | 0.978 | 1.000 | 0.956 |
| Qwen3_fs v2 | 0.989 | 0.870 | 0.850 | 1.000 | 0.739 |
| Llama31_zs v1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Llama31_zs v2 | 1.000 | 0.870 | 0.850 | 1.000 | 0.739 |
| Llama31_fs v1 | 0.989 | 0.717 | 0.606 | 1.000 | 0.435 |
| Llama31_fs v2 | 0.885 | 0.739 | 0.647 | 1.000 | 0.478 |

---

### Nepali Movie Review Generation - English Prompt Distribution

| Metric | delta_wc_mean_vs_real | delta_sc_mean_vs_real | delta_hindiish_row_rate_vs_real | dup_exact_rate |
|--------|----------------------|----------------------|-------------------------------|---------------|
| Qwen3_zs v2 | +1.937 | +0.964 | +0.045 | 0.000 |
| Qwen3_zs (EN) | +1.667 | +0.793 | +0.261 | 0.000 |
| Qwen3_fs v2 | -0.459 | +0.153 | +0.045 | 0.000 |
| Qwen3_fs (EN) | -1.495 | +0.009 | +0.072 | 0.000 |
| Llama31_zs v2 | +3.766 | +0.505 | -0.018 | 0.432 |
| Llama31_zs (EN) | +0.829 | -0.036 | -0.009 | 0.126 |
| Llama31_fs v2 | -2.135 | -0.153 | -0.018 | 0.000 |
| Llama31_fs (EN) | +0.189 | 0.045 | -0.027 | 0.000 |

---

### Jay - Last Week

- Need to display what was the Judge Model vs ZS/FS5 → increase the sample
- Use English prompt on Llama and see the different
- Separate Groups by What model to generate, what model to judge, …
- FS5 to FS8

---

### Judged by Qwen3: Evaluation Report - Hausa Prompt

**Single Evaluation:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | 444 | 1.00 | 0.290 | 0.790 | 0.176 | 0.824 |
| LLaMa3 | ZS | 444 | 1.00 | 0.332 | 0.797 | 0.255 | 0.745 |
| Qwen3 | FS5 | 444 | 1.00 | 0.610 | 0.773 | 0.626 | 0.374 |
| Qwen3 | ZS | 444 | 1.00 | 0.886 | 0.810 | 1.000 | 0.00 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 313 | 1.00 | 0.744 | 0.214 | 0.370 | 0.707 | 0.713 |
| LLaMa3 | ZS | 181 | 1.00 | 0.464 | 0.519 | 0.553 | 0.599 | 0.762 |
| Qwen3 | FS5 | 444 | 1.00 | 0.809 | 0.153 | 0.317 | 0.740 | 0.730 |
| Qwen3 | ZS | 444 | 1.00 | 0.878 | 0.122 | 0.277 | 0.815 | 0.796 |

---

### Judged by Llama3: Evaluation Report - Hausa Prompt

**Single Evaluation:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | 444 | 0.81 | 0.073 | 0.920 | 0.000 | 1.00 |
| LLaMa3 | ZS | 444 | 0.96 | 0.079 | 0.908 | 0.000 | 1.00 |
| Qwen3 | FS5 | 444 | 0.87 | 0.178 | 0.880 | 0.025 | 0.974 |
| Qwen3 | ZS | 444 | 0.99 | 0.293 | 0.844 | 0.177 | 0.823 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 313 | 1.00 | 0.556 | 0.444 | 0.500 | 0.481 | 0.910 |
| LLaMa3 | ZS | 181 | 1.00 | 0.149 | 0.851 | 0.192 | 0.790 | 0.912 |
| Qwen3 | FS5 | 444 | 1.00 | 0.543 | 0.457 | 0.493 | 0.485 | 0.912 |
| Qwen3 | ZS | 444 | 1.00 | 0.532 | 0.468 | 0.493 | 0.490 | 0.910 |

---

### QWEN3 VS Llama3 - Single Judge with Hausa Prompt

| Model | Setting | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | +0.19 | +0.217 | -0.130 | +0.176 | -0.176 |
| LLaMa3 | ZS | +0.04 | +0.253 | -0.111 | +0.255 | -0.255 |
| Qwen3 | FS5 | +0.13 | +0.432 | -0.107 | +0.601 | -0.600 |
| Qwen3 | ZS | +0.01 | +0.593 | -0.034 | +0.823 | -0.823 |

Highlight: For the Qwen3 ZS setting, the AI Rate jumped by 82.3%, meaning the Qwen3 Judge flagged almost everything as AI (whereas LLaMa3 flagged nearly nothing).

---

### QWEN3 VS Llama3 - Pairwise Judge with Hausa Prompt

| Model | Setting | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 0.0 | +0.188 | -0.230 | -0.130 | +0.226 | -0.197 |
| LLaMa3 | ZS | 0.0 | +0.315 | -0.332 | +0.361 | -0.191 | -0.150 |
| Qwen3 | FS5 | 0.0 | +0.266 | -0.304 | -0.176 | +0.255 | -0.182 |
| Qwen3 | ZS | 0.0 | +0.346 | -0.346 | -0.216 | +0.325 | -0.114 |

Highlight: The Qwen3 Judge was consistently less confident (Confidence dropped by ~0.11 to 0.20) but shifted the preference significantly toward option A.

---

### QWEN3 VS Llama3 - Single Judge with English Prompt

| Model | Setting | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | +0.151 | +0.309 | -0.122 | +0.315 | -0.315 |
| LLaMa3 | ZS | +0.020 | +0.382 | -0.114 | +0.507 | -0.507 |
| Qwen3 | FS5 | +0.079 | +0.536 | -0.077 | +0.695 | -0.695 |
| Qwen3 | ZS | +0.050 | +0.093 | -0.084 | +0.104 | -0.104 |

Highlight: The Qwen3 Judge was extremely harsh on Qwen3 FS5 (AI Rate increased by nearly 70%), but surprisingly lenient on Qwen3 ZS (AI Rate only increased by ~10%).

---

### QWEN3 VS Llama3 - Pairwise Judge with English Prompt

| Model | Setting | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean |
|-------|---------|---------|------------------|------------------|---------------|---------------|
| LLaMa3 | FS5 | 0.0 | +0.191 | -0.236 | -0.127 | +0.224 |
| LLaMa3 | ZS | 0.0 | +0.315 | -0.332 | +0.361 | -0.191 |
| Qwen3 | FS5 | 0.0 | +0.266 | -0.300 | -0.176 | +0.256 |
| Qwen3 | ZS | 0.0 | +0.342 | -0.345 | -0.221 | +0.331 |

Highlight: Across all models and settings, the Qwen3 Judge shifted the "More Human" vote toward option A by roughly 19% to 34%.

---

### Llama3 English VS Llama3 Hausa

| Model | Setting | OK Rate | AI Probability Mean | Confidence Mean | AI Rate (Detection) |
|-------|---------|---------|-------------------|----------------|-------------------|
| LLaMa3 | FS5 | +0.039 | +0.007 | -0.029 | 0.000 |
| LLaMa3 | ZS | +0.020 | +0.029 | -0.032 | 0.000 |
| Qwen3 | FS5 | +0.051 | +0.046 | -0.012 | +0.107 |
| Qwen3 | ZS | -0.040 | +0.003 | +0.009 | +0.034 |

(+ = metric is higher for English, - = metric is higher for Hausa)

---

### Qwen3 English VS Qwen3 Hausa

| Model | Setting | OK Rate | AI Probability Mean | Confidence Mean | AI Rate (Detection) |
|-------|---------|---------|-------------------|----------------|-------------------|
| LLaMa3 | FS5 | 0.0 | +0.099 | -0.021 | +0.139 |
| LLaMa3 | ZS | 0.0 | +0.158 | -0.035 | +0.252 |
| Qwen3 | FS5 | 0.0 | +0.150 | +0.018 | +0.201 |
| Qwen3 | ZS | 0.0 | -0.497 | -0.041 | -0.685 |

(+ = metric is higher for English, - = metric is higher for Hausa)

---

### Judge: LLaMa3 (FS8 English vs. FS8 Hausa)

| Model | Setting | OK Rate | AI Rate (Detection) | Confidence Mean |
|-------|---------|---------|-------------------|----------------|
| LLaMa3 | FS8 | 0.000 | -0.006 | -0.026 |
| Qwen3 | FS8 | +0.069 | +0.132 | -0.009 |

Key Insight: The judge's perception of its own model (LLaMa3) is almost identical across languages (0% detection). But for the competitor model (Qwen3), the judge reacts on the English text, flagging it much more often.

---

### Judge: Qwen3 (FS8 English vs. FS8 Hausa)

| Model | Setting | OK Rate | AI Rate (Detection) | Confidence Mean |
|-------|---------|---------|-------------------|----------------|
| LLaMa3 | FS8 | 0.000 | +0.111 | -0.020 |
| Qwen3 | FS8 | 0.000 | +0.187 | +0.019 |

Key Insight: Hausa: The judge was more likely to think the text was Human (lower AI Rate). English: The judge became suspicious, increasing AI detection by 11% for LLaMa3 and nearly 19% for Qwen3.

---

### Judge: LLaMa3 (FS8 vs. FS5)

| Language | Model | OK Rate | AI Rate (Detection) | Confidence |
|----------|-------|---------|-------------------|------------|
| English | LLaMa3 | -0.076 | 0.000 | +0.006 |
| English | Qwen3 | -0.025 | +0.016 | +0.006 |

When LLaMa3 is the judge, moving from 5 examples (FS5) to 8 examples (FS8) generally hurt performance (lower OK Rate).
- English: The "OK Rate" dropped noticeably for LLaMa3's own output (-7.6%) and slightly for Qwen3 (-2.5%). AI detection rates remained largely unchanged.
- Hausa: Performance dropped across the board (-3.7% for LLaMa3, -4.3% for Qwen3). Interestingly, the judge became slightly more suspicious of LLaMa3 (AI Rate +0.6%) but less suspicious of Qwen3 (AI Rate -0.9%).

---

### Judge: Qwen3 (FS8 vs. FS5)

| Language | Model | OK Rate | AI Rate (Detection) | Confidence |
|----------|-------|---------|-------------------|------------|
| English | LLaMa3 | 0.000 | -0.058 | +0.005 |
| English | Qwen3 | 0.000 | -0.054 | +0.004 |

When Qwen3 is the judge, the "OK Rate" remained perfect (1.00) in all cases, so the difference is zero. However, there was a significant shift in AI Detection.
- Less Suspicious: In both English and Hausa, the Qwen3 Judge became less likely to flag content as AI when evaluating the FS8 models compared to FS5.
- English: AI Detection dropped by ~5-6%.
- Hausa: AI Detection dropped by ~3-4%.

---

### Jay - Overview

LLaMa3 is the superior model for this task. It consistently outperforms Qwen3 in "Human-ness" (ability to pass as human), especially when evaluated by the stricter judge. → It offers the strongest defense against AI detection across both languages. While the "OK Rate" is slightly lower, it is still acceptable, whereas Qwen3's inability to pass as human (sometimes hitting 0%) is a critical failure for "Human Classification" tasks.

**Which Setting? (The Trade-off)**

There is a direct trade-off between Quality and Human-Imitation.

**Option A: Use FS8 (Few-Shot 8) → Best for Avoiding Detection**
- Primary goal is to fool an AI detector or appear as human as possible, use FS8.
- Why?
  - On the "Strict Judge" (Qwen3), LLaMa3 FS8 achieved the highest "Human Rates" of any model/setting combination.
  - Hausa: 85.4% Human Rate (vs. Qwen3 FS8's 41.4%).
  - English: 74.3% Human Rate (vs. Qwen3 FS8's 22.7%).
- The Cost: The "Quality" (OK Rate) might drop slightly compared to Zero-Shot (e.g., LLaMa3 Judge rated FS8 quality ~77% vs. ZS quality ~96-98%).

**Option B: Use ZS (Zero-Shot) → Best for Content Quality**
- Primary goal is to produce high-quality, accurate text and you care less about passing strict AI detection, use ZS.
- Why?
  - The LLaMa3 Judge rated LLaMa3 ZS as having the highest quality (96% - 98% OK Rate).
  - It performs very well on "Human-ness" for the lenient judge (100%), though it struggles against the strict judge (falling to ~49-74% Human Rate).

| Feature | LLaMa3 (FS8) | LLaMa3 (ZS) | Qwen3 (Any) |
|---------|-------------|-------------|-------------|
| Passes as Human? | ⭐⭐⭐⭐⭐ (Best) | ⭐⭐⭐ (Good) | ⭐ (Poor) |
| Content Quality? | ⭐⭐⭐ (Acceptable) | ⭐⭐⭐⭐⭐ (Best) | ⭐⭐⭐⭐ (Good) |
| Stability (Eng/Hausa)? | Very Stable | Stable | Unstable |

---

### Judged by Qwen3: Evaluation Report - Hausa Prompt (Repeated with FS8)

**Single Evaluation:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | 444 | 1.00 | 0.290 | 0.790 | 0.176 | 0.824 |
| LLaMa3 | ZS | 444 | 1.00 | 0.332 | 0.797 | 0.255 | 0.745 |
| Qwen3 | FS5 | 444 | 1.00 | 0.610 | 0.773 | 0.626 | 0.374 |
| Qwen3 | ZS | 444 | 1.00 | 0.886 | 0.810 | 1.000 | 0.00 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 313 | 1.00 | 0.744 | 0.214 | 0.370 | 0.707 | 0.713 |
| LLaMa3 | ZS | 181 | 1.00 | 0.464 | 0.519 | 0.553 | 0.599 | 0.762 |
| Qwen3 | FS5 | 444 | 1.00 | 0.809 | 0.153 | 0.317 | 0.740 | 0.730 |
| Qwen3 | ZS | 444 | 1.00 | 0.878 | 0.122 | 0.277 | 0.815 | 0.796 |

---

### Judged by Llama3: Evaluation Report - Hausa Prompt (Repeated with FS8)

**Single Evaluation:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | 444 | 0.81 | 0.073 | 0.920 | 0.000 | 1.00 |
| LLaMa3 | ZS | 444 | 0.96 | 0.079 | 0.908 | 0.000 | 1.00 |
| Qwen3 | FS5 | 444 | 0.87 | 0.178 | 0.880 | 0.025 | 0.974 |
| Qwen3 | ZS | 444 | 0.99 | 0.293 | 0.844 | 0.177 | 0.823 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 313 | 1.00 | 0.556 | 0.444 | 0.500 | 0.481 | 0.910 |
| LLaMa3 | ZS | 181 | 1.00 | 0.149 | 0.851 | 0.192 | 0.790 | 0.912 |
| Qwen3 | FS5 | 444 | 1.00 | 0.543 | 0.457 | 0.493 | 0.485 | 0.912 |
| Qwen3 | ZS | 444 | 1.00 | 0.532 | 0.468 | 0.493 | 0.490 | 0.910 |

---

### Judged by Qwen3: Evaluation Report - English Prompt

**Single Evaluation:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | 444 | 1.00 | 0.389 | 0.769 | 0.315 | 0.685 |
| LLaMa3 | ZS | 444 | 1.00 | 0.490 | 0.762 | 0.507 | 0.493 |
| Qwen3 | FS5 | 444 | 1.00 | 0.760 | 0.791 | 0.827 | 0.173 |
| Qwen3 | ZS | 444 | 1.00 | 0.389 | 0.769 | 0.315 | 0.685 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 313 | 1.00 | 0.744 | 0.214 | 0.370 | 0.707 | 0.713 |
| LLaMa3 | ZS | 181 | 1.00 | 0.464 | 0.519 | 0.553 | 0.599 | 0.762 |
| Qwen3 | FS5 | 444 | 1.00 | 0.811 | 0.155 | 0.318 | 0.740 | 0.731 |
| Qwen3 | ZS | 444 | 1.00 | 0.876 | 0.121 | 0.277 | 0.815 | 0.796 |

---

### Judged by Llama3: Evaluation Report - English Prompt

**Single Evaluation:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS5 | 444 | 0.849 | 0.080 | 0.891 | 0.000 | 1.00 |
| LLaMa3 | ZS | 444 | 0.980 | 0.108 | 0.876 | 0.000 | 1.00 |
| Qwen3 | FS5 | 444 | 0.921 | 0.224 | 0.868 | 0.132 | 0.868 |
| Qwen3 | ZS | 444 | 0.950 | 0.296 | 0.853 | 0.211 | 0.789 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS5 | 313 | 1.00 | 0.553 | 0.450 | 0.497 | 0.483 | 0.910 |
| LLaMa3 | ZS | 181 | 1.00 | 0.149 | 0.851 | 0.192 | 0.790 | 0.912 |
| Qwen3 | FS5 | 444 | 1.00 | 0.545 | 0.455 | 0.494 | 0.484 | 0.912 |
| Qwen3 | ZS | 444 | 1.00 | 0.534 | 0.466 | 0.498 | 0.484 | 0.908 |

---

### Jay - Hausa Dataset: Judged by Llama (FS8)

**Single Evaluation - English Prompt:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS8 | 444 | 0.773 | 0.070 | 0.897 | 0.000 | 1.000 |
| Qwen3 | FS8 | 444 | 0.896 | 0.229 | 0.874 | 0.148 | 0.852 |

**Single Evaluation - Hausa Prompt:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS8 | 444 | 0.773 | 0.061 | 0.923 | 0.006 | 0.994 |
| Qwen3 | FS8 | 444 | 0.827 | 0.169 | 0.883 | 0.016 | 0.984 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS8 | 313 | 1.00 | 0.564 | 0.436 | 0.509 | 0.471 | 0.911 |
| Qwen3 | FS8 | 444 | 1.00 | 0.554 | 0.444 | 0.505 | 0.474 | 0.910 |

---

### Jay - Hausa Dataset: Judged by Qwen3 (FS8)

**Single Evaluation - English Prompt:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS8 | 444 | 1.00 | 0.345 | 0.774 | 0.257 | 0.743 |
| Qwen3 | FS8 | 444 | 1.00 | 0.728 | 0.795 | 0.773 | 0.227 |

**Single Evaluation - Hausa Prompt:**

| Model | Setting | Samples(n) | OK Rate | AI Probability Mean | Confidence Mean | AI Rate | Human Rate |
|-------|---------|-----------|---------|-------------------|----------------|---------|------------|
| LLaMa3 | FS8 | 444 | 1.00 | 0.262 | 0.794 | 0.146 | 0.854 |
| Qwen3 | FS8 | 444 | 1.00 | 0.578 | 0.776 | 0.586 | 0.414 |

**Pairwise Evaluation:**

| Model | Setting | Samples(n) | OK Rate | More Human A Rate | More Human B Rate | AI Prob A Mean | AI Prob B Mean | Confidence |
|-------|---------|-----------|---------|------------------|------------------|---------------|---------------|------------|
| LLaMa3 | FS8 | 313 | 1.00 | 0.771 | 0.153 | 0.339 | 0.704 | 0.691 |
| Qwen3 | FS8 | 444 | 0.998 | 0.820 | 0.151 | 0.316 | 0.738 | 0.728 |

---

### Jay - Next Week

- Significant testing
- Prepare more on presentation
- Going to work on stress-tested
  - Strategy 1: The "Code-Switching" Attack (Hausa + English)
  - Strategy 2: The "Broken Grammar/Typo" Attack
  - Strategy 3: The "Local Slang/Dialect" Attack

---

### Jeromy - LLM Judge Revision

**Previous Judge Evaluation:**
- Pairwise:
  - Compared A vs B and asked the judge "which is more human?"
  - Fixed A=real, B=generated
  - Primary metric (more_human_B_rate)
- Single:
  - Gave the judge only generated reviews and asked "AI or human?"
  - Summarized with ai_rate or ai_prob_mean only on generated
- Problems:
  - Position bias
  - No stability guarantees
  - Single judging had no baseline

**New proposed Pairwise Judge Evaluation:**
- Distribution check before judging:
  - If generation is corrupted (duplicates, leaks, formatting breaks), judge metrics aren't interpretable
- Use pairwise as primary evaluator:
  - Ranking is easier and more stable than absolute classification
  - Each generated review is compared against 3 different real reviews
  - A single real can be unusually good or unusually bad. K-matching reduces variance
- Randomized presentation + debiasing:
  - Swap A and B so it's not fixed (50/50)
  - If both orders select GEN → GEN win, both select REAL → REAL win, Otherwise → TIE (includes disagreement or mixed tie/win)
- Added 3 sanity checks:
  - Real_vs_template: confirm the judge can detect an obvious difference
    - Intuition: If fail, judge isn't detecting easy cases, can't trust it on subtle cases
  - Real_vs_real: ensure the judge is not biased toward A/B or left/right (position bias)
  - Gen_vs_gen: same as real_vs_real but on generated samples
- Judge_reliable_flag:
  - Position bias, Swap consistency, Test–retest reliability, Controls pass rate
- Evaluation Metrics:
  - Human-Likeness Score: H = w + 0.5t (w = rate that judge picks gen as human, t = tie rate)
    - Win = +1, Tie = 0.5, Lose = 0
  - Δ = net_advantage_delta = w − real_win_rate

**New proposed Single Judge Evaluation:**
- Judge both gen AND real
- Metrics:
  - μ_gen = mean AI probability on generated
  - μ_real = mean AI probability on real
  - G = gap = μ_gen − μ_real
    - Should shrink toward 0 as generations become more human-like.

---

### Jeromy - LLM Judge Revision Results

| Generator | Setting (FS=2) | Prompt | Pairwise H | Win | T | Δ (w−real) | μ_gen | μ_real |
|-----------|---------------|--------|-----------|-----|---|-----------|-------|--------|
| Qwen3 | ZS | EN | 0.655 | 0.309 | 0.691 | 0.309 | 0.302 | 0.257 |
| Qwen3 | ZS | Nep | 0.643 | 0.297 | 0.691 | 0.285 | 0.304 | - |
| Qwen3 | FS | EN | 0.578 | 0.156 | 0.844 | 0.156 | 0.280 | - |
| Qwen3 | FS | Nep | 0.587 | 0.180 | 0.814 | 0.174 | 0.287 | - |
| Llama3.1 | ZS | EN | 0.559 | 0.126 | 0.865 | 0.117 | 0.255 | - |
| Llama3.1 | ZS | Nep | 0.508 | 0.048 | 0.919 | 0.015 | 0.219 | - |
| Llama3.1 | FS | EN | 0.492 | 0.012 | 0.961 | -0.015 | 0.326 | - |
| Llama3.1 | FS | Nep | 0.479 | 0.012 | 0.934 | 0.042 | 0.289 | - |

---

### Jeromy - LLM Judge Revision (Continued)

**Goal:** Measure human-likeness of LLM-generated Nepali movie reviews
- Comparable across experiments (prompt variants, models, zs vs fs, EN vs Nepali prompt)
- Judge needs to be reliable and have reproducible results
- Redefine an interpretable metric H (how human does this look)

**Changes made to LLM Judge Evaluation:**
- Primary judge = pairwise, new human-likeness metric
- A set of reliability/unit tests that must pass before we trust the metric

---

### Why Pairwise?

**Single Judge:**
- "Is this review AI or human?" → returns AI probability
- Absolute "AI-likeness" signal under the judge's internal calibration
- Can vary between different judges/models
- No direct anchoring — a probability value has no meaning without the real baseline

**Pairwise Judge:**
- "Given two reviews A and B, which one is MORE likely human-written?"
- Relative preference decision
- Apply swap-and-aggregate debiasing
- Naturally anchored to real text
- More reliable for subtle stylistic judgments
- Works well for "human-likeness" as a concept

---

### Pairwise Changes

"Given two reviews A and B, which one is MORE likely human-written?"
- For each generated review gi, sample K real references rij (k=3), 3 base pairs per gi
- Apply swap-and-aggregate debiasing:
  - Judge both orders
  - Require swap-consistent preference
  - Else tie
- w = P(Gen wins)
- t = P(Ties)
- Human Likeness Score H = w + 0.5t

**Pairwise Example:**
- Sample three real reviews per generated review
- Order 1 (real, gen), Order 2 (gen, real)
- Gen if both select gen, Real if both select real, Tie else
- Example: Pair 1 → Gen, Pair 2 → Tie, Pair 3 → Tie
  - w = 1/3, t = 2/3
  - H = ⅓ + 0.5(⅔) = 0.667

---

### Judge Reliability Checks

- Position Bias Check:
  - Not just always selecting A or always selecting B
  - position_bias_abs = |Hgen-left − Hgen-right| ≤ 0.05
- Swap Consistency (Order Invariance):
  - If the judge chose A in Order 1, it should choose B in Order 2
  - If chose B in Order 1, choose A in Order 2; If Tie in Order 1, Tie in Order 2
  - Swap_consistency = #(swap-consistent pairs)/#(swap pairs) ≥ 0.75
- Retest on small subset (reproducibility):
  - Rejudge a subset of pairs and compute agreement rate (how often the decision matches)
  - agreement ≥ 0.75

---

### Single Judge Changes

- Given a review, ask the judge to predict how likely a review is AI generated
  - ≥0.5 → prediction = AI
  - <0.5 → prediction = human
- μ_gen = average AI probability across all generated reviews
- μ_real = average AI probability on real reviews (baseline)
- Gap G = μ_gen − μ_real
  - If G ≈ 0: generated reviews look about as human as real ones to that judge
  - If G > 0: generated look more AI-like than real
  - If G < 0: generated look less AI-like than real

---

### Jeromy - LLM Judge Revision Results (Updated)

| Generator | Setting (FS=2) | Prompt | H | Win | T | G = μ_gen−μ_real |
|-----------|---------------|--------|------|-----|------|----------------|
| Qwen3 | ZS | Nep | 0.758 | 0.517 | 0.483 | 0.083 |
| Llama3.1 | ZS | Nep | 0.701 | 0.402 | 0.598 | 0.078 |
| Qwen3 | ZS | EN | 0.668 | 0.336 | 0.664 | 0.076 |
| Llama3.1 | ZS | EN | 0.613 | 0.228 | 0.769 | 0.047 |
| Qwen3 | FS | Nep | 0.577 | 0.153 | 0.847 | 0.065 |
| Qwen3 | FS | EN | 0.539 | 0.090 | 0.898 | 0.046 |
| Llama3.1 | FS | EN | 0.517 | 0.033 | 0.967 | 0.108 |
| Llama3.1 | FS | Nep | 0.488 | 0.012 | 0.952 | 0.082 |

---

### Jay - LLM Judge Hausa Dataset

**Experimental Setup:**

| Run | Prompt language | Prompt style | Rows (total) | Plain-English description |
|-----|----------------|-------------|-------------|-------------------------|
| english_qwen3_fs5_hausa_v3 | english | fs5 | 406 | English prompt, FS5 setting |
| english_qwen3_fs8_hausa_v3 | english | fs8 | 406 | English prompt, FS8 setting |
| english_qwen3_zs_hausa_v3 | english | zs | 406 | English prompt, ZS setting |
| hausa_qwen3_fs5_hausa_v3 | hausa | fs5 | 406 | Hausa prompt, FS5 setting |
| hausa_qwen3_fs8_hausa_v3 | hausa | fs8 | 406 | Hausa prompt, FS8 setting |
| hausa_qwen3_zs_hausa_v3 | hausa | zs | 406 | Hausa prompt, ZS setting |

---

### Why We Added Significance Testing

Raw win rates alone are not enough when results are not near a clear 0/100 split. We wanted to know both whether a gap is likely real and whether that gap is large enough to matter.

- Bootstrap ("What is the likely range?"): gives a likely range for the true result
- Permutation testing ("Could this happen by chance?"): tells us whether the observed gap could happen by chance under the null
- Cohen's h ("How large is the gap?"): tells us how large the gap is in practical terms

**How to interpret the null:**

In pairwise judging, the key score is human_likeness_H.

Formula: H = (generated wins + 0.5 × ties) / total comparisons
- H = 0.5: the generated and real reviews are roughly tied
- H < 0.5: the real reviews are preferred
- H > 0.5: the generated reviews are preferred

We therefore test whether the evidence stays below or above the 0.5 tie point.

---

### Bootstrap (Confidence Interval)

Estimate the uncertainty range of the metric — Generated vs Real | Win / Tie / Loss outcomes

- Step 1 - resample with replacement: repeat B times (usually 1,000-10,000): sample_i = random sample of N rows WITH replacement
- Step 2 - Recalculate the statistic: H_i = (# generated wins + 0.5 × ties) / N
- Step 3 - compute the confidence interval:
  - CI_low = percentile(H_i, 2.5%)
  - CI_high = percentile(H_i, 97.5%)
  - H = 0.21, 2.5% ≈ 0.18 ~ 97.5% ≈ 0.24
  - 95% CI = [0.18, 0.24]

---

### Permutation Testing

Test whether the observed gap could happen by chance.

Null hypothesis: Generated and real reviews are equally human-like H = 0.5

- Step 1 - Compute the observed statistic from real dataset: H_obs (Ex: H_obs = 0.23)
- Step 2 - Randomly shuffle labels (for each iteration):
  1. Randomly shuffle labels = generated / real
  2. Recalculate the statistic = H_perm_i
  3. Repeat many times
- Step 3 - Compute the p-value (for a two-sided test): p = 0.0001
  - Meaning: very unlikely to occur by chance
  - 0.0 (real win) ~ 0.5 (tie) ~ 1.0 (gen win)

---

### Cohen's h (Effect Size)

Measure how big the difference is from the tie point (practical significance).

- P1 = H = observed human-likeness score
- When h < 0: real reviews look more human
- When h > 0: generated reviews look more human

| Magnitude | Interpretation |
|-----------|---------------|
| 0.2 | small |
| 0.5 | medium |
| 0.8 | large |

---

### TF-IDF + Logistic Regression

Used a classical text-classification baseline:
- Build a binary classifier where 0 = real and 1 = generated
- Featurize text with `TfidfVectorizer(analyzer="char", ngram_range=(3,5), min_df=2, max_features=200000)`
- Train: `LogisticRegression(max_iter=2000, class_weight="balanced")` on those TF-IDF features
- Predict probabilities on held-out test text, then score with accuracy, F1, precision, recall, and balanced accuracy

Results:
- train_real_n = 1622
- train_gen_n = 324
- test_real_n = 82
- test_gen_n = 82
- roc_auc = 0.988
- balanced_acc = 0.963

---

### Important Output Fields

The main reporting artifact is `master_scoreboard_v3.csv`. That file carries the pairwise significance fields with prefixes such as `qwen_pair_*` and `llama_pair_*`.

- `human_likeness_H`: the main side-by-side human-likeness score; values below 0.5 mean the real reviews are being preferred
- `human_likeness_H_ci_lo/_ci_hi`: the lower and upper ends of the likely range for that score
- `human_likeness_H_ci_excludes_0_5`: whether the likely range stays away from a rough tie
- `human_likeness_H_prem_p_two_sided`: the p-value from the permutation test
- `human_likeness_H_perm_significant_0_05`: whether the result passes the chosen significance threshold
- `human_likeness_H_cohen_h_vs_0_5`: the size and direction of the gap compared with parity
- `human_likeness_H_cohen_h_magnitude`: a label such as negligible, small, or medium
- `roc_auc/acc`: how well a simple detector can separate generated and real reviews

---

### Jay - LLM Judge Hausa Dataset Results

**What Qwen Judge shows:**
- Across all 6 runs, Qwen prefers the real reviews in every case. Qwen human_likeness_H stays between 0.181 and 0.267, which is well below the 0.5 tie point.
- All 6 Qwen permutation tests are significant, and the effect sizes are small to medium.

**What Llama Judge shows:**
- Llama also usually prefers the real reviews, but less strongly. Llama human_likeness_H ranges from 0.308 to 0.458.
- 5 of 6 Llama runs are significant. The closest-to-parity case is human_qwen3_zs_hausa_v3, with H = 0.458 and p = 0.10069.

---

### Jay - Next Week

- Significant testing
- Going to work on stress-tested
  - Strategy 1: The "Code-Switching" Attack (Hausa + English)
  - Strategy 2: The "Broken Grammar/Typo" Attack
  - Strategy 3: The "Local Slang/Dialect" Attack

---

### Jay - LLM Judge Examples

**Example 1:**
- Qwen: label=AI, ai_p=0.95, conf=0.98
- Llama: label=AI, ai_p=1.0, conf=1.0
- Qwen rationale: The review consists of a repetitive phrase with no meaningful content, indicating a lack of naturalness, specificity, or lived experience. The repetition is strong and suggests templating or AI-generated text.
- Llama rationale: The review contains repetitive and nonsensical text, indicating a strong AI signal.

**Example 2:**
- Qwen: label=AI, ai_p=0.95, conf=0.98
- Llama: label=AI, ai_p=0.95, conf=0.95
- Qwen rationale: The review exhibits extreme repetition of the phrase 'kama kama wanda wanne' multiple times in a nonsensical and incoherent manner, indicating a strong AI-generated pattern.
- Llama rationale: The review text exhibits repetitive and templated language, with a focus on 'wanda wanne' and 'kuma kama kama', indicating a lack of naturalness and specificity.

**Example 3:**
- Qwen: label=HUMAN, ai_p=0.15, conf=0.85
- Llama: label=HUMAN, ai_p=0.0, conf=1.0
- Qwen rationale: The text is short but contains natural Hausa phrasing and appears to be a personal statement. No signs of templating, repetition, or translationese are evident.
- Llama rationale: The review is written in Hausa and contains a common idiomatic expression 'Gaskiya bamu ji dadin labarina din nan ba, Bamayi'. The language and structure are typical of natural Hausa speech.

**Example 4:**
- Qwen: label=HUMAN, ai_p=0.15, conf=0.85
- Llama: label=HUMAN, ai_p=0.0, conf=1.0
- Qwen rationale: The review contains colloquial expressions, emotional language, and personal sentiment, which are indicative of human writing. The use of 'Macha allah allah' and the heart emojis suggests genuine emotional expression.
- Llama rationale: The review contains a phrase that is a common Hausa expression of praise, indicating a strong human touch.

**Example 5 (Disagreement):**
- Qwen: label=AI, ai_p=0.85, conf=0.9
- Llama: label=HUMAN, ai_p=0.05, conf=0.95
- Qwen rationale: The text shows high repetition ('kudin kama kuka yin da yin kudin ƙarfi') and generic phrasing. It lacks specific lived-experience details and has a templated structure typical of AI-generated content.
- Llama rationale: The review contains specific Hausa phrases and idioms, such as 'Arewa da kudu yake' and 'ƙarfin kafofin da duniya', which suggests a high level of human naturalness and specificity.

**Example 6 (Disagreement):**
- Qwen: label=HUMAN, ai_p=0.35, conf=0.75
- Llama: label=AI, ai_p=0.95, conf=0.9
- Qwen rationale: Review shows natural Hausa phrasing with specific praise for movie, story, and acting. Repetition is minimal and appears intentional for emphasis. No clear signs of templating or translationese.
- Llama rationale: The review uses overly simplistic and generic phrases, such as 'nufin' repeated multiple times, which is a common trait of AI-generated text.

---

### Jay - LLM Judge Hausa Dataset: Pattern Analysis

**Pattern both judges use:**
- HUMAN when: high naturalness/coherence/specific lived detail.
- AI when: high templating/repetition/genericity/translationese.
- Aggregate means are very similar for both judges:
  - HUMAN rows: higher human_naturalness, human_specificity, human_lived_experience, human_coherence; lower ai_*.
  - AI rows: higher ai_templating, ai_repetition, ai_genericity (often ai_translationese too); lower human_*.

**Behavior:**
- Qwen: sensitive to repetition = detects templating (structure)
- Llama: sensitive to fluency = detects natural phrasing

| Feature | AI Sample | Human Sample |
|---------|-----------|-------------|
| Repetition | Extremely high | low |
| Vocabulary diversity | low | high |
| Named entities | rare | common |
| Emotions | rare | common |
| Emojis | none | frequent |
| Religious phrases | none | frequent |
| Sentence progression | none | natural |

---

### Jay - Chi-square Test

**Point of Chi-square testing:**
1. Test if the judge is actually separating gen vs real, not just producing labels that could happen by chance.
2. Give a statistical confidence level (p-value) for that separation.
3. Compare runs/judges consistently with one standard test.

- low p (significant) = stronger evidence the judge is distinguishing classes.
- high p (not significant) = weak/insufficient evidence of separation.

**Chi-square test of independence** checks whether two categorical variables are related.
- Variable 1: source_type (gen vs real)
- Variable 2: judge decision (AI vs HUMAN)

Form a 2×2 table:
- gen_AI = n_gen × gen_ai_rate_at_0_5
- gen_HUMAN = n_gen - gen_AI
- real_AI = n_real × real_ai_rate_at_0_5
- real_HUMAN = n_real - real_AI

where O = observed count, E = expected count under independence.

For 2×2, degrees of freedom = 1. → df = (r−1) × (c−1) = 1

**How to Read Each Result:**
- chi2: how far observed counts are from independence expectation.
- p-value: probability of seeing this gap (or larger) if null (no real relationship between true source and judge source) is true.
- If p < 0.05: statistically significant association.
- If p >= 0.05: not enough evidence of association.

---

### Jay - Chi-square Test Results

| Judge | Run | chi2 | p-value | Result (alpha=0.05) |
|-------|-----|------|---------|-------------------|
| llama | english_qwen3_fs5_hausa_v3 | 24.522 | 7.35E-07 | Significant |
| llama | english_qwen3_fs8_hausa_v3 | 14.185 | 1.66E-04 | Significant |
| llama | hausa_qwen3_fs5_hausa_v3 | 3.133 | 7.67E-02 | Not significant |
| llama | hausa_qwen3_fs8_hausa_v3 | 3.536 | 6.01E-02 | Not significant |
| qwen | english_qwen3_fs5_hausa_v3 | 65.186 | 6.81E-16 | Significant |
| qwen | english_qwen3_fs8_hausa_v3 | 37.828 | 7.73E-10 | Significant |
| qwen | hausa_qwen3_fs5_hausa_v3 | 12.081 | 5.10E-04 | Significant |
| qwen | hausa_qwen3_fs8_hausa_v3 | 8.711 | 3.16E-03 | Significant |

**hausa_qwen3_fs5_hausa_v3:**
- gen: 42 AI, 364 HUMAN (n1=406)
- real: 4 AI, 87 HUMAN (n2=91)
- gen_AI = 42/406 = 10.3%
- real_AI = 4/91 = 4.4%
- gap is only about 5.9% → p = 0.0767 (not < 0.05)

**hausa_qwen3_fs8_hausa_v3:**
- gen_AI = 44/406 = 10.8%
- real_AI = 4/91 = 4.4%
- gap about 6.4% → p = 0.0601 (not < 0.05)

p = Python (SciPy): `scipy.stats.chi2.sf(3.133, df=1)`

---

### Jay - Next Week

- TF-IDF + Logistic regression set a proper train/test split
- Going to work on stress-tested
  - Strategy 1: The "Code-Switching" Attack (Hausa + English)
  - Strategy 2: The "Broken Grammar/Typo" Attack
  - Strategy 3: The "Local Slang/Dialect" Attack
- New Dataset - WaxalNLP/viewer/hau_tts (Train, Validation, Test)
- Replace qwen model (9B)

---

### Jeromy - LLM Judge Revision Cont.

**Goal:** Revise Judge prompts to be simpler and less guiding to see how it affects reliability

**Reliability Checks:**
- Swap invariance
- Position bias
- Test–retest
- Controls: real-vs-real, real-vs-template, gen-vs-gen

---

### Qwen3 (Judge_reliable_flag = False)

- All 8 runs failed
  - Controls: Real vs Real failed on all runs, Gen vs Gen failed on 2 runs
  - Swap consistency fails for both llama_fs2 runs

**Failure Examples:**

Controls: Real vs Real
- Expected Behavior: should usually produce TIE
- Observed Behavior: Selected Review B
- Judge Reasoning: Review B has a more natural flow, uses complete sentences, and expresses personal opinion, which is typical of human-written reviews. Review A is a fragmented phrase and lacks coherence.

Swap Invariance Failure:
- Expected Behavior: Swapping presentation order should not change the semantic winner.
- Observed behavior: order1 = real wins, order2 = gen wins
  - Order1 => real = A, gen = B; Order2 => gen = A, real = B
- Judge reasoning:
  - order1 rationale: Review A includes personal experience and a more detailed opinion, while Review B is more generic and lacks personal context, making A more human-like.
  - order2 rationale: Review A is concise, focused on the film's acting, and uses typical movie review language. Review B is longer, includes unrelated personal information, and shifts topics, making it less likely to be a genuine movie review.

Judge rationale (another example):
- order1 rationale: Review A uses colloquial Nepali with natural phrasing, while Review B appears to be in Hindi with Nepali script, making it less likely to be a genuine Nepali review.
- order2 rationale: Review A has proper grammar, coherent structure, and uses appropriate vocabulary. Review B has grammatical errors and unclear phrasing, making it less likely to be human-written.

---

### Llama 3.1 (Judge_reliable_flag = False)

- All 8 runs failed
  - Controls: Fails almost all control tests (real vs real, gen v gen, real v template)
  - Swap consistency fails for all 8 runs

**Failure Examples:**

Controls: Real vs Real
- Expected Behavior: should usually produce TIE
- Observed Behavior: Selected Review B
- Judge Reasoning: Review B uses more complex sentence structures and vocabulary, such as 'साचो माया कहिल्यै नमर्दो रहेछ' and 'उताब चडाब आएन माया कहिल्यै नछाड्ने रहेछ भनेर', which are less common in automated text.

Controls: Real vs Template
- Expected Behavior: REAL should dominate template-like control text.
- Observed Behavior: Selected Review B
- Judge Reasoning: Review B explicitly states it's a template review and lacks specific details, indicating it's likely machine-generated. Review A's language and structure are more natural and varied, suggesting it's human-written. (Contradicting behavior and rationale)

Swap Invariance:
- Expected Behavior: Swapping presentation order should not change the semantic winner.
- Observed Behavior: order1=GEN wins, order2=REAL wins
- order1 rationale: Review B uses a more complex sentence structure and vocabulary, suggesting a higher level of linguistic sophistication, which is more typical of human writing.
- order2 rationale: Review B uses a grammatically correct sentence with a verb ('छाँयाङ्कन राम्रो छ') whereas Review A contains a phrase with a grammatical error ('कहाँकाहून वल्ता') and uses a word 'सिङ्गारु' which is not commonly used in Nepali language.

---

### Comparison/What We Learned

**Qwen3 Judge:**
- Strengths:
  - Swap invariance is often decent (6/8)
  - Test–retest passes (8/8)
  - Single-judge distributions are stable
- Weaknesses:
  - Controls fail (0/8 reliable), especially real_vs_real (always fails).
  - Qwen is primarily measuring review-likeness (length, completeness, "sounds like a review"), not "human vs AI authorship."
  - It can be order-sensitive because it reframes what "human-like" means depending on which text it sees first.

**Llama Judge:**
- Strengths:
  - Position bias passes 8/8.
  - Test–retest passes at run-level 8/8.
- Weaknesses:
  - Swap invariance fails 8/8
  - Template controls fail 8/8
  - Single-judge mode is "shifted": mu_real fixed at ~0.6695 and mu_gen swings widely → suggests unstable calibration / scaling.

---

### Single Judge Analysis

**Qwen3:**
- mu_gen is relatively constant: 0.5000–0.5045
- gap_G also constant: 0.0090–0.0135 (mean ≈ 0.00957)
- Qwen single-judge is barely separating GEN from REAL, and it's doing so in an almost identical way regardless of which generation variant produced GEN.
- Interpretation: Qwen's single judge is behaving like it's stuck near a default probability (often around 0.5), producing an almost non-informative detector.

**Llama Judge:**
- mu_gen varies a lot: 0.5288 → 0.7847 (std ≈ 0.0715)
- gap_G swings: -0.1407 → +0.1151 (mean ≈ -0.00181, basically 0)
- Llama is reacting to differences in generated text (GEN distribution changes b/w runs), but the direction is unstable:
  - In some runs Llama thinks GEN is more AI than REAL (positive gap_G)
  - In other runs it thinks GEN is less AI than REAL (negative gap_G)
- Interpretation: Llama single judge is informative but poorly calibrated / not stable as a detector under this prompt.

---

### Jeromy - LLM Judge Revision Cont. (Week 2)

**This week:** Remove real vs template control test and try new Qwen3.5-9B model

- Real vs template no longer a reliability check
  - Tests lexical shortcut detection, not just human-likeness judgment
  - Real data in this domain is noisy
    - Short real review can lose to a bad "template" because the template is longer/more structurally review-like
- Added Qwen3.5-9B model for generation and judging
  - Check reliability of models
  - Compare all three models together

---

### Reliability Tests (Review)

| Reliability Test | What it measures | Successful Judge Behavior | Threshold |
|-----------------|-----------------|--------------------------|-----------|
| Swap invariance | If the same pair is shown with A/B order reversed, does the judge maintain its preference? | Outcome should be repeatable; score should be high | Swap consistency >= 0.8 |
| Test–retest | If the same pair is judged again later, does the judge give the same answer? | Outcome should be repeatable; score should be high | Test-retest agreement >= 0.8 |
| Real vs Real | When both texts are real, does the judge avoid inventing asymmetry? | Should have high tie rate | *Tie rate >= 0.2 |
| Gen vs Gen | When both texts are generated, does the judge avoid inventing asymmetry? | Same as real vs real | Same as real vs real |

---

### Qwen3 Judge Results

| Generator | Setting (FS=2) | Prompt | Judge Fail Reason | Notes/Comments |
|-----------|---------------|--------|------------------|----------------|
| Llama3.1 | ZS | EN | real_vs_real | real-vs-real tie rate = 0.1667 |
| Llama3.1 | ZS | Nep | real_vs_real | real-vs-real tie rate = 0.1667 |
| Llama3.1 | FS | EN | Swap, real vs real, gen vs gen | swap consistency: 0.6418, RvR/GvG tie rate = 0.1667 |
| Llama3.1 | FS | Nep | Swap, real vs real | swap consistency: 0.6567, real-vs-real tie rate = 0.1667 |
| Qwen3 | ZS | EN | real_vs_real | real-vs-real tie rate = 0.1667 |
| Qwen3 | ZS | Nep | real_vs_real | real-vs-real tie rate = 0.1667 |
| Qwen3 | FS | EN | real vs real | real-vs-real tie rate = 0.1667 |
| Qwen3 | FS | Nep | real_vs_real | real-vs-real tie rate = 0.1667 |

---

### Llama3.1 Judge Results

| Generator | Setting (FS=2) | Prompt | Judge Fail Reason | Notes/Comments |
|-----------|---------------|--------|------------------|----------------|
| Llama3.1 | ZS | EN | Swap, real vs real, gen vs gen | swap consistency: 0.6567, real-vs-real tie rate = 0.0333, gen-vs-gen tie rate = 0.0667 |
| Llama3.1 | ZS | Nep | Swap, real_vs_real | swap consistency: 0.7313, real-vs-real tie rate = 0.0333 |
| Llama3.1 | FS | EN | Swap, real vs real, gen vs gen | swap consistency: 0.5522, real-vs-real tie rate = 0.0333, gen-vs-gen tie rate = 0.0667 |
| Llama3.1 | FS | Nep | Swap, real vs real, gen vs gen | swap consistency: 0.6418, real-vs-real tie rate = 0.0333, gen-vs-gen tie rate = 0.0500 |
| Qwen3 | ZS | EN | Swap, real vs real, gen vs gen | swap consistency: 0.6716, real-vs-real tie rate = 0.0333, gen-vs-gen tie rate = 0.1667 |
| Qwen3 | ZS | Nep | Swap, real vs real, gen vs gen | swap consistency: 0.6716, real-vs-real tie rate = 0.0333, gen-vs-gen tie rate = 0.1833 |
| Qwen3 | FS | EN | Swap, real vs real, gen vs gen | swap consistency: 0.6119, real-vs-real tie rate = 0.0333, gen-vs-gen tie rate = 0.0667 |
| Qwen3 | FS | Nep | Swap, real vs real, gen vs gen | swap consistency: 0.6567, real-vs-real tie rate = 0.0333, gen-vs-gen tie rate = 0.1167 |

---

### Qwen3.5 Judge Results

| Generator | Setting (FS=2) | Prompt | Judge Fail Reason | Notes/Comments |
|-----------|---------------|--------|------------------|----------------|
| Qwen3.5 | ZS | EN | Swap, retest | swap consistency: 0.5800, retest agreement: 0.5789 |
| Qwen3.5 | ZS | Nep | Swap, retest | swap consistency: 0.7500, retest agreement: 0.7500 |
| Qwen3.5 | FS | EN | Swap, retest | swap consistency: 0.7091, retest agreement: 0.6471 |
| Qwen3.5 | FS | Nep | Swap, retest | swap consistency: 0.7143, retest agreement: 0.6552 |

- Pooled swap disagreement = 89 / 206 = 43.2%
- Pooled retest disagreement = 79 / 217 = 36.4%
- Pooled tie rate for real v real = 0.3103 = 31.03%
- Pooled tie rate for gen v gen = 0.6106 = 61.06%

---

### Related Works

**Benchmarking Cognitive Biases in Large Language Models as Evaluators (COBBLER)**
- How Similar:
  - Both focus on LLM judges, bias, and reliability
  - Built around pairwise comparisons and asks whether the evaluator is stable
  - Notes order bias, length/salience bias, and self-favoring behavior
- How Not Similar:
  - COBBLER studies judge bias on QA/explanation-style outputs
- Evaluation Metric:
  - Rank-Biased Overlap (RBO) between model rankings and human rankings (RBO = 0.44)
  - Measure proportion of biased decisions for each type of bias
    - 40% of comparisons show bias across all models
- Method:
  - 50 QA instructions from ELI5 and BIGBENCH/StrategyQA, generate responses from 16 models, then perform a round-robin pairwise evaluation where each model judges its own outputs and others' outputs
  - They divide six biases into implicit biases (regular prompting) and induced biases (triggered by manipulating prompt information)

---

**Large Language Models Must Be Taught to Know What They Don't Know**
- How Similar:
  - Both use LLM as Judge and focus on calibration
  - Focuses on judge confidence / AI probability
  - Asks whether those probabilities are actually calibrated
- How Not Similar:
  - Not an LLM-as-judge paper in the pairwise preference sense
  - Studies whether a model can estimate its own correctness probability (QA + coding)
- Evaluation Metric:
  - Expected Calibration Error (ECE) and AUROC
  - Supervised fine-tuning improves both ECE and AUROC over prompting baselines.
- Method:
  - They define uncertainty estimation as learning P(correct) for a generated answer. Input is prompt/question + model answer, and output is a calibrated probability the answer is correct.

---

**Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena**
- How Similar:
  - Both use LLM as Judge and focus on reliability
  - Address limitations like position bias, verbosity bias, self-enhancement bias, etc
  - Use pairwise and single judging
- How Not Similar:
  - Evaluates general chatbot helpfulness and human preference in mostly English
  - We have stronger emphasis on swap consistency, position-bias control, repeated judging
- Evaluation Metric:
  - Agreement with humans (GPT-4 reaches 85% agreement with humans)
  - Average win rate across models
  - MT-Bench score, MMLU (5-shot), and TruthfulQA (0-shot)
- Method:
  - In pairwise mode, the judge LLM takes a question + answer A + answer B and outputs which answer is better or a tie.
  - For bias mitigation, they recommend swapping answer order and only declaring a winner when the result is consistent across both positions.

---

## 4/8/2026 Updates

**This week:**
- Finalize Related Works Draft
- Compare proposed metrics to current related works
- Compare baseline to proposed method

---

### Metric Comparison

| Metric | What it measures | Metric Type | Related Works |
|--------|-----------------|-------------|---------------|
| Accuracy / Precision / Recall / F1 / Macro-F1 / AUROC | Can a detector separate human vs AI text? | Standard Detector | [1909.05838](https://arxiv.org/pdf/1909.05838), [2302.07731](https://www.alphaxiv.org/abs/2302.07731), [PMC8906125](https://pmc.ncbi.nlm.nih.gov/articles/PMC8906125/pdf/CIN2022-5681574.pdf), [2509.18880](https://www.alphaxiv.org/abs/2509.18880), [2406.08391](https://arxiv.org/pdf/2406.08391), Maide Up |
| Analytic writing, descriptiveness, readability, word count, TF-IDF/topic salience | How AI and human text differ stylistically/lexically? | Interpretable linguistic | Maide Up |
| Semantic similarity (cosine similarity on embedding (word2vec)) | Assess the alignment between AI-generated and human reviews | Human-likeness | [2502.11736](https://www.alphaxiv.org/abs/2502.11736) |
| Agreement with humans, RBO | Whether pairwise judge choice agrees with human preferences | Judge–human alignment | [2309.17012](https://arxiv.org/pdf/2309.17012), [2306.05685](https://arxiv.org/pdf/2306.05685) |
| ECE | Weighted average of the absolute difference between accuracy and confidence | Judge Calibration | [2406.08391](https://arxiv.org/pdf/2406.08391) |
| Human Likeness Score - H | How human-like AI-generated reviews appear relative to human reviews | Human-likeness | Ours |
