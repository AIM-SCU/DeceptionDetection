from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    DEFAULT_DETECTOR_BACKEND,
    DEFAULT_DETECTOR_EVAL_BATCH_SIZE,
    DEFAULT_DETECTOR_GRADIENT_ACCUMULATION_STEPS,
    DEFAULT_DETECTOR_LEARNING_RATE,
    DEFAULT_DETECTOR_MAX_LENGTH,
    DEFAULT_DETECTOR_MODEL_NAME_OR_PATH,
    DEFAULT_DETECTOR_NUM_TRAIN_EPOCHS,
    DEFAULT_DETECTOR_TRAIN_BATCH_SIZE,
    DEFAULT_DETECTOR_TRAIN_FRACTIONS,
    DEFAULT_DETECTOR_VALIDATION_FRACTION,
    DEFAULT_DETECTOR_WARMUP_RATIO,
    DEFAULT_DETECTOR_WEIGHT_DECAY,
    DEFAULT_DETECTOR_FRACTION_SEEDS,
    DEFAULT_DISTRIBUTION_MATCH_CHAR_ABS_TOLERANCE,
    DEFAULT_DISTRIBUTION_MATCH_CHAR_REL_TOLERANCE,
    DEFAULT_DISTRIBUTION_MATCH_REQUIRE_SECTION_PRESENCE,
    DEFAULT_DISTRIBUTION_MATCH_SENTENCE_TOLERANCE,
    DEFAULT_DISTRIBUTION_MATCH_WORD_ABS_TOLERANCE,
    DEFAULT_DISTRIBUTION_MATCH_WORD_REL_TOLERANCE,
    DEFAULT_GENERATED_TEXT_WRAPPER_POLICY,
    DEFAULT_RUN_MODE,
    DEFAULT_LENGTH_MATCH_GROUP_BY,
    DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE,
    DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC,
    DEFAULT_LENGTH_MATCH_ENFORCEMENT,
    DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS,
    DEFAULT_LENGTH_MATCH_MODE,
    DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT,
    DEFAULT_LENGTH_MATCH_TOLERANCE_MODE,
    DEFAULT_TFIDF_ANALYZER,
    DEFAULT_TFIDF_CHAR_MAX_DF,
    DEFAULT_TFIDF_CHAR_MAX_FEATURES,
    DEFAULT_TFIDF_CHAR_MIN_DF,
    DEFAULT_TFIDF_CHAR_NGRAM_MAX,
    DEFAULT_TFIDF_CHAR_NGRAM_MIN,
    DEFAULT_TFIDF_LOWERCASE,
    DEFAULT_TFIDF_LR_C,
    DEFAULT_TFIDF_LR_CLASS_WEIGHT,
    DEFAULT_TFIDF_LR_MAX_ITER,
    DEFAULT_TFIDF_MAX_DF,
    DEFAULT_TFIDF_MAX_FEATURES,
    DEFAULT_TFIDF_MIN_DF,
    DEFAULT_TFIDF_NGRAM_MAX,
    DEFAULT_TFIDF_NGRAM_MIN,
    DEFAULT_TFIDF_SUBLINEAR_TF,
    DETECTOR_BACKENDS,
    GENERATED_TEXT_WRAPPER_POLICIES,
    LENGTH_MATCH_BEST_ATTEMPT_METRICS,
    LENGTH_MATCH_ENFORCEMENTS,
    LENGTH_MATCH_MODES,
    LENGTH_MATCH_REFERENCE_SPLITS,
    RUN_MODES,
    TFIDF_ANALYZERS,
    TFIDF_LR_CLASS_WEIGHTS,
)
from .runtime.runtime_lifecycle import (
    MIXED_BACKEND_MODE_AUTO,
    MIXED_BACKEND_MODE_IN_PROCESS,
    MIXED_BACKEND_MODE_STAGED_SUBPROCESS,
)
from .stage_runner import STAGE_ORDER


DEFAULT_GENERATOR_TEMPERATURE = 0.7
DEFAULT_GENERATOR_TOP_P = 0.95
DEFAULT_GENERATOR_MAX_NEW_TOKENS = 512
DEFAULT_JUDGE_TEMPERATURE = 0.0
DEFAULT_JUDGE_TOP_P = 1.0
DEFAULT_JUDGE_MAX_NEW_TOKENS = 512
DEFAULT_K_MATCH = 3
DEFAULT_SEED = 12345
DEFAULT_NUM_WORKERS = 1
DEFAULT_TEST_RETEST_FRACTION = 0.2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_unified_primary.py",
        description="Greenfield unified pipeline scaffold.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    required = parser.add_argument_group("required arguments")
    required.add_argument("--run_id", required=True, help="Run identifier used to create the run root.")
    required.add_argument("--language", required=True, help="Language configuration value.")
    required.add_argument("--domain", required=True, help="Target domain configuration value.")
    required.add_argument("--human_dataset", type=Path, required=True, help="Path to the human-authored dataset.")
    required.add_argument("--split_manifest", type=Path, required=True, help="Path to the split manifest.")
    required.add_argument("--gen_prompt_config", type=Path, required=True, help="Path to the generation prompt config.")
    required.add_argument(
        "--single_judge_prompt_config",
        type=Path,
        required=True,
        help="Path to the single-judge prompt config.",
    )
    required.add_argument(
        "--pairwise_judge_prompt_config",
        type=Path,
        required=True,
        help="Path to the pairwise-judge prompt config.",
    )
    required.add_argument(
        "--generator_backend",
        required=True,
        help=(
            "Backend name for generation. Supported local families: mock_generator, "
            "qwen3, qwen35, gemma3_12b, llama31."
        ),
    )
    required.add_argument(
        "--judge_backend",
        required=True,
        help=(
            "Shared fallback backend for judges. Supported local families: mock_judge, "
            "qwen3, qwen35, gemma3_12b, llama31."
        ),
    )
    required.add_argument("--out_root", type=Path, required=True, help="Root directory for run artifacts.")

    optional = parser.add_argument_group("optional arguments")
    optional.add_argument(
        "--single_judge_backend",
        default=None,
        help="Optional backend override for the single judge; falls back to judge_backend.",
    )
    optional.add_argument(
        "--pairwise_judge_backend",
        default=None,
        help="Optional backend override for the pairwise judge; falls back to judge_backend.",
    )
    optional.add_argument(
        "--mixed_backend_mode",
        choices=(
            MIXED_BACKEND_MODE_AUTO,
            MIXED_BACKEND_MODE_IN_PROCESS,
            MIXED_BACKEND_MODE_STAGED_SUBPROCESS,
        ),
        default=MIXED_BACKEND_MODE_AUTO,
        help=(
            "Mixed-backend lifecycle policy. 'auto' keeps same-backend runs in-process and "
            "uses staged subprocesses for mixed generator/judge runs."
        ),
    )
    optional.add_argument(
        "--generator_model_path_override",
        type=Path,
        default=None,
        help="Optional local checkpoint path override for the generation backend.",
    )
    optional.add_argument(
        "--generator_adapter_path",
        type=Path,
        default=None,
        help="Optional PEFT/LoRA adapter path to load on top of the generation backend.",
    )
    optional.add_argument(
        "--single_judge_model_path_override",
        type=Path,
        default=None,
        help="Optional local checkpoint path override for the single-judge backend.",
    )
    optional.add_argument(
        "--pairwise_judge_model_path_override",
        type=Path,
        default=None,
        help="Optional local checkpoint path override for the pairwise-judge backend.",
    )
    optional.add_argument(
        "--backend_device",
        default=None,
        help="Optional device override for real local backends, for example 'cpu', 'cuda', or 'cuda:0'.",
    )
    thinking = optional.add_mutually_exclusive_group()
    thinking.add_argument(
        "--enable_thinking",
        dest="thinking_enabled",
        action="store_true",
        help="Enable model thinking traces for structured-output and other baseline runs.",
    )
    thinking.add_argument(
        "--disable_thinking",
        dest="thinking_enabled",
        action="store_false",
        help="Disable model thinking traces for structured-output and other baseline runs.",
    )
    optional.set_defaults(thinking_enabled=False)
    optional.add_argument(
        "--generator_temperature",
        type=float,
        default=DEFAULT_GENERATOR_TEMPERATURE,
        help="Sampling temperature for the generator.",
    )
    optional.add_argument(
        "--generator_top_p",
        type=float,
        default=DEFAULT_GENERATOR_TOP_P,
        help="Top-p value for the generator.",
    )
    optional.add_argument(
        "--generator_max_new_tokens",
        type=int,
        default=DEFAULT_GENERATOR_MAX_NEW_TOKENS,
        help="Maximum new tokens for the generator.",
    )
    optional.add_argument(
        "--judge_temperature",
        type=float,
        default=DEFAULT_JUDGE_TEMPERATURE,
        help="Sampling temperature for judges.",
    )
    optional.add_argument(
        "--judge_top_p",
        type=float,
        default=DEFAULT_JUDGE_TOP_P,
        help="Top-p value for judges.",
    )
    optional.add_argument(
        "--judge_max_new_tokens",
        type=int,
        default=DEFAULT_JUDGE_MAX_NEW_TOKENS,
        help="Maximum new tokens for judges.",
    )
    optional.add_argument("--k_match", type=int, default=DEFAULT_K_MATCH, help="Pairwise match count.")
    optional.add_argument(
        "--pairwise_control_max_logical",
        type=int,
        default=None,
        help=(
            "Optional cap on logical control comparisons per control family. "
            "Applies separately to real-vs-real and generated-vs-generated controls."
        ),
    )
    optional.add_argument("--resume", action="store_true", help="Resume an existing run if present.")
    optional.add_argument("--overwrite", action="store_true", help="Overwrite an existing run root if present.")
    optional.add_argument(
        "--start_from",
        choices=STAGE_ORDER,
        default=None,
        metavar="STAGE",
        help="Start execution from a specific stage.",
    )
    optional.add_argument(
        "--stop_after",
        choices=STAGE_ORDER,
        default=None,
        metavar="STAGE",
        help="Stop execution after a specific stage.",
    )
    optional.add_argument("--skip_detector", action="store_true", help="Skip the detector stage.")
    optional.add_argument("--skip_single_judge", action="store_true", help="Skip the single-judge stage.")
    optional.add_argument("--skip_pairwise", action="store_true", help="Skip the pairwise stage.")
    optional.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for future stages.")
    optional.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS, help="Worker count hint.")
    optional.add_argument(
        "--test_retest_fraction",
        type=float,
        default=DEFAULT_TEST_RETEST_FRACTION,
        help="Fraction reserved for test-retest style handling.",
    )
    optional.add_argument(
        "--length_match_mode",
        choices=LENGTH_MATCH_MODES,
        default=DEFAULT_LENGTH_MATCH_MODE,
        help="Length-matching mode for generation. Phase 2A only records the setting.",
    )
    optional.add_argument(
        "--length_match_reference_split",
        choices=LENGTH_MATCH_REFERENCE_SPLITS,
        default=DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT,
        help="Human split used as the future length-matching reference distribution.",
    )
    optional.add_argument(
        "--length_match_group_by",
        default=DEFAULT_LENGTH_MATCH_GROUP_BY,
        help="Comma-separated fields planned for future length-profile grouping.",
    )
    optional.add_argument(
        "--length_match_tolerance_mode",
        default=DEFAULT_LENGTH_MATCH_TOLERANCE_MODE,
        help="Tolerance policy name reserved for future length matching.",
    )
    optional.add_argument(
        "--length_match_min_words",
        type=int,
        default=None,
        help="Optional future minimum word-count target bound.",
    )
    optional.add_argument(
        "--length_match_max_words",
        type=int,
        default=None,
        help="Optional future maximum word-count target bound.",
    )
    optional.add_argument(
        "--length_match_seed",
        type=int,
        default=None,
        help="Optional future length-matching seed; defaults to the main seed when omitted.",
    )
    optional.add_argument(
        "--length_match_enforcement",
        choices=LENGTH_MATCH_ENFORCEMENTS,
        default=DEFAULT_LENGTH_MATCH_ENFORCEMENT,
        help="Optional length-matching enforcement policy.",
    )
    optional.add_argument(
        "--length_match_max_attempts",
        type=int,
        default=DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS,
        help="Maximum generation attempts for length-match resampling.",
    )
    length_match_accept_best = optional.add_mutually_exclusive_group()
    length_match_accept_best.add_argument(
        "--length_match_accept_best_on_failure",
        dest="length_match_accept_best_on_failure",
        action="store_true",
        help="Accept the closest parsed attempt when all resampling attempts are out of range.",
    )
    length_match_accept_best.add_argument(
        "--no_length_match_accept_best_on_failure",
        dest="length_match_accept_best_on_failure",
        action="store_false",
        help="Do not accept the closest parsed out-of-range attempt after resampling failure.",
    )
    optional.set_defaults(length_match_accept_best_on_failure=DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE)
    optional.add_argument(
        "--length_match_best_attempt_metric",
        choices=LENGTH_MATCH_BEST_ATTEMPT_METRICS,
        default=DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC,
        help="Metric used to choose the best parsed resampling attempt.",
    )
    optional.add_argument(
        "--distribution_match_word_abs_tolerance",
        type=int,
        default=DEFAULT_DISTRIBUTION_MATCH_WORD_ABS_TOLERANCE,
        help="Absolute word-count tolerance for empirical_distribution generation gating.",
    )
    optional.add_argument(
        "--distribution_match_word_rel_tolerance",
        type=float,
        default=DEFAULT_DISTRIBUTION_MATCH_WORD_REL_TOLERANCE,
        help="Relative word-count tolerance for empirical_distribution generation gating.",
    )
    optional.add_argument(
        "--distribution_match_char_abs_tolerance",
        type=int,
        default=DEFAULT_DISTRIBUTION_MATCH_CHAR_ABS_TOLERANCE,
        help="Absolute character-count tolerance for empirical_distribution generation gating.",
    )
    optional.add_argument(
        "--distribution_match_char_rel_tolerance",
        type=float,
        default=DEFAULT_DISTRIBUTION_MATCH_CHAR_REL_TOLERANCE,
        help="Relative character-count tolerance for empirical_distribution generation gating.",
    )
    optional.add_argument(
        "--distribution_match_sentence_tolerance",
        type=int,
        default=DEFAULT_DISTRIBUTION_MATCH_SENTENCE_TOLERANCE,
        help="Allowed sentence-count difference for empirical_distribution generation gating.",
    )
    distribution_match_sections = optional.add_mutually_exclusive_group()
    distribution_match_sections.add_argument(
        "--distribution_match_require_section_presence",
        dest="distribution_match_require_section_presence",
        action="store_true",
        help="When generated output exposes upside/downside fields, require the target presence pattern to match.",
    )
    distribution_match_sections.add_argument(
        "--no_distribution_match_require_section_presence",
        dest="distribution_match_require_section_presence",
        action="store_false",
        help="Do not enforce upside/downside presence patterns for empirical_distribution generation gating.",
    )
    optional.set_defaults(
        distribution_match_require_section_presence=DEFAULT_DISTRIBUTION_MATCH_REQUIRE_SECTION_PRESENCE
    )
    optional.add_argument(
        "--detector_backend",
        choices=DETECTOR_BACKENDS,
        default=DEFAULT_DETECTOR_BACKEND,
        help="Detector backend selector.",
    )
    optional.add_argument(
        "--detector_model_name_or_path",
        default=DEFAULT_DETECTOR_MODEL_NAME_OR_PATH,
        help="Model name or local checkpoint path for the XLM-R detector family.",
    )
    optional.add_argument(
        "--detector_max_length",
        type=int,
        default=DEFAULT_DETECTOR_MAX_LENGTH,
        help="Maximum tokenizer sequence length for the detector.",
    )
    optional.add_argument(
        "--detector_num_train_epochs",
        type=int,
        default=DEFAULT_DETECTOR_NUM_TRAIN_EPOCHS,
        help="Number of detector training epochs.",
    )
    optional.add_argument(
        "--detector_learning_rate",
        type=float,
        default=DEFAULT_DETECTOR_LEARNING_RATE,
        help="Learning rate for detector fine-tuning.",
    )
    optional.add_argument(
        "--detector_train_batch_size",
        type=int,
        default=DEFAULT_DETECTOR_TRAIN_BATCH_SIZE,
        help="Per-device training batch size for the detector.",
    )
    optional.add_argument(
        "--detector_eval_batch_size",
        type=int,
        default=DEFAULT_DETECTOR_EVAL_BATCH_SIZE,
        help="Per-device evaluation batch size for validation and test prediction.",
    )
    optional.add_argument(
        "--detector_weight_decay",
        type=float,
        default=DEFAULT_DETECTOR_WEIGHT_DECAY,
        help="Weight decay for detector optimization.",
    )
    optional.add_argument(
        "--detector_validation_fraction",
        type=float,
        default=DEFAULT_DETECTOR_VALIDATION_FRACTION,
        help="Fraction of detector_train reserved for validation when a disjoint split is feasible.",
    )
    optional.add_argument(
        "--detector_warmup_ratio",
        type=float,
        default=DEFAULT_DETECTOR_WARMUP_RATIO,
        help="Warmup ratio for the detector learning-rate schedule.",
    )
    optional.add_argument(
        "--detector_gradient_accumulation_steps",
        type=int,
        default=DEFAULT_DETECTOR_GRADIENT_ACCUMULATION_STEPS,
        help="Gradient accumulation steps for detector training.",
    )
    optional.add_argument(
        "--generated_text_wrapper_policy",
        choices=GENERATED_TEXT_WRAPPER_POLICIES,
        default=DEFAULT_GENERATED_TEXT_WRAPPER_POLICY,
        help="Policy for generated clean text JSON-wrapper leakage detected during integrity.",
    )
    optional.add_argument(
        "--run_mode",
        choices=RUN_MODES,
        default=DEFAULT_RUN_MODE,
        help="Verification contract mode: smoke for tiny backend checks, full for canonical runs.",
    )
    optional.add_argument(
        "--detector_train_fractions",
        default=DEFAULT_DETECTOR_TRAIN_FRACTIONS,
        help="Comma-separated sklearn detector train fractions for cheap ablations, e.g. '0.1,0.5,1.0'.",
    )
    optional.add_argument(
        "--detector_fraction_seeds",
        default=DEFAULT_DETECTOR_FRACTION_SEEDS,
        help="Comma-separated integer seeds for sklearn detector train-fraction ablations; defaults to --seed.",
    )
    optional.add_argument(
        "--tfidf_analyzer",
        choices=TFIDF_ANALYZERS,
        default=DEFAULT_TFIDF_ANALYZER,
        help="TF-IDF analyzer type for direct train_tfidf_lr_detector calls.",
    )
    optional.add_argument(
        "--tfidf_ngram_min",
        type=int,
        default=DEFAULT_TFIDF_NGRAM_MIN,
        help="Word TF-IDF minimum n-gram size.",
    )
    optional.add_argument(
        "--tfidf_ngram_max",
        type=int,
        default=DEFAULT_TFIDF_NGRAM_MAX,
        help="Word TF-IDF maximum n-gram size.",
    )
    optional.add_argument(
        "--tfidf_min_df",
        type=int,
        default=DEFAULT_TFIDF_MIN_DF,
        help="Word TF-IDF min_df value.",
    )
    optional.add_argument(
        "--tfidf_max_df",
        type=float,
        default=DEFAULT_TFIDF_MAX_DF,
        help="Word TF-IDF max_df value.",
    )
    optional.add_argument(
        "--tfidf_max_features",
        type=int,
        default=DEFAULT_TFIDF_MAX_FEATURES,
        help="Word TF-IDF maximum feature count.",
    )
    tfidf_lowercase = optional.add_mutually_exclusive_group()
    tfidf_lowercase.add_argument(
        "--tfidf_lowercase",
        dest="tfidf_lowercase",
        action="store_true",
        help="Lowercase text before TF-IDF fitting.",
    )
    tfidf_lowercase.add_argument(
        "--no_tfidf_lowercase",
        dest="tfidf_lowercase",
        action="store_false",
        help="Preserve case before TF-IDF fitting.",
    )
    optional.set_defaults(tfidf_lowercase=DEFAULT_TFIDF_LOWERCASE)
    tfidf_sublinear_tf = optional.add_mutually_exclusive_group()
    tfidf_sublinear_tf.add_argument(
        "--tfidf_sublinear_tf",
        dest="tfidf_sublinear_tf",
        action="store_true",
        help="Use sublinear term-frequency scaling for TF-IDF detectors.",
    )
    tfidf_sublinear_tf.add_argument(
        "--no_tfidf_sublinear_tf",
        dest="tfidf_sublinear_tf",
        action="store_false",
        help="Disable sublinear term-frequency scaling for TF-IDF detectors.",
    )
    optional.set_defaults(tfidf_sublinear_tf=DEFAULT_TFIDF_SUBLINEAR_TF)
    optional.add_argument(
        "--tfidf_char_ngram_min",
        type=int,
        default=DEFAULT_TFIDF_CHAR_NGRAM_MIN,
        help="Character TF-IDF minimum n-gram size.",
    )
    optional.add_argument(
        "--tfidf_char_ngram_max",
        type=int,
        default=DEFAULT_TFIDF_CHAR_NGRAM_MAX,
        help="Character TF-IDF maximum n-gram size.",
    )
    optional.add_argument(
        "--tfidf_char_min_df",
        type=int,
        default=DEFAULT_TFIDF_CHAR_MIN_DF,
        help="Character TF-IDF min_df override; defaults to tfidf_min_df when omitted.",
    )
    optional.add_argument(
        "--tfidf_char_max_df",
        type=float,
        default=DEFAULT_TFIDF_CHAR_MAX_DF,
        help="Character TF-IDF max_df override; defaults to tfidf_max_df when omitted.",
    )
    optional.add_argument(
        "--tfidf_char_max_features",
        type=int,
        default=DEFAULT_TFIDF_CHAR_MAX_FEATURES,
        help="Character TF-IDF max_features override; defaults to tfidf_max_features when omitted.",
    )
    optional.add_argument(
        "--tfidf_lr_c",
        type=float,
        default=DEFAULT_TFIDF_LR_C,
        help="Logistic Regression inverse regularization strength.",
    )
    optional.add_argument(
        "--tfidf_lr_max_iter",
        type=int,
        default=DEFAULT_TFIDF_LR_MAX_ITER,
        help="Logistic Regression max_iter.",
    )
    optional.add_argument(
        "--tfidf_lr_class_weight",
        choices=TFIDF_LR_CLASS_WEIGHTS,
        default=DEFAULT_TFIDF_LR_CLASS_WEIGHT,
        help="Logistic Regression class_weight policy.",
    )

    return parser


def parse_args(argv: list[str] | tuple[str, ...] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def namespace_to_argv(namespace: argparse.Namespace) -> list[str]:
    argv: list[str] = []

    def add_value(flag: str, value) -> None:
        argv.extend((flag, str(value)))

    add_value("--run_id", namespace.run_id)
    add_value("--language", namespace.language)
    add_value("--domain", namespace.domain)
    add_value("--human_dataset", namespace.human_dataset)
    add_value("--split_manifest", namespace.split_manifest)
    add_value("--gen_prompt_config", namespace.gen_prompt_config)
    add_value("--single_judge_prompt_config", namespace.single_judge_prompt_config)
    add_value("--pairwise_judge_prompt_config", namespace.pairwise_judge_prompt_config)
    add_value("--generator_backend", namespace.generator_backend)
    add_value("--judge_backend", namespace.judge_backend)
    add_value("--out_root", namespace.out_root)
    add_value("--mixed_backend_mode", namespace.mixed_backend_mode)

    if getattr(namespace, "single_judge_backend", None) is not None:
        add_value("--single_judge_backend", namespace.single_judge_backend)
    if getattr(namespace, "pairwise_judge_backend", None) is not None:
        add_value("--pairwise_judge_backend", namespace.pairwise_judge_backend)
    if getattr(namespace, "generator_model_path_override", None) is not None:
        add_value("--generator_model_path_override", namespace.generator_model_path_override)
    if getattr(namespace, "generator_adapter_path", None) is not None:
        add_value("--generator_adapter_path", namespace.generator_adapter_path)
    if getattr(namespace, "single_judge_model_path_override", None) is not None:
        add_value("--single_judge_model_path_override", namespace.single_judge_model_path_override)
    if getattr(namespace, "pairwise_judge_model_path_override", None) is not None:
        add_value("--pairwise_judge_model_path_override", namespace.pairwise_judge_model_path_override)
    if getattr(namespace, "backend_device", None) is not None:
        add_value("--backend_device", namespace.backend_device)

    if bool(getattr(namespace, "thinking_enabled", False)):
        argv.append("--enable_thinking")

    add_value("--generator_temperature", namespace.generator_temperature)
    add_value("--generator_top_p", namespace.generator_top_p)
    add_value("--generator_max_new_tokens", namespace.generator_max_new_tokens)
    add_value("--judge_temperature", namespace.judge_temperature)
    add_value("--judge_top_p", namespace.judge_top_p)
    add_value("--judge_max_new_tokens", namespace.judge_max_new_tokens)
    add_value("--k_match", namespace.k_match)
    if getattr(namespace, "pairwise_control_max_logical", None) is not None:
        add_value("--pairwise_control_max_logical", namespace.pairwise_control_max_logical)

    if bool(namespace.resume):
        argv.append("--resume")
    if bool(namespace.overwrite):
        argv.append("--overwrite")
    if namespace.start_from is not None:
        add_value("--start_from", namespace.start_from)
    if namespace.stop_after is not None:
        add_value("--stop_after", namespace.stop_after)
    if bool(namespace.skip_detector):
        argv.append("--skip_detector")
    if bool(namespace.skip_single_judge):
        argv.append("--skip_single_judge")
    if bool(namespace.skip_pairwise):
        argv.append("--skip_pairwise")

    add_value("--seed", namespace.seed)
    add_value("--num_workers", namespace.num_workers)
    add_value("--test_retest_fraction", namespace.test_retest_fraction)
    add_value("--length_match_mode", getattr(namespace, "length_match_mode", DEFAULT_LENGTH_MATCH_MODE))
    add_value(
        "--length_match_reference_split",
        getattr(namespace, "length_match_reference_split", DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT),
    )
    add_value("--length_match_group_by", getattr(namespace, "length_match_group_by", DEFAULT_LENGTH_MATCH_GROUP_BY))
    add_value(
        "--length_match_tolerance_mode",
        getattr(namespace, "length_match_tolerance_mode", DEFAULT_LENGTH_MATCH_TOLERANCE_MODE),
    )
    if getattr(namespace, "length_match_min_words", None) is not None:
        add_value("--length_match_min_words", namespace.length_match_min_words)
    if getattr(namespace, "length_match_max_words", None) is not None:
        add_value("--length_match_max_words", namespace.length_match_max_words)
    if getattr(namespace, "length_match_seed", None) is not None:
        add_value("--length_match_seed", namespace.length_match_seed)
    add_value(
        "--length_match_enforcement",
        getattr(namespace, "length_match_enforcement", DEFAULT_LENGTH_MATCH_ENFORCEMENT),
    )
    add_value(
        "--length_match_max_attempts",
        getattr(namespace, "length_match_max_attempts", DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS),
    )
    if bool(
        getattr(
            namespace,
            "length_match_accept_best_on_failure",
            DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE,
        )
    ):
        argv.append("--length_match_accept_best_on_failure")
    else:
        argv.append("--no_length_match_accept_best_on_failure")
    add_value(
        "--length_match_best_attempt_metric",
        getattr(namespace, "length_match_best_attempt_metric", DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC),
    )
    add_value(
        "--distribution_match_word_abs_tolerance",
        getattr(
            namespace,
            "distribution_match_word_abs_tolerance",
            DEFAULT_DISTRIBUTION_MATCH_WORD_ABS_TOLERANCE,
        ),
    )
    add_value(
        "--distribution_match_word_rel_tolerance",
        getattr(
            namespace,
            "distribution_match_word_rel_tolerance",
            DEFAULT_DISTRIBUTION_MATCH_WORD_REL_TOLERANCE,
        ),
    )
    add_value(
        "--distribution_match_char_abs_tolerance",
        getattr(
            namespace,
            "distribution_match_char_abs_tolerance",
            DEFAULT_DISTRIBUTION_MATCH_CHAR_ABS_TOLERANCE,
        ),
    )
    add_value(
        "--distribution_match_char_rel_tolerance",
        getattr(
            namespace,
            "distribution_match_char_rel_tolerance",
            DEFAULT_DISTRIBUTION_MATCH_CHAR_REL_TOLERANCE,
        ),
    )
    add_value(
        "--distribution_match_sentence_tolerance",
        getattr(
            namespace,
            "distribution_match_sentence_tolerance",
            DEFAULT_DISTRIBUTION_MATCH_SENTENCE_TOLERANCE,
        ),
    )
    if bool(
        getattr(
            namespace,
            "distribution_match_require_section_presence",
            DEFAULT_DISTRIBUTION_MATCH_REQUIRE_SECTION_PRESENCE,
        )
    ):
        argv.append("--distribution_match_require_section_presence")
    else:
        argv.append("--no_distribution_match_require_section_presence")
    add_value("--detector_backend", getattr(namespace, "detector_backend", DEFAULT_DETECTOR_BACKEND))
    add_value(
        "--detector_model_name_or_path",
        getattr(namespace, "detector_model_name_or_path", DEFAULT_DETECTOR_MODEL_NAME_OR_PATH),
    )
    add_value("--detector_max_length", getattr(namespace, "detector_max_length", DEFAULT_DETECTOR_MAX_LENGTH))
    add_value(
        "--detector_num_train_epochs",
        getattr(namespace, "detector_num_train_epochs", DEFAULT_DETECTOR_NUM_TRAIN_EPOCHS),
    )
    add_value("--detector_learning_rate", getattr(namespace, "detector_learning_rate", DEFAULT_DETECTOR_LEARNING_RATE))
    add_value(
        "--detector_train_batch_size",
        getattr(namespace, "detector_train_batch_size", DEFAULT_DETECTOR_TRAIN_BATCH_SIZE),
    )
    add_value(
        "--detector_eval_batch_size",
        getattr(namespace, "detector_eval_batch_size", DEFAULT_DETECTOR_EVAL_BATCH_SIZE),
    )
    add_value("--detector_weight_decay", getattr(namespace, "detector_weight_decay", DEFAULT_DETECTOR_WEIGHT_DECAY))
    add_value(
        "--detector_validation_fraction",
        getattr(namespace, "detector_validation_fraction", DEFAULT_DETECTOR_VALIDATION_FRACTION),
    )
    add_value("--detector_warmup_ratio", getattr(namespace, "detector_warmup_ratio", DEFAULT_DETECTOR_WARMUP_RATIO))
    add_value(
        "--detector_gradient_accumulation_steps",
        getattr(
            namespace,
            "detector_gradient_accumulation_steps",
            DEFAULT_DETECTOR_GRADIENT_ACCUMULATION_STEPS,
        ),
    )
    add_value(
        "--generated_text_wrapper_policy",
        getattr(namespace, "generated_text_wrapper_policy", DEFAULT_GENERATED_TEXT_WRAPPER_POLICY),
    )
    add_value("--run_mode", getattr(namespace, "run_mode", DEFAULT_RUN_MODE))
    if getattr(namespace, "detector_train_fractions", DEFAULT_DETECTOR_TRAIN_FRACTIONS):
        add_value(
            "--detector_train_fractions",
            getattr(namespace, "detector_train_fractions", DEFAULT_DETECTOR_TRAIN_FRACTIONS),
        )
    if getattr(namespace, "detector_fraction_seeds", DEFAULT_DETECTOR_FRACTION_SEEDS):
        add_value(
            "--detector_fraction_seeds",
            getattr(namespace, "detector_fraction_seeds", DEFAULT_DETECTOR_FRACTION_SEEDS),
        )
    add_value("--tfidf_analyzer", getattr(namespace, "tfidf_analyzer", DEFAULT_TFIDF_ANALYZER))
    add_value("--tfidf_ngram_min", getattr(namespace, "tfidf_ngram_min", DEFAULT_TFIDF_NGRAM_MIN))
    add_value("--tfidf_ngram_max", getattr(namespace, "tfidf_ngram_max", DEFAULT_TFIDF_NGRAM_MAX))
    add_value("--tfidf_min_df", getattr(namespace, "tfidf_min_df", DEFAULT_TFIDF_MIN_DF))
    add_value("--tfidf_max_df", getattr(namespace, "tfidf_max_df", DEFAULT_TFIDF_MAX_DF))
    if getattr(namespace, "tfidf_max_features", DEFAULT_TFIDF_MAX_FEATURES) is not None:
        add_value("--tfidf_max_features", getattr(namespace, "tfidf_max_features", DEFAULT_TFIDF_MAX_FEATURES))
    if bool(getattr(namespace, "tfidf_lowercase", DEFAULT_TFIDF_LOWERCASE)):
        argv.append("--tfidf_lowercase")
    else:
        argv.append("--no_tfidf_lowercase")
    if bool(getattr(namespace, "tfidf_sublinear_tf", DEFAULT_TFIDF_SUBLINEAR_TF)):
        argv.append("--tfidf_sublinear_tf")
    else:
        argv.append("--no_tfidf_sublinear_tf")
    add_value(
        "--tfidf_char_ngram_min",
        getattr(namespace, "tfidf_char_ngram_min", DEFAULT_TFIDF_CHAR_NGRAM_MIN),
    )
    add_value(
        "--tfidf_char_ngram_max",
        getattr(namespace, "tfidf_char_ngram_max", DEFAULT_TFIDF_CHAR_NGRAM_MAX),
    )
    if getattr(namespace, "tfidf_char_min_df", DEFAULT_TFIDF_CHAR_MIN_DF) is not None:
        add_value("--tfidf_char_min_df", getattr(namespace, "tfidf_char_min_df", DEFAULT_TFIDF_CHAR_MIN_DF))
    if getattr(namespace, "tfidf_char_max_df", DEFAULT_TFIDF_CHAR_MAX_DF) is not None:
        add_value("--tfidf_char_max_df", getattr(namespace, "tfidf_char_max_df", DEFAULT_TFIDF_CHAR_MAX_DF))
    if getattr(namespace, "tfidf_char_max_features", DEFAULT_TFIDF_CHAR_MAX_FEATURES) is not None:
        add_value(
            "--tfidf_char_max_features",
            getattr(namespace, "tfidf_char_max_features", DEFAULT_TFIDF_CHAR_MAX_FEATURES),
        )
    add_value("--tfidf_lr_c", getattr(namespace, "tfidf_lr_c", DEFAULT_TFIDF_LR_C))
    add_value("--tfidf_lr_max_iter", getattr(namespace, "tfidf_lr_max_iter", DEFAULT_TFIDF_LR_MAX_ITER))
    add_value(
        "--tfidf_lr_class_weight",
        getattr(namespace, "tfidf_lr_class_weight", DEFAULT_TFIDF_LR_CLASS_WEIGHT),
    )
    return argv
