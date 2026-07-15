from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - fallback only used when PyYAML is unavailable.
    yaml = None

from .runtime.runtime_lifecycle import (
    MIXED_BACKEND_MODE_AUTO,
    MIXED_BACKEND_MODE_IN_PROCESS,
    classify_backend_topology,
    resolve_local_runtime_identity,
    resolve_mixed_backend_mode,
)


DEFAULT_DETECTOR_MODEL_NAME_OR_PATH = "xlm-roberta-base"
DEFAULT_DETECTOR_MAX_LENGTH = 256
DEFAULT_DETECTOR_NUM_TRAIN_EPOCHS = 2
DEFAULT_DETECTOR_LEARNING_RATE = 2e-5
DEFAULT_DETECTOR_TRAIN_BATCH_SIZE = 8
DEFAULT_DETECTOR_EVAL_BATCH_SIZE = 16
DEFAULT_DETECTOR_WEIGHT_DECAY = 0.01
DEFAULT_DETECTOR_VALIDATION_FRACTION = 0.2
DEFAULT_DETECTOR_WARMUP_RATIO = 0.1
DEFAULT_DETECTOR_GRADIENT_ACCUMULATION_STEPS = 1
DEFAULT_LENGTH_MATCH_MODE = "none"
DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT = "train"
DEFAULT_LENGTH_MATCH_GROUP_BY = "language,sentiment"
DEFAULT_LENGTH_MATCH_TOLERANCE_MODE = "relative_bucket"
DEFAULT_LENGTH_MATCH_ENFORCEMENT = "none"
DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS = 1
DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE = True
DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC = "absolute_distance_to_range"
DEFAULT_DISTRIBUTION_MATCH_WORD_ABS_TOLERANCE = 5
DEFAULT_DISTRIBUTION_MATCH_WORD_REL_TOLERANCE = 0.25
DEFAULT_DISTRIBUTION_MATCH_CHAR_ABS_TOLERANCE = 30
DEFAULT_DISTRIBUTION_MATCH_CHAR_REL_TOLERANCE = 0.25
DEFAULT_DISTRIBUTION_MATCH_SENTENCE_TOLERANCE = 1
DEFAULT_DISTRIBUTION_MATCH_REQUIRE_SECTION_PRESENCE = True
DEFAULT_DETECTOR_BACKEND = "xlmr"
DEFAULT_TFIDF_ANALYZER = "word"
DEFAULT_TFIDF_NGRAM_MIN = 1
DEFAULT_TFIDF_NGRAM_MAX = 2
DEFAULT_TFIDF_MIN_DF = 2
DEFAULT_TFIDF_MAX_DF = 0.95
DEFAULT_TFIDF_MAX_FEATURES = 50_000
DEFAULT_TFIDF_LOWERCASE = True
DEFAULT_TFIDF_SUBLINEAR_TF = True
DEFAULT_TFIDF_CHAR_NGRAM_MIN = 3
DEFAULT_TFIDF_CHAR_NGRAM_MAX = 5
DEFAULT_TFIDF_CHAR_MIN_DF = None
DEFAULT_TFIDF_CHAR_MAX_DF = None
DEFAULT_TFIDF_CHAR_MAX_FEATURES = None
DEFAULT_TFIDF_LR_C = 1.0
DEFAULT_TFIDF_LR_MAX_ITER = 1000
DEFAULT_TFIDF_LR_CLASS_WEIGHT = "none"
DEFAULT_DETECTOR_TRAIN_FRACTIONS = ""
DEFAULT_DETECTOR_FRACTION_SEEDS = ""
DEFAULT_GENERATED_TEXT_WRAPPER_POLICY = "warn"
DEFAULT_RUN_MODE = "full"

LENGTH_MATCH_MODES = ("none", "word_count", "empirical_distribution")
LENGTH_MATCH_REFERENCE_SPLITS = ("train", "test", "all_human")
LENGTH_MATCH_ENFORCEMENTS = ("none", "resample")
LENGTH_MATCH_BEST_ATTEMPT_METRICS = ("absolute_distance_to_range",)
DETECTOR_BACKENDS = (
    "xlmr",
    "tfidf_lr_word",
    "tfidf_lr_char",
    "tfidf_lr",
    "tfidf_lr_word_char",
    "length_only_lr",
    "both",
    "all",
)
TFIDF_ANALYZERS = ("word", "char")
TFIDF_LR_CLASS_WEIGHTS = ("none", "balanced")
GENERATED_TEXT_WRAPPER_POLICIES = ("warn", "fail")
RUN_MODES = ("smoke", "full")


def _serialise(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _serialise(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serialise(item) for item in value]
    if isinstance(value, tuple):
        return [_serialise(item) for item in value]
    return value


def dump_yaml_text(data: Any) -> str:
    serialisable = _serialise(data)
    if yaml is not None:
        return yaml.safe_dump(serialisable, sort_keys=False, allow_unicode=True)
    return json.dumps(serialisable, indent=2, ensure_ascii=False) + "\n"


@dataclass(frozen=True, slots=True)
class ResolvedConfig:
    run_id: str
    language: str
    domain: str
    human_dataset: Path
    split_manifest: Path
    gen_prompt_config: Path
    single_judge_prompt_config: Path
    pairwise_judge_prompt_config: Path
    generator_backend: str
    judge_backend: str
    single_judge_backend: str
    pairwise_judge_backend: str
    generator_temperature: float
    generator_top_p: float
    generator_max_new_tokens: int
    judge_temperature: float
    judge_top_p: float
    judge_max_new_tokens: int
    k_match: int
    resume: bool
    overwrite: bool
    start_from: str | None
    stop_after: str | None
    skip_detector: bool
    skip_single_judge: bool
    skip_pairwise: bool
    seed: int
    num_workers: int
    test_retest_fraction: float
    out_root: Path
    run_root: Path
    thinking_enabled: bool = False
    detector_model_name_or_path: str = DEFAULT_DETECTOR_MODEL_NAME_OR_PATH
    detector_max_length: int = DEFAULT_DETECTOR_MAX_LENGTH
    detector_num_train_epochs: int = DEFAULT_DETECTOR_NUM_TRAIN_EPOCHS
    detector_learning_rate: float = DEFAULT_DETECTOR_LEARNING_RATE
    detector_train_batch_size: int = DEFAULT_DETECTOR_TRAIN_BATCH_SIZE
    detector_eval_batch_size: int = DEFAULT_DETECTOR_EVAL_BATCH_SIZE
    detector_weight_decay: float = DEFAULT_DETECTOR_WEIGHT_DECAY
    detector_validation_fraction: float = DEFAULT_DETECTOR_VALIDATION_FRACTION
    detector_warmup_ratio: float = DEFAULT_DETECTOR_WARMUP_RATIO
    detector_gradient_accumulation_steps: int = DEFAULT_DETECTOR_GRADIENT_ACCUMULATION_STEPS
    length_match_mode: str = DEFAULT_LENGTH_MATCH_MODE
    length_match_reference_split: str = DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT
    length_match_group_by: str = DEFAULT_LENGTH_MATCH_GROUP_BY
    length_match_tolerance_mode: str = DEFAULT_LENGTH_MATCH_TOLERANCE_MODE
    length_match_min_words: int | None = None
    length_match_max_words: int | None = None
    length_match_seed: int | None = None
    length_match_enforcement: str = DEFAULT_LENGTH_MATCH_ENFORCEMENT
    length_match_max_attempts: int = DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS
    length_match_accept_best_on_failure: bool = DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE
    length_match_best_attempt_metric: str = DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC
    distribution_match_word_abs_tolerance: int = DEFAULT_DISTRIBUTION_MATCH_WORD_ABS_TOLERANCE
    distribution_match_word_rel_tolerance: float = DEFAULT_DISTRIBUTION_MATCH_WORD_REL_TOLERANCE
    distribution_match_char_abs_tolerance: int = DEFAULT_DISTRIBUTION_MATCH_CHAR_ABS_TOLERANCE
    distribution_match_char_rel_tolerance: float = DEFAULT_DISTRIBUTION_MATCH_CHAR_REL_TOLERANCE
    distribution_match_sentence_tolerance: int = DEFAULT_DISTRIBUTION_MATCH_SENTENCE_TOLERANCE
    distribution_match_require_section_presence: bool = DEFAULT_DISTRIBUTION_MATCH_REQUIRE_SECTION_PRESENCE
    detector_backend: str = DEFAULT_DETECTOR_BACKEND
    tfidf_analyzer: str = DEFAULT_TFIDF_ANALYZER
    tfidf_ngram_min: int = DEFAULT_TFIDF_NGRAM_MIN
    tfidf_ngram_max: int = DEFAULT_TFIDF_NGRAM_MAX
    tfidf_min_df: int = DEFAULT_TFIDF_MIN_DF
    tfidf_max_df: float = DEFAULT_TFIDF_MAX_DF
    tfidf_max_features: int | None = DEFAULT_TFIDF_MAX_FEATURES
    tfidf_lowercase: bool = DEFAULT_TFIDF_LOWERCASE
    tfidf_sublinear_tf: bool = DEFAULT_TFIDF_SUBLINEAR_TF
    tfidf_char_ngram_min: int = DEFAULT_TFIDF_CHAR_NGRAM_MIN
    tfidf_char_ngram_max: int = DEFAULT_TFIDF_CHAR_NGRAM_MAX
    tfidf_char_min_df: int | None = DEFAULT_TFIDF_CHAR_MIN_DF
    tfidf_char_max_df: float | None = DEFAULT_TFIDF_CHAR_MAX_DF
    tfidf_char_max_features: int | None = DEFAULT_TFIDF_CHAR_MAX_FEATURES
    tfidf_lr_c: float = DEFAULT_TFIDF_LR_C
    tfidf_lr_max_iter: int = DEFAULT_TFIDF_LR_MAX_ITER
    tfidf_lr_class_weight: str = DEFAULT_TFIDF_LR_CLASS_WEIGHT
    detector_train_fractions: tuple[float, ...] = ()
    detector_fraction_seeds: tuple[int, ...] = ()
    generated_text_wrapper_policy: str = DEFAULT_GENERATED_TEXT_WRAPPER_POLICY
    generator_model_path_override: Path | None = None
    generator_adapter_path: Path | None = None
    single_judge_model_path_override: Path | None = None
    pairwise_judge_model_path_override: Path | None = None
    backend_device: str | None = None
    mixed_backend_mode: str = MIXED_BACKEND_MODE_AUTO
    resolved_mixed_backend_mode: str = MIXED_BACKEND_MODE_IN_PROCESS
    backend_topology: str = "same"
    pairwise_control_max_logical: int | None = None
    run_mode: str = DEFAULT_RUN_MODE

    @classmethod
    def from_namespace(cls, namespace: Namespace) -> "ResolvedConfig":
        run_id = str(getattr(namespace, "run_id"))
        judge_backend = str(getattr(namespace, "judge_backend"))
        single_judge_backend = str(getattr(namespace, "single_judge_backend") or judge_backend)
        pairwise_judge_backend = str(getattr(namespace, "pairwise_judge_backend") or judge_backend)
        out_root = Path(getattr(namespace, "out_root")).expanduser()
        generator_model_path_override = _optional_path(getattr(namespace, "generator_model_path_override", None))
        generator_adapter_path = _optional_path(getattr(namespace, "generator_adapter_path", None))
        single_judge_model_path_override = _optional_path(getattr(namespace, "single_judge_model_path_override", None))
        pairwise_judge_model_path_override = _optional_path(
            getattr(namespace, "pairwise_judge_model_path_override", None)
        )
        backend_device = _optional_string(getattr(namespace, "backend_device", None))
        mixed_backend_mode = str(getattr(namespace, "mixed_backend_mode", MIXED_BACKEND_MODE_AUTO))
        pairwise_control_max_logical = _optional_int(
            getattr(namespace, "pairwise_control_max_logical", None)
        )
        if pairwise_control_max_logical is not None and pairwise_control_max_logical < 0:
            raise ValueError("--pairwise_control_max_logical must be greater than or equal to 0")
        seed = int(getattr(namespace, "seed"))
        length_match_seed = _optional_int(getattr(namespace, "length_match_seed", None))
        if length_match_seed is None:
            length_match_seed = seed
        length_match_min_words = _optional_int(getattr(namespace, "length_match_min_words", None))
        length_match_max_words = _optional_int(getattr(namespace, "length_match_max_words", None))
        tfidf_max_features = _optional_int(
            getattr(namespace, "tfidf_max_features", DEFAULT_TFIDF_MAX_FEATURES)
        )
        tfidf_char_min_df = _optional_int(getattr(namespace, "tfidf_char_min_df", DEFAULT_TFIDF_CHAR_MIN_DF))
        tfidf_char_max_features = _optional_int(
            getattr(namespace, "tfidf_char_max_features", DEFAULT_TFIDF_CHAR_MAX_FEATURES)
        )
        length_match_mode = str(getattr(namespace, "length_match_mode", DEFAULT_LENGTH_MATCH_MODE))
        length_match_reference_split = str(
            getattr(namespace, "length_match_reference_split", DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT)
        )
        length_match_enforcement = str(
            getattr(namespace, "length_match_enforcement", DEFAULT_LENGTH_MATCH_ENFORCEMENT)
        )
        length_match_best_attempt_metric = str(
            getattr(namespace, "length_match_best_attempt_metric", DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC)
        )
        detector_backend = str(getattr(namespace, "detector_backend", DEFAULT_DETECTOR_BACKEND))
        tfidf_analyzer = str(getattr(namespace, "tfidf_analyzer", DEFAULT_TFIDF_ANALYZER))
        tfidf_lr_class_weight = str(
            getattr(namespace, "tfidf_lr_class_weight", DEFAULT_TFIDF_LR_CLASS_WEIGHT)
        )
        generated_text_wrapper_policy = str(
            getattr(namespace, "generated_text_wrapper_policy", DEFAULT_GENERATED_TEXT_WRAPPER_POLICY)
        )
        run_mode = str(getattr(namespace, "run_mode", DEFAULT_RUN_MODE))
        detector_train_fractions = _parse_float_list(
            getattr(namespace, "detector_train_fractions", DEFAULT_DETECTOR_TRAIN_FRACTIONS),
            field_name="detector_train_fractions",
        )
        detector_fraction_seeds = _parse_int_list(
            getattr(namespace, "detector_fraction_seeds", DEFAULT_DETECTOR_FRACTION_SEEDS),
            field_name="detector_fraction_seeds",
        )
        _validate_choice("length_match_mode", length_match_mode, LENGTH_MATCH_MODES)
        _validate_choice(
            "length_match_reference_split",
            length_match_reference_split,
            LENGTH_MATCH_REFERENCE_SPLITS,
        )
        _validate_choice("length_match_enforcement", length_match_enforcement, LENGTH_MATCH_ENFORCEMENTS)
        _validate_choice(
            "length_match_best_attempt_metric",
            length_match_best_attempt_metric,
            LENGTH_MATCH_BEST_ATTEMPT_METRICS,
        )
        _validate_choice("detector_backend", detector_backend, DETECTOR_BACKENDS)
        _validate_choice("tfidf_analyzer", tfidf_analyzer, TFIDF_ANALYZERS)
        _validate_choice("tfidf_lr_class_weight", tfidf_lr_class_weight, TFIDF_LR_CLASS_WEIGHTS)
        _validate_choice(
            "generated_text_wrapper_policy",
            generated_text_wrapper_policy,
            GENERATED_TEXT_WRAPPER_POLICIES,
        )
        _validate_choice("run_mode", run_mode, RUN_MODES)
        if length_match_min_words is not None and length_match_min_words <= 0:
            raise ValueError("--length_match_min_words must be positive when provided")
        if length_match_max_words is not None and length_match_max_words <= 0:
            raise ValueError("--length_match_max_words must be positive when provided")
        if (
            length_match_min_words is not None
            and length_match_max_words is not None
            and length_match_min_words > length_match_max_words
        ):
            raise ValueError("--length_match_min_words must be less than or equal to --length_match_max_words")
        length_match_max_attempts = int(
            getattr(namespace, "length_match_max_attempts", DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS)
        )
        if length_match_max_attempts <= 0:
            raise ValueError("--length_match_max_attempts must be positive")
        distribution_match_word_abs_tolerance = int(
            getattr(
                namespace,
                "distribution_match_word_abs_tolerance",
                DEFAULT_DISTRIBUTION_MATCH_WORD_ABS_TOLERANCE,
            )
        )
        distribution_match_word_rel_tolerance = float(
            getattr(
                namespace,
                "distribution_match_word_rel_tolerance",
                DEFAULT_DISTRIBUTION_MATCH_WORD_REL_TOLERANCE,
            )
        )
        distribution_match_char_abs_tolerance = int(
            getattr(
                namespace,
                "distribution_match_char_abs_tolerance",
                DEFAULT_DISTRIBUTION_MATCH_CHAR_ABS_TOLERANCE,
            )
        )
        distribution_match_char_rel_tolerance = float(
            getattr(
                namespace,
                "distribution_match_char_rel_tolerance",
                DEFAULT_DISTRIBUTION_MATCH_CHAR_REL_TOLERANCE,
            )
        )
        distribution_match_sentence_tolerance = int(
            getattr(
                namespace,
                "distribution_match_sentence_tolerance",
                DEFAULT_DISTRIBUTION_MATCH_SENTENCE_TOLERANCE,
            )
        )
        if distribution_match_word_abs_tolerance < 0:
            raise ValueError("--distribution_match_word_abs_tolerance must be non-negative")
        if distribution_match_word_rel_tolerance < 0:
            raise ValueError("--distribution_match_word_rel_tolerance must be non-negative")
        if distribution_match_char_abs_tolerance < 0:
            raise ValueError("--distribution_match_char_abs_tolerance must be non-negative")
        if distribution_match_char_rel_tolerance < 0:
            raise ValueError("--distribution_match_char_rel_tolerance must be non-negative")
        if distribution_match_sentence_tolerance < 0:
            raise ValueError("--distribution_match_sentence_tolerance must be non-negative")
        tfidf_ngram_min = int(getattr(namespace, "tfidf_ngram_min", DEFAULT_TFIDF_NGRAM_MIN))
        tfidf_ngram_max = int(getattr(namespace, "tfidf_ngram_max", DEFAULT_TFIDF_NGRAM_MAX))
        if tfidf_ngram_min <= 0:
            raise ValueError("--tfidf_ngram_min must be positive")
        if tfidf_ngram_max < tfidf_ngram_min:
            raise ValueError("--tfidf_ngram_max must be greater than or equal to --tfidf_ngram_min")
        tfidf_min_df = int(getattr(namespace, "tfidf_min_df", DEFAULT_TFIDF_MIN_DF))
        if tfidf_min_df <= 0:
            raise ValueError("--tfidf_min_df must be positive")
        tfidf_max_df = float(getattr(namespace, "tfidf_max_df", DEFAULT_TFIDF_MAX_DF))
        if tfidf_max_df <= 0:
            raise ValueError("--tfidf_max_df must be positive")
        if tfidf_max_features is not None and tfidf_max_features <= 0:
            raise ValueError("--tfidf_max_features must be positive when provided")
        tfidf_char_ngram_min = int(getattr(namespace, "tfidf_char_ngram_min", DEFAULT_TFIDF_CHAR_NGRAM_MIN))
        tfidf_char_ngram_max = int(getattr(namespace, "tfidf_char_ngram_max", DEFAULT_TFIDF_CHAR_NGRAM_MAX))
        if tfidf_char_ngram_min <= 0:
            raise ValueError("--tfidf_char_ngram_min must be positive")
        if tfidf_char_ngram_max < tfidf_char_ngram_min:
            raise ValueError("--tfidf_char_ngram_max must be greater than or equal to --tfidf_char_ngram_min")
        if tfidf_char_min_df is not None and tfidf_char_min_df <= 0:
            raise ValueError("--tfidf_char_min_df must be positive when provided")
        tfidf_char_max_df_raw = getattr(namespace, "tfidf_char_max_df", DEFAULT_TFIDF_CHAR_MAX_DF)
        tfidf_char_max_df = None if tfidf_char_max_df_raw is None else float(tfidf_char_max_df_raw)
        if tfidf_char_max_df is not None and tfidf_char_max_df <= 0:
            raise ValueError("--tfidf_char_max_df must be positive when provided")
        if tfidf_char_max_features is not None and tfidf_char_max_features <= 0:
            raise ValueError("--tfidf_char_max_features must be positive when provided")
        tfidf_lr_c = float(getattr(namespace, "tfidf_lr_c", DEFAULT_TFIDF_LR_C))
        if tfidf_lr_c <= 0:
            raise ValueError("--tfidf_lr_c must be positive")
        tfidf_lr_max_iter = int(getattr(namespace, "tfidf_lr_max_iter", DEFAULT_TFIDF_LR_MAX_ITER))
        if tfidf_lr_max_iter <= 0:
            raise ValueError("--tfidf_lr_max_iter must be positive")
        for fraction in detector_train_fractions:
            if not 0.0 < fraction <= 1.0:
                raise ValueError("--detector_train_fractions values must be in (0, 1]")
        if detector_train_fractions and not detector_fraction_seeds:
            detector_fraction_seeds = (seed,)
        generator_identity = resolve_local_runtime_identity(
            str(getattr(namespace, "generator_backend")),
            model_path_override=generator_model_path_override,
            device_preference=backend_device,
            adapter_path=generator_adapter_path,
        )
        single_judge_identity = None
        if not bool(getattr(namespace, "skip_single_judge")):
            single_judge_identity = resolve_local_runtime_identity(
                single_judge_backend,
                model_path_override=single_judge_model_path_override,
                device_preference=backend_device,
            )
        pairwise_judge_identity = None
        if not bool(getattr(namespace, "skip_pairwise")):
            pairwise_judge_identity = resolve_local_runtime_identity(
                pairwise_judge_backend,
                model_path_override=pairwise_judge_model_path_override,
                device_preference=backend_device,
            )
        backend_topology = classify_backend_topology(
            (
                generator_identity,
                single_judge_identity,
                pairwise_judge_identity,
            )
        )
        resolved_mixed_backend_mode = resolve_mixed_backend_mode(
            mixed_backend_mode,
            backend_topology=backend_topology,
        )

        return cls(
            run_id=run_id,
            language=str(getattr(namespace, "language")),
            domain=str(getattr(namespace, "domain")),
            human_dataset=Path(getattr(namespace, "human_dataset")).expanduser(),
            split_manifest=Path(getattr(namespace, "split_manifest")).expanduser(),
            gen_prompt_config=Path(getattr(namespace, "gen_prompt_config")).expanduser(),
            single_judge_prompt_config=Path(getattr(namespace, "single_judge_prompt_config")).expanduser(),
            pairwise_judge_prompt_config=Path(getattr(namespace, "pairwise_judge_prompt_config")).expanduser(),
            generator_backend=str(getattr(namespace, "generator_backend")),
            judge_backend=judge_backend,
            single_judge_backend=single_judge_backend,
            pairwise_judge_backend=pairwise_judge_backend,
            generator_temperature=float(getattr(namespace, "generator_temperature")),
            generator_top_p=float(getattr(namespace, "generator_top_p")),
            generator_max_new_tokens=int(getattr(namespace, "generator_max_new_tokens")),
            judge_temperature=float(getattr(namespace, "judge_temperature")),
            judge_top_p=float(getattr(namespace, "judge_top_p")),
            judge_max_new_tokens=int(getattr(namespace, "judge_max_new_tokens")),
            k_match=int(getattr(namespace, "k_match")),
            resume=bool(getattr(namespace, "resume")),
            overwrite=bool(getattr(namespace, "overwrite")),
            start_from=getattr(namespace, "start_from"),
            stop_after=getattr(namespace, "stop_after"),
            skip_detector=bool(getattr(namespace, "skip_detector")),
            skip_single_judge=bool(getattr(namespace, "skip_single_judge")),
            skip_pairwise=bool(getattr(namespace, "skip_pairwise")),
            seed=seed,
            num_workers=int(getattr(namespace, "num_workers")),
            test_retest_fraction=float(getattr(namespace, "test_retest_fraction")),
            out_root=out_root,
            run_root=out_root / run_id,
            thinking_enabled=bool(getattr(namespace, "thinking_enabled", False)),
            detector_model_name_or_path=str(
                getattr(namespace, "detector_model_name_or_path", DEFAULT_DETECTOR_MODEL_NAME_OR_PATH)
            ),
            detector_max_length=int(getattr(namespace, "detector_max_length", DEFAULT_DETECTOR_MAX_LENGTH)),
            detector_num_train_epochs=int(
                getattr(namespace, "detector_num_train_epochs", DEFAULT_DETECTOR_NUM_TRAIN_EPOCHS)
            ),
            detector_learning_rate=float(
                getattr(namespace, "detector_learning_rate", DEFAULT_DETECTOR_LEARNING_RATE)
            ),
            detector_train_batch_size=int(
                getattr(namespace, "detector_train_batch_size", DEFAULT_DETECTOR_TRAIN_BATCH_SIZE)
            ),
            detector_eval_batch_size=int(
                getattr(namespace, "detector_eval_batch_size", DEFAULT_DETECTOR_EVAL_BATCH_SIZE)
            ),
            detector_weight_decay=float(getattr(namespace, "detector_weight_decay", DEFAULT_DETECTOR_WEIGHT_DECAY)),
            detector_validation_fraction=float(
                getattr(namespace, "detector_validation_fraction", DEFAULT_DETECTOR_VALIDATION_FRACTION)
            ),
            detector_warmup_ratio=float(getattr(namespace, "detector_warmup_ratio", DEFAULT_DETECTOR_WARMUP_RATIO)),
            detector_gradient_accumulation_steps=int(
                getattr(
                    namespace,
                    "detector_gradient_accumulation_steps",
                    DEFAULT_DETECTOR_GRADIENT_ACCUMULATION_STEPS,
                )
            ),
            length_match_mode=length_match_mode,
            length_match_reference_split=length_match_reference_split,
            length_match_group_by=str(
                getattr(namespace, "length_match_group_by", DEFAULT_LENGTH_MATCH_GROUP_BY)
            ),
            length_match_tolerance_mode=str(
                getattr(namespace, "length_match_tolerance_mode", DEFAULT_LENGTH_MATCH_TOLERANCE_MODE)
            ),
            length_match_min_words=length_match_min_words,
            length_match_max_words=length_match_max_words,
            length_match_seed=length_match_seed,
            length_match_enforcement=length_match_enforcement,
            length_match_max_attempts=length_match_max_attempts,
            length_match_accept_best_on_failure=bool(
                getattr(
                    namespace,
                    "length_match_accept_best_on_failure",
                    DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE,
                )
            ),
            length_match_best_attempt_metric=length_match_best_attempt_metric,
            distribution_match_word_abs_tolerance=distribution_match_word_abs_tolerance,
            distribution_match_word_rel_tolerance=distribution_match_word_rel_tolerance,
            distribution_match_char_abs_tolerance=distribution_match_char_abs_tolerance,
            distribution_match_char_rel_tolerance=distribution_match_char_rel_tolerance,
            distribution_match_sentence_tolerance=distribution_match_sentence_tolerance,
            distribution_match_require_section_presence=bool(
                getattr(
                    namespace,
                    "distribution_match_require_section_presence",
                    DEFAULT_DISTRIBUTION_MATCH_REQUIRE_SECTION_PRESENCE,
                )
            ),
            detector_backend=detector_backend,
            tfidf_analyzer=tfidf_analyzer,
            tfidf_ngram_min=tfidf_ngram_min,
            tfidf_ngram_max=tfidf_ngram_max,
            tfidf_min_df=tfidf_min_df,
            tfidf_max_df=tfidf_max_df,
            tfidf_max_features=tfidf_max_features,
            tfidf_lowercase=bool(getattr(namespace, "tfidf_lowercase", DEFAULT_TFIDF_LOWERCASE)),
            tfidf_sublinear_tf=bool(getattr(namespace, "tfidf_sublinear_tf", DEFAULT_TFIDF_SUBLINEAR_TF)),
            tfidf_char_ngram_min=tfidf_char_ngram_min,
            tfidf_char_ngram_max=tfidf_char_ngram_max,
            tfidf_char_min_df=tfidf_char_min_df,
            tfidf_char_max_df=tfidf_char_max_df,
            tfidf_char_max_features=tfidf_char_max_features,
            tfidf_lr_c=tfidf_lr_c,
            tfidf_lr_max_iter=tfidf_lr_max_iter,
            tfidf_lr_class_weight=tfidf_lr_class_weight,
            detector_train_fractions=detector_train_fractions,
            detector_fraction_seeds=detector_fraction_seeds,
            generated_text_wrapper_policy=generated_text_wrapper_policy,
            generator_model_path_override=generator_model_path_override,
            generator_adapter_path=generator_adapter_path,
            single_judge_model_path_override=single_judge_model_path_override,
            pairwise_judge_model_path_override=pairwise_judge_model_path_override,
            backend_device=backend_device,
            mixed_backend_mode=mixed_backend_mode,
            resolved_mixed_backend_mode=resolved_mixed_backend_mode,
            backend_topology=backend_topology,
            pairwise_control_max_logical=pairwise_control_max_logical,
            run_mode=run_mode,
        )

    def to_dict(self) -> dict[str, Any]:
        return _serialise(asdict(self))

    def to_yaml_dict(self) -> dict[str, Any]:
        return self.to_dict()

    def to_yaml_text(self) -> str:
        return dump_yaml_text(self.to_dict())

    @property
    def is_mixed_backend_run(self) -> bool:
        return self.backend_topology == "mixed"


def _optional_path(value: Any) -> Path | None:
    if value is None:
        return None
    return Path(value).expanduser()


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return int(text)


def _validate_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        choices_text = ", ".join(choices)
        raise ValueError(f"{name} must be one of: {choices_text}; got {value!r}")


def _parse_float_list(value: Any, *, field_name: str) -> tuple[float, ...]:
    if value is None:
        return ()
    if isinstance(value, (tuple, list)):
        raw_items = value
    else:
        text = str(value).strip()
        if not text:
            return ()
        raw_items = text.split(",")
    try:
        return tuple(float(str(item).strip()) for item in raw_items if str(item).strip())
    except ValueError as exc:
        raise ValueError(f"--{field_name} must be a comma-separated list of floats") from exc


def _parse_int_list(value: Any, *, field_name: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, (tuple, list)):
        raw_items = value
    else:
        text = str(value).strip()
        if not text:
            return ()
        raw_items = text.split(",")
    try:
        return tuple(int(str(item).strip()) for item in raw_items if str(item).strip())
    except ValueError as exc:
        raise ValueError(f"--{field_name} must be a comma-separated list of integers") from exc
