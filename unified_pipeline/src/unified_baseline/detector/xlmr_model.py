from __future__ import annotations

from typing import Any

from ..config import DEFAULT_DETECTOR_MODEL_NAME_OR_PATH


DETECTOR_LABEL_TO_ID: dict[str, int] = {"human": 0, "generated": 1}
DETECTOR_ID_TO_LABEL: dict[int, str] = {value: key for key, value in DETECTOR_LABEL_TO_ID.items()}
SUPPORTED_XLMR_MODEL_TYPES: frozenset[str] = frozenset({"xlm-roberta"})


def _load_transformers_objects() -> tuple[Any, Any, Any]:
    try:
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on environment.
        raise RuntimeError(
            "Detector stage requires the 'transformers' package to load the XLM-R model family."
        ) from exc
    return AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def load_xlmr_detector_components(model_name_or_path: str = DEFAULT_DETECTOR_MODEL_NAME_OR_PATH) -> tuple[Any, Any]:
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer = _load_transformers_objects()

    try:
        config = AutoConfig.from_pretrained(model_name_or_path)
    except Exception as exc:  # pragma: no cover - exercised only with real model loading.
        raise RuntimeError(
            f"Failed to load detector config from {model_name_or_path!r}. "
            "Provide a local XLM-R checkpoint path or ensure the model is available in the Hugging Face cache."
        ) from exc

    model_type = getattr(config, "model_type", None)
    if model_type not in SUPPORTED_XLMR_MODEL_TYPES:
        raise ValueError(
            f"Detector model {model_name_or_path!r} is not an XLM-RoBERTa checkpoint "
            f"(found model_type={model_type!r})."
        )

    config.num_labels = len(DETECTOR_LABEL_TO_ID)
    config.label2id = dict(DETECTOR_LABEL_TO_ID)
    config.id2label = dict(DETECTOR_ID_TO_LABEL)
    config.problem_type = "single_label_classification"

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    except Exception as exc:  # pragma: no cover - exercised only with real model loading.
        raise RuntimeError(
            f"Failed to load detector tokenizer from {model_name_or_path!r}. "
            "Provide a local XLM-R checkpoint path or ensure the tokenizer files are available."
        ) from exc

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            config=config,
            ignore_mismatched_sizes=True,
        )
    except Exception as exc:  # pragma: no cover - exercised only with real model loading.
        raise RuntimeError(
            f"Failed to load detector model weights from {model_name_or_path!r}. "
            "Provide a local XLM-R checkpoint path or ensure the model weights are available."
        ) from exc

    return tokenizer, model
