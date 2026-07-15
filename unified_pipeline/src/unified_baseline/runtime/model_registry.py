from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


DEFAULT_LOCAL_MODEL_PATHS: dict[str, Path] = {
    "qwen3": Path("/WAVE/datasets/oignat_lab/QWEN3"),
    "qwen35": Path("/WAVE/datasets/oignat_lab/QWEN3.5_9B"),
    "gemma3_12b": Path("/WAVE/datasets/oignat_lab/Gemma3"),
    "llama31": Path("/WAVE/datasets/oignat_lab/Meta-Llama-3.1-8B-Instruct"),
}

_BACKEND_ALIASES: dict[str, str] = {
    "qwen": "qwen3",
    "qwen3": "qwen3",
    "qwen_3": "qwen3",
    "qwen35": "qwen35",
    "qwen3_5": "qwen35",
    "qwen3.5": "qwen35",
    "gemma": "gemma3_12b",
    "gemma3": "gemma3_12b",
    "gemma_3": "gemma3_12b",
    "gemma3_12": "gemma3_12b",
    "gemma3_12b": "gemma3_12b",
    "gemma_3_12b": "gemma3_12b",
    "gemma_3_12_b": "gemma3_12b",
    "llama": "llama31",
    "llama31": "llama31",
    "llama3_1": "llama31",
    "llama3.1": "llama31",
}


@dataclass(frozen=True, slots=True)
class LocalModelSpec:
    backend_name: str
    default_path: Path
    loader_kind: str
    expected_model_types: tuple[str, ...]
    expected_architecture_markers: tuple[str, ...]
    supports_structured_output_thinking_toggle: bool = False


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    config_path: Path
    model_type: str | None
    architectures: tuple[str, ...]
    torch_dtype: str | None
    context_window: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedLocalModel:
    spec: LocalModelSpec
    model_path: Path
    checkpoint: CheckpointMetadata


_LOCAL_MODEL_SPECS: dict[str, LocalModelSpec] = {
    "qwen3": LocalModelSpec(
        backend_name="qwen3",
        default_path=DEFAULT_LOCAL_MODEL_PATHS["qwen3"],
        loader_kind="causal_lm",
        expected_model_types=("qwen3",),
        expected_architecture_markers=("Qwen3",),
        supports_structured_output_thinking_toggle=True,
    ),
    "qwen35": LocalModelSpec(
        backend_name="qwen35",
        default_path=DEFAULT_LOCAL_MODEL_PATHS["qwen35"],
        loader_kind="image_text_to_text",
        expected_model_types=("qwen3_5",),
        expected_architecture_markers=("Qwen3_5",),
        supports_structured_output_thinking_toggle=True,
    ),
    "gemma3_12b": LocalModelSpec(
        backend_name="gemma3_12b",
        default_path=DEFAULT_LOCAL_MODEL_PATHS["gemma3_12b"],
        loader_kind="image_text_to_text",
        expected_model_types=("gemma3",),
        expected_architecture_markers=("Gemma3",),
    ),
    "llama31": LocalModelSpec(
        backend_name="llama31",
        default_path=DEFAULT_LOCAL_MODEL_PATHS["llama31"],
        loader_kind="causal_lm",
        expected_model_types=("llama",),
        expected_architecture_markers=("Llama",),
    ),
}


def normalize_backend_name(name: str) -> str:
    normalized = name.strip().casefold()
    for character in ("-", ".", "/", " "):
        normalized = normalized.replace(character, "_")
    normalized = "_".join(part for part in normalized.split("_") if part)
    return _BACKEND_ALIASES.get(normalized, normalized)


def available_real_local_backends() -> tuple[str, ...]:
    return tuple(sorted(_LOCAL_MODEL_SPECS))


def get_local_model_spec(name: str) -> LocalModelSpec:
    normalized = normalize_backend_name(name)
    spec = _LOCAL_MODEL_SPECS.get(normalized)
    if spec is None:
        available = ", ".join(available_real_local_backends())
        raise ValueError(f"unsupported real local backend {name!r}; available backends: {available}")
    return spec


def resolve_local_model(name: str, *, model_path_override: Path | str | None = None) -> ResolvedLocalModel:
    spec = get_local_model_spec(name)
    model_path = Path(model_path_override).expanduser() if model_path_override is not None else spec.default_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"local model path for backend {spec.backend_name!r} does not exist: {model_path}"
        )
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"local model path for backend {spec.backend_name!r} is not a directory: {model_path}"
        )

    checkpoint = _read_checkpoint_metadata(model_path, backend_name=spec.backend_name)
    _validate_checkpoint_family(spec, checkpoint)
    return ResolvedLocalModel(spec=spec, model_path=model_path, checkpoint=checkpoint)


def _read_checkpoint_metadata(model_path: Path, *, backend_name: str) -> CheckpointMetadata:
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"local model path for backend {backend_name!r} is missing config.json: {config_path}"
        )
    if not config_path.is_file():
        raise FileNotFoundError(
            f"local model config for backend {backend_name!r} is not a file: {config_path}"
        )

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"local model config for backend {backend_name!r} is not valid JSON: {config_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError(
            f"local model config for backend {backend_name!r} must decode to a JSON object: {config_path}"
        )

    raw_model_type = raw.get("model_type")
    model_type = str(raw_model_type) if isinstance(raw_model_type, str) else None

    raw_architectures = raw.get("architectures") or ()
    if isinstance(raw_architectures, str):
        architectures = (raw_architectures,)
    elif isinstance(raw_architectures, (list, tuple)):
        architectures = tuple(str(item) for item in raw_architectures)
    else:
        raise ValueError(
            f"local model config for backend {backend_name!r} has an invalid architectures field: {config_path}"
        )

    raw_torch_dtype = raw.get("torch_dtype")
    torch_dtype = str(raw_torch_dtype) if isinstance(raw_torch_dtype, str) else None
    context_window = _first_positive_int(
        raw,
        (
            "max_position_embeddings",
            "max_sequence_length",
            "seq_length",
            "model_max_length",
            "n_positions",
        ),
    )
    return CheckpointMetadata(
        config_path=config_path,
        model_type=model_type,
        architectures=architectures,
        torch_dtype=torch_dtype,
        context_window=context_window,
    )


def _first_positive_int(raw: dict[str, object], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = raw.get(key)
        try:
            parsed = int(value) if value is not None else None
        except (TypeError, ValueError):
            continue
        if parsed is not None and 0 < parsed < 10**9:
            return parsed
    return None


def _validate_checkpoint_family(spec: LocalModelSpec, checkpoint: CheckpointMetadata) -> None:
    model_type_match = checkpoint.model_type in spec.expected_model_types
    architecture_match = any(
        any(marker in architecture for marker in spec.expected_architecture_markers)
        for architecture in checkpoint.architectures
    )
    if model_type_match or architecture_match:
        return

    expected_types = ", ".join(spec.expected_model_types)
    expected_architectures = ", ".join(spec.expected_architecture_markers)
    found_architectures = ", ".join(checkpoint.architectures) or "<missing>"
    raise ValueError(
        f"local checkpoint at {checkpoint.config_path.parent} does not match backend {spec.backend_name!r}: "
        f"expected model_type in [{expected_types}] or architectures containing [{expected_architectures}], "
        f"found model_type={checkpoint.model_type!r}, architectures=[{found_architectures}]"
    )
