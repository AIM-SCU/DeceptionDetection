from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .local_generation import loaded_local_chat_runtime_entries, unload_local_chat_runtime
from .model_registry import available_real_local_backends, get_local_model_spec, normalize_backend_name

MIXED_BACKEND_MODE_AUTO = "auto"
MIXED_BACKEND_MODE_IN_PROCESS = "in_process"
MIXED_BACKEND_MODE_STAGED_SUBPROCESS = "staged_subprocess"
MIXED_BACKEND_MODES = (
    MIXED_BACKEND_MODE_AUTO,
    MIXED_BACKEND_MODE_IN_PROCESS,
    MIXED_BACKEND_MODE_STAGED_SUBPROCESS,
)

LOCAL_RUNTIME_STAGE_NAMES = frozenset({"generate", "single_judge", "pairwise"})
STAGED_SUBPROCESS_FIRST_GROUP = (
    "load_and_split",
    "generate",
    "integrity",
    "sanity",
    "build_eval_inputs",
)
STAGED_SUBPROCESS_SECOND_GROUP = (
    "detector",
    "single_judge",
    "pairwise",
    "aggregate",
)
STAGED_SUBPROCESS_BOUNDARY_STAGE = "build_eval_inputs"


@dataclass(frozen=True, slots=True)
class LocalRuntimeIdentity:
    backend_name: str
    model_path: Path
    device_preference: str | None = None
    adapter_path: Path | None = None

    @property
    def cache_key(self) -> tuple[str, str, str | None, str | None]:
        return (
            self.backend_name,
            str(self.model_path),
            self.device_preference,
            str(self.adapter_path) if self.adapter_path is not None else None,
        )

    @classmethod
    def from_cache_key(cls, cache_key: tuple[str, str, str | None] | tuple[str, str, str | None, str | None]) -> "LocalRuntimeIdentity":
        if len(cache_key) == 3:
            backend_name, model_path, device_preference = cache_key
            adapter_path = None
        else:
            backend_name, model_path, device_preference, adapter_path = cache_key
        return cls(
            backend_name=backend_name,
            model_path=Path(model_path),
            device_preference=device_preference,
            adapter_path=Path(adapter_path) if adapter_path is not None else None,
        )

    def display_name(self) -> str:
        suffix = f" on {self.device_preference}" if self.device_preference else ""
        adapter = f" + adapter {self.adapter_path}" if self.adapter_path else ""
        return f"{self.backend_name}@{self.model_path}{adapter}{suffix}"


def resolve_local_runtime_identity(
    backend_name: str,
    *,
    model_path_override: Path | str | None = None,
    device_preference: str | None = None,
    adapter_path: Path | str | None = None,
) -> LocalRuntimeIdentity | None:
    normalized = normalize_backend_name(backend_name)
    if normalized in {"mock", "mock_generator", "mock_judge"}:
        return None
    if normalized not in set(available_real_local_backends()):
        return None

    spec = get_local_model_spec(normalized)
    model_path = Path(model_path_override).expanduser() if model_path_override is not None else spec.default_path
    adapter = Path(adapter_path).expanduser() if adapter_path is not None else None
    return LocalRuntimeIdentity(
        backend_name=normalized,
        model_path=model_path,
        device_preference=device_preference,
        adapter_path=adapter,
    )


def classify_backend_topology(identities: tuple[LocalRuntimeIdentity | None, ...]) -> str:
    unique = {
        identity.cache_key
        for identity in identities
        if identity is not None
    }
    return "mixed" if len(unique) > 1 else "same"


def resolve_mixed_backend_mode(requested_mode: str, *, backend_topology: str) -> str:
    if requested_mode == MIXED_BACKEND_MODE_AUTO:
        if backend_topology == "mixed":
            return MIXED_BACKEND_MODE_STAGED_SUBPROCESS
        return MIXED_BACKEND_MODE_IN_PROCESS
    return requested_mode


def loaded_local_runtime_identities() -> tuple[LocalRuntimeIdentity, ...]:
    return tuple(
        LocalRuntimeIdentity.from_cache_key(cache_key)
        for cache_key, _runtime in loaded_local_chat_runtime_entries()
    )


def unload_loaded_local_runtimes(
    *,
    keep_identity: LocalRuntimeIdentity | None = None,
) -> tuple[LocalRuntimeIdentity, ...]:
    unloaded: list[LocalRuntimeIdentity] = []
    for cache_key, _runtime in loaded_local_chat_runtime_entries():
        identity = LocalRuntimeIdentity.from_cache_key(cache_key)
        if keep_identity is not None and identity == keep_identity:
            continue
        if unload_local_chat_runtime(cache_key):
            unloaded.append(identity)
    return tuple(unloaded)
