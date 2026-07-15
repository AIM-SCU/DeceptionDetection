from __future__ import annotations

import gc
import importlib
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .chat_formatting import ChatPromptRenderResult, render_chat_prompt_with_diagnostics
from .model_registry import ResolvedLocalModel

logger = logging.getLogger(__name__)


class ChatMessageLike(Protocol):
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class EffectiveGenerationSettings:
    temperature: float
    top_p: float
    max_new_tokens: int
    extra_generation_params: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PromptTokenBudgetInspection:
    prompt_token_count: int
    context_window: int | None
    rendered_prompt_length: int


@dataclass(slots=True)
class LocalChatModelRuntime:
    resolved_model: ResolvedLocalModel
    device_preference: str | None = None
    adapter_path: Path | None = None
    _transformers: Any = field(default=None, init=False, repr=False)
    _torch: Any = field(default=None, init=False, repr=False)
    _tokenizer: Any = field(default=None, init=False, repr=False)
    _model: Any = field(default=None, init=False, repr=False)
    _device: Any = field(default=None, init=False, repr=False)
    _single_judge_prompt_diagnostic_logged: bool = field(default=False, init=False, repr=False)
    last_generation_metadata: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    @property
    def is_loaded(self) -> bool:
        return any(
            value is not None
            for value in (
                self._transformers,
                self._torch,
                self._tokenizer,
                self._model,
                self._device,
            )
        )

    def generate_text(
        self,
        messages: Sequence[ChatMessageLike],
        *,
        seed: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        thinking_enabled: bool = False,
        structured_output: bool = False,
        extra_generation_params: Mapping[str, Any] | None = None,
        diagnostic_label: str | None = None,
    ) -> str:
        self.last_generation_metadata = {}
        self._ensure_loaded()
        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model

        model_inputs, render_result = self._tokenize_messages(
            messages,
            thinking_enabled=thinking_enabled,
        )
        self._log_prompt_diagnostics(
            diagnostic_label=diagnostic_label,
            thinking_enabled=thinking_enabled,
            render_result=render_result,
        )
        model_inputs = {
            key: value.to(self._device) if hasattr(value, "to") else value
            for key, value in model_inputs.items()
        }

        _seed_torch(torch, seed)
        generation_kwargs = self._build_generation_kwargs(
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            extra_generation_params=extra_generation_params,
        )

        with torch.inference_mode():
            generated = model.generate(**model_inputs, **generation_kwargs)

        generated_tokens, token_counts = compute_generated_token_metadata(
            generated_sequences=generated,
            input_ids=model_inputs.get("input_ids"),
            attention_mask=model_inputs.get("attention_mask"),
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
        )
        decoded = tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        generated_text = str(decoded[0]).strip() if decoded else ""
        _generated_tokens, token_counts = compute_generated_token_metadata(
            generated_sequences=generated,
            input_ids=model_inputs.get("input_ids"),
            attention_mask=model_inputs.get("attention_mask"),
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            decoded_output_text=generated_text,
        )
        self.last_generation_metadata = {
            "input_token_count": token_counts["input_token_count"],
            "output_token_count": token_counts["output_token_count"],
            "total_sequence_token_count": token_counts["total_sequence_token_count"],
            "max_new_tokens_used": int(max_new_tokens),
            "effective_max_new_tokens": int(max_new_tokens),
            "hit_token_cap": token_counts["hit_token_cap"],
            "hit_max_new_tokens_inferred": token_counts["hit_token_cap"],
            "finish_reason": None,
            "finish_reason_observability": "not available from current transformers generate call",
            "generator_adapter_path": str(self.adapter_path) if self.adapter_path is not None else None,
        }
        for optional_key in (
            "direct_output_token_count",
            "output_token_count_from_text",
            "token_count_warning",
            "generated_sequence_return_type",
            "generated_sequence_width",
            "continuation_sequence_width",
            "pad_token_id",
            "eos_token_id",
            "pad_token_equals_eos_token",
        ):
            if optional_key in token_counts:
                self.last_generation_metadata[optional_key] = token_counts[optional_key]
        return generated_text

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self._ensure_tokenizer_loaded()
        self._model = self._load_model()

    def inspect_prompt_token_budget(
        self,
        messages: Sequence[ChatMessageLike],
        *,
        thinking_enabled: bool = False,
    ) -> PromptTokenBudgetInspection:
        self._ensure_tokenizer_loaded()
        model_inputs, render_result = self._tokenize_messages(
            messages,
            thinking_enabled=thinking_enabled,
        )
        return PromptTokenBudgetInspection(
            prompt_token_count=_count_input_tokens(model_inputs.get("input_ids")),
            context_window=_resolve_context_window(
                tokenizer=self._tokenizer,
                checkpoint_context_window=self.resolved_model.checkpoint.context_window,
            ),
            rendered_prompt_length=len(render_result.text),
        )

    def count_text_tokens(self, text: str) -> int:
        self._ensure_tokenizer_loaded()
        try:
            encoded = self._tokenizer(str(text), return_tensors=None)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to tokenize text for backend {self.resolved_model.spec.backend_name!r} "
                f"from {self.resolved_model.model_path}"
            ) from exc
        if isinstance(encoded, Mapping):
            return _count_input_tokens(encoded.get("input_ids"))
        return _count_input_tokens(encoded)

    def _ensure_tokenizer_loaded(self) -> None:
        if self._tokenizer is not None:
            return
        transformers = importlib.import_module("transformers")
        self._transformers = transformers
        self._preflight_transformers_support()

        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise RuntimeError(
                f"Local backend {self.resolved_model.spec.backend_name!r} requires PyTorch to load "
                f"the checkpoint at {self.resolved_model.model_path}. No fallback model will be used."
            ) from exc

        self._torch = torch
        self._device = _resolve_device(torch, self.device_preference)
        self._tokenizer = self._load_tokenizer()

    def unload(self) -> bool:
        backend_name = self.resolved_model.spec.backend_name
        model_path = self.resolved_model.model_path
        adapter_path = self.adapter_path
        was_loaded = self.is_loaded
        torch = self._torch

        self._model = None
        self._tokenizer = None
        self._device = None
        self._torch = None
        self._transformers = None
        self._single_judge_prompt_diagnostic_logged = False

        gc.collect()
        _cleanup_torch_cuda_cache(torch)

        if was_loaded:
            logger.info("Unloaded local runtime backend=%s model_path=%s", backend_name, model_path)
        return was_loaded

    def _preflight_transformers_support(self) -> None:
        transformers = self._transformers
        try:
            transformers.AutoConfig.from_pretrained(
                str(self.resolved_model.model_path),
                local_files_only=True,
                trust_remote_code=False,
            )
        except Exception as exc:
            version = getattr(transformers, "__version__", "unknown")
            raise RuntimeError(
                f"Local backend {self.resolved_model.spec.backend_name!r} could not load checkpoint metadata "
                f"from {self.resolved_model.model_path} with transformers {version}: {exc}. "
                "This environment cannot load the configured local model family as-is. No fallback model will be used."
            ) from exc

    def _load_tokenizer(self):
        transformers = self._transformers
        backend_name = self.resolved_model.spec.backend_name
        model_path = self.resolved_model.model_path
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(model_path),
                local_files_only=True,
                trust_remote_code=False,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load tokenizer for backend {backend_name!r} from {model_path}. "
                "Local loading is required and no network fallback will be used."
            ) from exc

        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
            if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.pad_token_id = tokenizer.eos_token_id
        return tokenizer

    def _load_model(self):
        transformers = self._transformers
        torch = self._torch
        backend_name = self.resolved_model.spec.backend_name
        model_path = self.resolved_model.model_path
        adapter_path = self.adapter_path

        model_class = (
            transformers.AutoModelForImageTextToText
            if self.resolved_model.spec.loader_kind == "image_text_to_text"
            else transformers.AutoModelForCausalLM
        )
        load_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
        }
        torch_dtype = _resolve_torch_dtype(
            torch=torch,
            device=self._device,
            raw_torch_dtype=self.resolved_model.checkpoint.torch_dtype,
        )
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype

        try:
            model = model_class.from_pretrained(str(model_path), **load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model weights for backend {backend_name!r} from {model_path} using "
                f"{model_class.__name__}. Local loading is required and no fallback model will be used."
            ) from exc

        if adapter_path is not None:
            if not adapter_path.exists():
                raise FileNotFoundError(
                    f"LoRA adapter path for backend {backend_name!r} does not exist: {adapter_path}"
                )
            if not adapter_path.is_dir():
                raise FileNotFoundError(
                    f"LoRA adapter path for backend {backend_name!r} is not a directory: {adapter_path}"
                )
            try:
                peft = importlib.import_module("peft")
            except ImportError as exc:
                raise RuntimeError(
                    f"LoRA adapter loading requested for backend {backend_name!r}, but peft is not installed."
                ) from exc
            try:
                model = peft.PeftModel.from_pretrained(
                    model,
                    str(adapter_path),
                    local_files_only=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load LoRA adapter for backend {backend_name!r} from {adapter_path}."
                ) from exc

        try:
            model.to(self._device)
        except Exception as exc:
            raise RuntimeError(
                f"Loaded backend {backend_name!r} from {model_path} but could not move it to device "
                f"{self._device}: {exc}"
            ) from exc
        model.eval()
        return model

    def _tokenize_messages(
        self,
        messages: Sequence[ChatMessageLike],
        *,
        thinking_enabled: bool,
    ) -> tuple[dict[str, Any], ChatPromptRenderResult]:
        tokenizer = self._tokenizer
        backend_name = self.resolved_model.spec.backend_name
        model_path = self.resolved_model.model_path
        chat_messages = [
            {"role": str(message.role), "content": str(message.content)}
            for message in messages
        ]
        # Baseline structured-output runs disable thinking at the chat-template layer when the
        # tokenizer exposes that control, while preserving the rest of the sampling settings.
        render_result = render_chat_prompt_with_diagnostics(
            tokenizer,
            chat_messages,
            thinking_enabled=thinking_enabled,
        )
        try:
            encoded = tokenizer(render_result.text, return_tensors="pt")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to tokenize prompt messages for backend {backend_name!r} from {model_path}"
            ) from exc
        if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
            raise RuntimeError(
                f"Tokenizer for backend {backend_name!r} did not return input_ids for checkpoint {model_path}"
            )
        return dict(encoded), render_result

    def _log_prompt_diagnostics(
        self,
        *,
        diagnostic_label: str | None,
        thinking_enabled: bool,
        render_result: ChatPromptRenderResult,
    ) -> None:
        if diagnostic_label != "single_judge":
            return
        if self.resolved_model.spec.backend_name not in {"qwen3", "qwen35"}:
            return
        if self._single_judge_prompt_diagnostic_logged:
            return

        self._single_judge_prompt_diagnostic_logged = True
        logger.info(
            "[single_judge_thinking_debug] backend=%s thinking_enabled=%s apply_chat_template_used=%s "
            "apply_chat_template_supports_enable_thinking=%s support_via_variadic_kwargs=%s "
            "enable_thinking_false_used=%s rendered_prompt_contains_think=%s rendered_prompt_preview=%r",
            self.resolved_model.spec.backend_name,
            thinking_enabled,
            render_result.used_apply_chat_template,
            render_result.enable_thinking_supported,
            render_result.enable_thinking_support_via_variadic_kwargs,
            render_result.enable_thinking_false_used,
            render_result.prompt_contains_think,
            _preview_text(render_result.text),
        )

    def _build_generation_kwargs(
        self,
        *,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        extra_generation_params: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        tokenizer = self._tokenizer
        extras = dict(extra_generation_params or {})
        raw_do_sample = extras.pop("do_sample", None)
        do_sample = bool(raw_do_sample) if raw_do_sample is not None else temperature > 0.0

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
        }
        if do_sample:
            generation_kwargs["temperature"] = float(temperature)
            generation_kwargs["top_p"] = float(top_p)

        if getattr(tokenizer, "pad_token_id", None) is not None:
            generation_kwargs.setdefault("pad_token_id", tokenizer.pad_token_id)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            generation_kwargs.setdefault("eos_token_id", tokenizer.eos_token_id)

        for key in _allowed_extra_generation_keys():
            if key in extras and extras[key] is not None:
                generation_kwargs[key] = extras[key]
        return generation_kwargs


_RUNTIME_CACHE: dict[tuple[str, str, str | None, str | None], LocalChatModelRuntime] = {}


def get_local_chat_runtime(
    resolved_model: ResolvedLocalModel,
    *,
    device_preference: str | None = None,
    adapter_path: Path | str | None = None,
) -> LocalChatModelRuntime:
    adapter = Path(adapter_path).expanduser() if adapter_path is not None else None
    cache_key = build_runtime_cache_key(
        backend_name=resolved_model.spec.backend_name,
        model_path=resolved_model.model_path,
        device_preference=device_preference,
        adapter_path=adapter,
    )
    runtime = _RUNTIME_CACHE.get(cache_key)
    if runtime is None:
        runtime = LocalChatModelRuntime(
            resolved_model=resolved_model,
            device_preference=device_preference,
            adapter_path=adapter,
        )
        _RUNTIME_CACHE[cache_key] = runtime
    return runtime


def build_runtime_cache_key(
    *,
    backend_name: str,
    model_path: str | Any,
    device_preference: str | None,
    adapter_path: str | Any | None = None,
) -> tuple[str, str, str | None, str | None]:
    return (
        str(backend_name),
        str(model_path),
        device_preference,
        str(adapter_path) if adapter_path is not None else None,
    )


def loaded_local_chat_runtime_entries() -> tuple[tuple[tuple[str, str, str | None, str | None], LocalChatModelRuntime], ...]:
    return tuple(
        (cache_key, runtime)
        for cache_key, runtime in _RUNTIME_CACHE.items()
        if runtime.is_loaded
    )


def unload_local_chat_runtime(cache_key: tuple[str, str, str | None, str | None]) -> bool:
    runtime = _RUNTIME_CACHE.pop(cache_key, None)
    if runtime is None:
        return False
    return runtime.unload()


def unload_all_local_chat_runtimes() -> int:
    unloaded_count = 0
    for cache_key in tuple(_RUNTIME_CACHE):
        if unload_local_chat_runtime(cache_key):
            unloaded_count += 1
    return unloaded_count


def _count_input_tokens(input_ids: Any) -> int:
    if input_ids is None:
        return 0
    shape = getattr(input_ids, "shape", None)
    if shape is not None:
        try:
            if len(shape) >= 2:
                return int(shape[-1])
            if len(shape) == 1:
                return int(shape[0])
        except Exception:
            pass
    try:
        if input_ids and isinstance(input_ids[0], (list, tuple)):
            return len(input_ids[0])
        return len(input_ids)
    except Exception:
        return 0


def _resolve_context_window(*, tokenizer: Any, checkpoint_context_window: int | None) -> int | None:
    candidates: list[int] = []
    raw_tokenizer_window = getattr(tokenizer, "model_max_length", None)
    try:
        tokenizer_window = int(raw_tokenizer_window) if raw_tokenizer_window is not None else None
    except (TypeError, ValueError):
        tokenizer_window = None
    if tokenizer_window is not None and 0 < tokenizer_window < 10**9:
        candidates.append(tokenizer_window)
    if checkpoint_context_window is not None and checkpoint_context_window > 0:
        candidates.append(int(checkpoint_context_window))
    return min(candidates) if candidates else None


def compute_generated_token_metadata(
    *,
    generated_sequences: Any,
    input_ids: Any | None,
    attention_mask: Any | None = None,
    tokenizer: Any,
    max_new_tokens: int,
    decoded_output_text: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return continuation token ids and robust token-count metadata.

    Some model families return fixed-width generated tensors padded to
    ``max_new_tokens``. Counting tensor width then logs the budget instead of
    the decoded continuation length. This helper removes the prompt prefix when
    present and counts generated tokens after trimming padding. Generated EOS is
    counted as an output token when it can be distinguished from padding; padding
    is never counted. If decoded text is supplied, a retokenized text count is
    recorded and used to guard against fixed-width padding artifacts.
    """

    prompt_token_count = _count_prompt_tokens(input_ids=input_ids, attention_mask=attention_mask, tokenizer=tokenizer)
    continuation, return_type = _slice_generated_continuation(generated_sequences, input_ids)
    direct_output_token_count = _count_generated_tokens_excluding_padding(continuation, tokenizer)
    output_token_count = direct_output_token_count
    output_token_count_from_text = _count_decoded_output_tokens(decoded_output_text, tokenizer)
    token_count_warning = None
    if output_token_count_from_text is not None:
        strong_direct_text_disagreement = _token_counts_meaningfully_disagree(
            direct_output_token_count,
            output_token_count_from_text,
        )
        fixed_width_artifact = direct_output_token_count >= int(max_new_tokens) and output_token_count_from_text < direct_output_token_count
        if fixed_width_artifact and strong_direct_text_disagreement:
            output_token_count = output_token_count_from_text
        if _token_counts_meaningfully_disagree(output_token_count, output_token_count_from_text):
            token_count_warning = "output_token_count_disagrees_with_text_retokenized_count"

    max_used = int(max_new_tokens)
    total_sequence_token_count = _compute_total_sequence_token_count(
        return_type=return_type,
        prompt_token_count=prompt_token_count,
        output_token_count=output_token_count,
        generated_sequences=generated_sequences,
        tokenizer=tokenizer,
    )
    metadata = {
        "input_token_count": prompt_token_count,
        "output_token_count": output_token_count,
        "direct_output_token_count": direct_output_token_count,
        "total_sequence_token_count": total_sequence_token_count,
        "max_new_tokens_used": max_used,
        "hit_token_cap": _hit_token_cap(output_token_count, max_used),
        "generated_sequence_return_type": return_type,
        "generated_sequence_width": int(generated_sequences.shape[-1]) if hasattr(generated_sequences, "shape") else None,
        "continuation_sequence_width": int(continuation.shape[-1]) if hasattr(continuation, "shape") else None,
        "pad_token_id": _optional_int(getattr(tokenizer, "pad_token_id", None)),
        "eos_token_id": _optional_int(getattr(tokenizer, "eos_token_id", None)),
        "pad_token_equals_eos_token": _pad_token_equals_eos_token(tokenizer),
    }
    if output_token_count_from_text is not None:
        metadata["output_token_count_from_text"] = output_token_count_from_text
    if token_count_warning is not None:
        metadata["token_count_warning"] = token_count_warning
    return continuation, metadata


def _slice_generated_continuation(generated_sequences: Any, input_ids: Any | None) -> tuple[Any, str]:
    if input_ids is None:
        return generated_sequences, "output_only_or_unknown"
    if not hasattr(generated_sequences, "shape") or not hasattr(input_ids, "shape"):
        return generated_sequences, "output_only_or_unknown"
    prompt_len = int(input_ids.shape[-1])
    if int(generated_sequences.shape[-1]) < prompt_len:
        return generated_sequences, "output_only_or_unknown"
    try:
        prefix = generated_sequences[:, :prompt_len]
        prefix_matches = bool((prefix == input_ids).all().item())
    except Exception:
        prefix_matches = False
    if prefix_matches:
        return generated_sequences[:, prompt_len:], "full_prompt_plus_output"
    return generated_sequences, "output_only_or_unknown"


def _count_prompt_tokens(*, input_ids: Any | None, attention_mask: Any | None, tokenizer: Any) -> int | None:
    if attention_mask is not None:
        try:
            return sum(1 for value in _flatten_token_values(attention_mask) if int(value) != 0)
        except Exception:
            pass
    if input_ids is None:
        return None
    values = _flatten_token_values(input_ids)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None or (eos_token_id is not None and int(pad_token_id) == int(eos_token_id)):
        return len(values)
    return sum(1 for token_id in values if int(token_id) != int(pad_token_id))


def _count_generated_tokens_excluding_padding(token_ids: Any, tokenizer: Any) -> int:
    values = _flatten_token_values(token_ids)
    if not values:
        return 0
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is not None and eos_token_id is not None and int(pad_token_id) == int(eos_token_id):
        for index, token_id in enumerate(values):
            if int(token_id) == int(eos_token_id):
                return index + 1
        return len(values)
    if pad_token_id is None:
        return len(values)
    return sum(1 for token_id in values if int(token_id) != int(pad_token_id))


def _count_decoded_output_tokens(decoded_output_text: str | None, tokenizer: Any) -> int | None:
    if decoded_output_text is None:
        return None
    text = str(decoded_output_text)
    if not text:
        return 0
    try:
        encoded = tokenizer(text, add_special_tokens=False)
        if isinstance(encoded, Mapping):
            token_ids = encoded.get("input_ids")
        else:
            token_ids = getattr(encoded, "input_ids", encoded)
    except TypeError:
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            return None
        token_ids = encode(text, add_special_tokens=False)
    except Exception:
        return None
    if token_ids is None:
        return None
    values = _flatten_token_values(token_ids)
    return len(values)


def _compute_total_sequence_token_count(
    *,
    return_type: str,
    prompt_token_count: int | None,
    output_token_count: int,
    generated_sequences: Any,
    tokenizer: Any,
) -> int | None:
    if return_type == "full_prompt_plus_output" and prompt_token_count is not None:
        return prompt_token_count + output_token_count
    if return_type == "output_only_or_unknown":
        return output_token_count
    if not hasattr(generated_sequences, "shape"):
        return None
    return _count_generated_tokens_excluding_padding(generated_sequences, tokenizer)


def _hit_token_cap(output_token_count: int, max_new_tokens: int) -> bool:
    if max_new_tokens <= 0:
        return False
    if max_new_tokens < 20:
        return output_token_count >= max_new_tokens
    near_cap_tolerance = max(1, int(math.ceil(max_new_tokens * 0.01)))
    return output_token_count >= max_new_tokens - near_cap_tolerance


def _token_counts_meaningfully_disagree(left_count: int, right_count: int) -> bool:
    disagreement = abs(int(left_count) - int(right_count))
    tolerance = max(2, int(math.ceil(max(1, left_count, right_count) * 0.05)))
    return disagreement > tolerance


def _flatten_token_values(token_ids: Any) -> list[int]:
    if hasattr(token_ids, "detach"):
        raw_values = token_ids.detach().cpu().reshape(-1).tolist()
    elif hasattr(token_ids, "reshape"):
        raw_values = token_ids.reshape(-1).tolist()
    else:
        try:
            values = list(token_ids)
        except TypeError:
            values = [token_ids]
        if values and isinstance(values[0], (list, tuple)):
            raw_values = [item for row in values for item in row]
        else:
            raw_values = values
    return [int(token_id) for token_id in raw_values]


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _pad_token_equals_eos_token(tokenizer: Any) -> bool:
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    return pad_token_id is not None and eos_token_id is not None and int(pad_token_id) == int(eos_token_id)


def resolve_effective_generation_settings(
    *,
    prompt_generation_params: Mapping[str, Any] | None,
    fallback_temperature: float,
    fallback_top_p: float,
    fallback_max_new_tokens: int,
) -> EffectiveGenerationSettings:
    params = dict(prompt_generation_params or {})
    temperature = float(params.pop("temperature", fallback_temperature))
    top_p = float(params.pop("top_p", fallback_top_p))
    raw_max_new_tokens = params.pop("max_new_tokens", params.pop("max_tokens", fallback_max_new_tokens))
    max_new_tokens = int(raw_max_new_tokens)
    extra_generation_params = {
        str(key): value
        for key, value in params.items()
        if value is not None
    }
    return EffectiveGenerationSettings(
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        extra_generation_params=extra_generation_params,
    )


def _resolve_device(torch: Any, device_preference: str | None):
    requested = (device_preference or "auto").strip().casefold()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    try:
        device = torch.device(device_preference)
    except Exception as exc:
        raise ValueError(f"unsupported backend device override {device_preference!r}") from exc

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("backend_device requests CUDA but torch.cuda.is_available() is false")
    if device.type == "mps" and hasattr(torch.backends, "mps") and not torch.backends.mps.is_available():
        raise RuntimeError("backend_device requests MPS but torch.backends.mps.is_available() is false")
    return device


def _resolve_torch_dtype(*, torch: Any, device: Any, raw_torch_dtype: str | None):
    if device.type == "cpu":
        return None
    if raw_torch_dtype is None:
        return None
    return getattr(torch, raw_torch_dtype, None)


def _preview_text(text: str, *, limit: int = 180) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _seed_torch(torch: Any, seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _allowed_extra_generation_keys() -> tuple[str, ...]:
    return (
        "top_k",
        "min_p",
        "repetition_penalty",
        "num_beams",
        "length_penalty",
        "no_repeat_ngram_size",
        "min_new_tokens",
        "renormalize_logits",
        "eos_token_id",
        "pad_token_id",
    )


def _cleanup_torch_cuda_cache(torch: Any) -> None:
    if torch is None:
        return
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return

    try:
        cuda_is_available = bool(cuda.is_available())
    except Exception:
        cuda_is_available = False
    if not cuda_is_available:
        return

    try:
        cuda.empty_cache()
    except Exception as exc:
        logger.debug("Failed to empty CUDA cache during runtime unload: %s", exc)

    ipc_collect = getattr(cuda, "ipc_collect", None)
    if not callable(ipc_collect):
        return
    try:
        ipc_collect()
    except Exception as exc:
        logger.debug("Failed to collect CUDA IPC handles during runtime unload: %s", exc)
