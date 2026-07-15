from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

from .json_extraction import strip_think_blocks


@dataclass(frozen=True, slots=True)
class ThinkingTraceInspection:
    raw_text: str
    stripped_text: str
    think_block_count: int
    thinking_enabled: bool
    thinking_trace_stripped: bool
    unexpected_thinking_trace: bool
    debug_note: str | None


@dataclass(frozen=True, slots=True)
class ChatTemplateArgumentSupport:
    argument_name: str
    supported: bool
    supported_via_variadic_kwargs: bool


def inspect_thinking_trace(raw_output: str, *, thinking_enabled: bool) -> ThinkingTraceInspection:
    raw_text = raw_output.strip()
    stripped_text, think_block_count = strip_think_blocks(raw_text)
    thinking_trace_stripped = think_block_count > 0
    unexpected_thinking_trace = thinking_trace_stripped and not thinking_enabled

    debug_note: str | None = None
    if thinking_trace_stripped:
        debug_note = "thinking_trace_stripped=true"
        if unexpected_thinking_trace:
            debug_note += "; unexpected_thinking_trace=true"

    return ThinkingTraceInspection(
        raw_text=raw_text,
        stripped_text=stripped_text,
        think_block_count=think_block_count,
        thinking_enabled=thinking_enabled,
        thinking_trace_stripped=thinking_trace_stripped,
        unexpected_thinking_trace=unexpected_thinking_trace,
        debug_note=debug_note,
    )


def thinking_trace_metadata(inspection: ThinkingTraceInspection) -> dict[str, Any]:
    return {
        "thinking_enabled": inspection.thinking_enabled,
        "think_block_count": inspection.think_block_count,
        "thinking_trace_stripped": inspection.thinking_trace_stripped,
        "unexpected_thinking_trace": inspection.unexpected_thinking_trace,
        "debug_note": inspection.debug_note,
    }


def build_chat_template_kwargs(
    apply_chat_template_method: Any,
    *,
    thinking_enabled: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    support = inspect_apply_chat_template_argument_support(
        apply_chat_template_method,
        "enable_thinking",
    )
    if not thinking_enabled and support.supported:
        kwargs["enable_thinking"] = False
    return kwargs


def inspect_apply_chat_template_argument_support(
    method: Any,
    argument_name: str,
) -> ChatTemplateArgumentSupport:
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return ChatTemplateArgumentSupport(
            argument_name=argument_name,
            supported=False,
            supported_via_variadic_kwargs=False,
        )

    parameters = signature.parameters.values()
    supported_via_variadic_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    supported = argument_name in signature.parameters or supported_via_variadic_kwargs
    return ChatTemplateArgumentSupport(
        argument_name=argument_name,
        supported=supported,
        supported_via_variadic_kwargs=supported_via_variadic_kwargs,
    )
