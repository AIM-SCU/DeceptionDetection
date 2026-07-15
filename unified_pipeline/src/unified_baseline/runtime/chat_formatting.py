from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

from .thinking_policy import (
    build_chat_template_kwargs,
    inspect_apply_chat_template_argument_support,
)


@dataclass(frozen=True, slots=True)
class ChatPromptRenderResult:
    text: str
    used_apply_chat_template: bool
    enable_thinking_supported: bool
    enable_thinking_support_via_variadic_kwargs: bool
    enable_thinking_false_used: bool
    prompt_contains_think: bool


def render_chat_prompt(
    tokenizer: Any,
    chat_messages: Sequence[dict[str, str]],
    *,
    thinking_enabled: bool = False,
) -> str:
    return render_chat_prompt_with_diagnostics(
        tokenizer,
        chat_messages,
        thinking_enabled=thinking_enabled,
    ).text


def render_chat_prompt_with_diagnostics(
    tokenizer: Any,
    chat_messages: Sequence[dict[str, str]],
    *,
    thinking_enabled: bool = False,
) -> ChatPromptRenderResult:
    if hasattr(tokenizer, "apply_chat_template"):
        support = inspect_apply_chat_template_argument_support(
            tokenizer.apply_chat_template,
            "enable_thinking",
        )
        kwargs = build_chat_template_kwargs(
            tokenizer.apply_chat_template,
            thinking_enabled=thinking_enabled,
        )

        try:
            rendered = tokenizer.apply_chat_template(chat_messages, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"Failed to apply chat template: {exc}") from exc
        if isinstance(rendered, str):
            return ChatPromptRenderResult(
                text=rendered,
                used_apply_chat_template=True,
                enable_thinking_supported=support.supported,
                enable_thinking_support_via_variadic_kwargs=support.supported_via_variadic_kwargs,
                enable_thinking_false_used=kwargs.get("enable_thinking") is False,
                prompt_contains_think="<think>" in rendered,
            )

    fallback_rendered = fallback_render_chat_prompt(chat_messages)
    return ChatPromptRenderResult(
        text=fallback_rendered,
        used_apply_chat_template=False,
        enable_thinking_supported=False,
        enable_thinking_support_via_variadic_kwargs=False,
        enable_thinking_false_used=False,
        prompt_contains_think="<think>" in fallback_rendered,
    )


def fallback_render_chat_prompt(chat_messages: Sequence[dict[str, str]]) -> str:
    rendered_lines: list[str] = []
    for message in chat_messages:
        role = message["role"].strip().lower()
        content = message["content"]
        rendered_lines.append(f"{role}:\n{content}")
    rendered_lines.append("assistant:\n")
    return "\n\n".join(rendered_lines)
