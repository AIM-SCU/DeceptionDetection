#!/usr/bin/env python3
"""Source-blind, weight-free primitives for the primary pairwise protocol."""

import hashlib
import json
import re
from pathlib import Path

EXPERIMENT_ID = "MAIDEUP_PAIRWISE_PRIMARY_V1"
ROOT_SEED = 9043916140201550164
PROMPT_ID = "maideup_pairwise_primary_prompt_v1"
PARSER_ID = "maideup_pairwise_primary_parser_v1"
DECODING_ID = "maideup_pairwise_primary_decoding_v1"
RUNTIME_ID = "maideup_pairwise_primary_runtime_v1"
EXECUTION_SCHEMA = "maideup_pairwise_primary_execution_trial_v1"
SCIENTIFIC_SCHEMA = "maideup_pairwise_primary_scientific_trial_v1"
BLIND_SCHEMA = "maideup_pairwise_primary_blind_review_v1"
PROMPT_SHA = "2d0b58b31cb65c7b2bc785b34fa0f70f5aaf947c59f59b3e640961cb87532d6f"
CONFIG = Path(__file__).resolve().parents[1] / "configs/judge/maideup_pairwise_primary_v1"
LANGUAGES = frozenset(("German", "English", "Spanish", "French", "Italian",
                       "Korean", "Romanian", "Russian", "Turkish", "Chinese"))
GENERATION_KWARGS = {"do_sample": True, "temperature": 1.0, "top_p": 1.0,
                     "top_k": 0, "num_beams": 1, "max_new_tokens": 64,
                     "num_return_sequences": 1}
PASSES = (("P1_O1R1", "O1R1", "O1", "R1"),
          ("P2_O2R1", "O2R1", "O2", "R1"),
          ("P3_O1R2", "O1R2", "O1", "R2"),
          ("P4_O1R3", "O1R3", "O1", "R3"))
EXECUTION_FIELDS = frozenset((
    "schema_version", "experiment_id", "trial_id", "pair_id", "pass_id",
    "pass_order", "orientation", "repeat_id", "language",
    "review_A_blind_key", "review_A_rendered_review_sha256",
    "review_B_blind_key", "review_B_rendered_review_sha256", "decoding_seed",
    "user_content_sha256", "messages_sha256", "prompt_contract_id",
    "decoding_contract_id", "runtime_contract_id"))
BLIND_FIELDS = frozenset(("schema_version", "experiment_id", "blind_review_key",
                          "rendered_review_text", "rendered_review_sha256"))
HEX = re.compile(r"[0-9a-f]{64}\Z")
BLIND_KEY = re.compile(r"blind_review_[0-9a-f]{64}\Z")


class ProtocolError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def template_text():
    raw = (CONFIG / "primary_prompt_v1.txt").read_bytes()
    require(len(raw) == 830 and hashlib.sha256(raw).hexdigest() == PROMPT_SHA,
            "frozen prompt bytes differ")
    return raw.decode("utf-8")


def render_messages(language, review_A_text, review_B_text):
    """Only these three textual inputs can cross the model-visible boundary.

    A single format pass never interprets braces in inserted review strings.
    """
    require(language in LANGUAGES, "noncanonical language")
    require(type(review_A_text) is str and type(review_B_text) is str, "review is not text")
    content = template_text().format(LANGUAGE=language, REVIEW_A=review_A_text,
                                     REVIEW_B=review_B_text)
    return [{"role": "user", "content": content}]


def prompt_hashes(messages):
    require(type(messages) is list and len(messages) == 1, "one message required")
    require(list(messages[0]) == ["role", "content"] and messages[0]["role"] == "user",
            "one user role required")
    require(type(messages[0]["content"]) is str, "content is not text")
    return text_sha(messages[0]["content"]), text_sha(compact_json(messages))


def blind_review_key(pair_id, source_record_id):
    return "blind_review_" + text_sha(
        f"{EXPERIMENT_ID}|{ROOT_SEED}|BLIND_REVIEW_KEY|{pair_id}|{source_record_id}")


def _unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ProtocolError("non-JSON numeric constant: " + value)


def strict_json(raw):
    require(type(raw) is str, "raw input is not a string")
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ProtocolError(str(exc)) from exc


def parse_response(raw):
    """No stripping, normalization, fences, repair, or semantic reprompt."""
    value = strict_json(raw)
    require(type(value) is dict and set(value) == {"review_A", "review_B"},
            "response must contain exactly review_A and review_B")
    require(all(type(label) is str for label in value.values()), "labels must be strings")
    require(set(value.values()) == {"HUMAN", "AI GENERATED"}, "invalid label assignment")
    return value


def response_record(raw):
    """Preserve the continuation verbatim, including parser-invalid output."""
    require(type(raw) is str, "raw input is not a string")
    try:
        parsed = parse_response(raw)
        return {"raw_output": raw, "status": "model_valid", "parsed_output": parsed}
    except ProtocolError as exc:
        return {"raw_output": raw, "status": "model_invalid",
                "parsed_output": None, "parser_error": str(exc)}


def validate_blind_record(row):
    require(type(row) is dict and set(row) == BLIND_FIELDS, "blind store allowlist")
    require(row["schema_version"] == BLIND_SCHEMA and row["experiment_id"] == EXPERIMENT_ID,
            "blind store identity")
    require(type(row["blind_review_key"]) is str and BLIND_KEY.fullmatch(row["blind_review_key"]),
            "nonopaque blind key")
    require(type(row["rendered_review_text"]) is str, "blind text type")
    require(text_sha(row["rendered_review_text"]) == row["rendered_review_sha256"],
            "blind text hash mismatch")
    return row


def validate_execution_record(row):
    require(type(row) is dict and set(row) == EXECUTION_FIELDS, "execution allowlist")
    require(row["schema_version"] == EXECUTION_SCHEMA and row["experiment_id"] == EXPERIMENT_ID,
            "execution identity")
    require(row["prompt_contract_id"] == PROMPT_ID and row["decoding_contract_id"] == DECODING_ID
            and row["runtime_contract_id"] == RUNTIME_ID, "execution contract identity")
    require(type(row["pass_order"]) is int and 1 <= row["pass_order"] <= 4, "pass order")
    pass_id, suffix, orientation, repeat = PASSES[row["pass_order"] - 1]
    require((row["pass_id"], row["orientation"], row["repeat_id"]) == (pass_id, orientation, repeat),
            "pass identity")
    require(type(row["pair_id"]) is str and row["pair_id"].startswith("pairwise_primary_v1::")
            and row["trial_id"] == row["pair_id"] + "::" + suffix, "trial identity")
    require(row["language"] in LANGUAGES, "execution language")
    require(type(row["decoding_seed"]) is int and 0 <= row["decoding_seed"] < 2**63, "seed type/range")
    for side in ("A", "B"):
        key = row[f"review_{side}_blind_key"]
        require(type(key) is str and BLIND_KEY.fullmatch(key), "execution blind key")
    require(row["review_A_blind_key"] != row["review_B_blind_key"], "review identity collision")
    for field in ("review_A_rendered_review_sha256", "review_B_rendered_review_sha256",
                  "user_content_sha256", "messages_sha256"):
        require(type(row[field]) is str and HEX.fullmatch(row[field]), "invalid SHA field")
    return row


def messages_for_execution(execution_record, blind_reviews):
    """The future runner needs execution rows and the blind store only."""
    row = validate_execution_record(execution_record)
    texts = []
    for side in ("A", "B"):
        key = row[f"review_{side}_blind_key"]
        require(key in blind_reviews, "unresolved blind key")
        review = validate_blind_record(blind_reviews[key])
        require(review["blind_review_key"] == key, "blind lookup identity")
        require(review["rendered_review_sha256"] == row[f"review_{side}_rendered_review_sha256"],
                "trial/store hash mismatch")
        texts.append(review["rendered_review_text"])
    messages = render_messages(row["language"], *texts)
    require(prompt_hashes(messages) == (row["user_content_sha256"], row["messages_sha256"]),
            "pre-chat prompt hash mismatch")
    return messages


def generation_kwargs(native_eos_token_ids, native_pad_token_id):
    """Candidate kwargs for model.generate; no generation is invoked here.

    The later pairwise runner must use these directly, rather than any historical
    generate wrapper or its decoding configuration. Native EOS/pad are separate
    from the seven frozen sampling values. top_k=0 disables top-k filtering.
    """
    require(type(native_eos_token_ids) is list and native_eos_token_ids
            and all(type(i) is int and i >= 0 for i in native_eos_token_ids), "invalid EOS IDs")
    require(native_pad_token_id is None or
            (type(native_pad_token_id) is int and native_pad_token_id >= 0), "invalid pad ID")
    result = dict(GENERATION_KWARGS, eos_token_id=list(native_eos_token_ids))
    if native_pad_token_id is not None:
        result["pad_token_id"] = native_pad_token_id
    return result
