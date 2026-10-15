#!/usr/bin/env python3
"""Render and audit the backend-independent MAIDE-UP generation protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path
from string import Formatter
from typing import Any, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RENDERER_VERSION = "maideup_generation_prompt_renderer_v1"
EXPECTED_TOTAL = 9985
EXPECTED_RENDER_TOTAL = 49925
CONFIG_RELATIVE_PATHS = (
    "configs/generation/prompt_protocol_v1.json",
    "configs/generation/prompt_rendering_rules_v1.json",
    "configs/generation/decoding_config_v1.json",
)
SNAPSHOT_RELATIVE_PATH = (
    "reports/maideup_multigen_v1/generation_prompt_snapshots_v1.json"
)
AUDIT_RELATIVE_PATH = (
    "reports/maideup_multigen_v1/generation_protocol_v1_audit.json"
)
MANIFEST_RELATIVE_PATH = (
    "data/manifests/maideup_multigen_v1/generation_protocol_v1_manifest.json"
)
CHECKSUM_RELATIVE_PATH = (
    "data/manifests/maideup_multigen_v1/generation_protocol_v1.sha256"
)
HUMAN_PATH = "data/validated/maideup_multigen_v1/human_reviews_v1.jsonl"
LENGTH_PATH = (
    "data/validated/maideup_multigen_v1/human_review_lengths_v1.jsonl"
)
SPLIT_PATH = "data/validated/maideup_multigen_v1/human_review_splits_v1.jsonl"
EXEMPLAR_PATH = (
    "data/validated/maideup_multigen_v1/human_review_exemplars_v1.jsonl"
)
REGISTRY_PATH = "configs/generation/model_registry_v1.yaml"
FINGERPRINT_PATH = (
    "data/manifests/maideup_multigen_v1/model_fingerprints_v1.json"
)
FINGERPRINT_CHECKSUM_PATH = (
    "data/manifests/maideup_multigen_v1/model_fingerprints_v1.sha256"
)
UPSTREAM_PATHS = (
    REGISTRY_PATH,
    FINGERPRINT_PATH,
    FINGERPRINT_CHECKSUM_PATH,
    HUMAN_PATH,
    LENGTH_PATH,
    SPLIT_PATH,
    EXEMPLAR_PATH,
    "data/manifests/maideup_multigen_v1/human_reviews_v1_manifest.json",
    "data/manifests/maideup_multigen_v1/human_reviews_v1.sha256",
    "reports/maideup_multigen_v1/human_reviews_v1_audit.json",
    "data/manifests/maideup_multigen_v1/human_review_lengths_v1_manifest.json",
    "data/manifests/maideup_multigen_v1/human_review_lengths_v1.sha256",
    "reports/maideup_multigen_v1/human_review_lengths_v1_audit.json",
    "data/manifests/maideup_multigen_v1/human_review_splits_v1_manifest.json",
    "data/manifests/maideup_multigen_v1/human_review_splits_v1.sha256",
    "reports/maideup_multigen_v1/human_review_splits_v1_audit.json",
    "data/manifests/maideup_multigen_v1/human_review_exemplars_v1_manifest.json",
    "data/manifests/maideup_multigen_v1/human_review_exemplars_v1.sha256",
    "reports/maideup_multigen_v1/human_review_exemplars_v1_audit.json",
)
BACKEND_KEYS = (
    "aya_expanse_8b",
    "command_r7b",
    "gemma3_12b",
    "llama31_8b_instruct",
    "ministral_8b",
    "qwen35_9b",
)
LANGUAGES = (
    "Chinese",
    "English",
    "French",
    "German",
    "Italian",
    "Korean",
    "Romanian",
    "Russian",
    "Spanish",
    "Turkish",
)
SENTIMENTS = ("POS", "NEG")
SECTION_PATTERNS = ("both_present", "upside_only", "downside_only")
LENGTH_MODES = (
    "no_explicit_length",
    "exact_sentence_count",
    "narrow_symmetric",
    "proportional_20pct",
    "p99_capped_narrow",
)
OUTPUT_KEYS = ("Upside_Review", "Downside_Review")
SHARED_DECODING_KEYS = (
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "max_new_tokens",
    "repetition_penalty",
    "num_beams",
    "min_new_tokens",
    "use_cache",
)
MODEL_NATIVE_KEYS = (
    "eos_token_id",
    "bos_token_id",
    "pad_token_id",
    "tokenizer",
    "processor",
    "chat_template",
    "dtype",
    "attention_implementation",
    "device_placement",
)
PROHIBITED_MODEL_FIELDS = (
    "source_human_review_score",
    "review_score",
    "Review_Score",
    "score_derived_sentiment",
    "sentiment_disagreement",
    "generated_review_score",
    "source_data_row_index",
    "source row index",
    "human_review_id",
    "review_id",
    "split",
    "split_label",
)

EXPECTED_PROTOCOL = {
    "prompt_version": "maideup_multigen_english_fewshot_v1",
    "prompt_language": "English",
    "system_prompt": "You write realistic first-person hotel reviews.\n\nFollow the user's requested output language, hotel, city, overall sentiment, section structure, and any target-length guidance. Write naturally and fluently in the requested language, as a traveler describing one plausible hotel stay.\n\nDo not rely on or claim external knowledge about the named property. Use the examples only to understand the task, level of detail, and output format. Do not copy their wording, incidents, or property-specific details.\n\nReturn exactly one valid JSON object with exactly these two keys, in this order: \"Upside_Review\" and \"Downside_Review\".\n\nEach value must be either a non-empty JSON string or null, according to the requested section structure. Do not include a review score, markdown, explanations, reasoning, metadata, or any additional keys.",
    "user_prompt_template": "Write one hotel review using the following specifications:\n\nOutput language: {output_language}\nHotel name: {hotel_name}\nCity: {city_name}\nOverall sentiment: {requested_sentiment_instruction}\nRequired section structure: {section_pattern_instruction}\n{optional_length_instruction}\n\nWrite a plausible first-person account of one stay. Use ordinary, realistic details that are consistent with the requested overall sentiment. Do not copy wording or specific details from the examples.\n\nReturn only the required JSON object.",
    "fewshot": {
        "enabled": True,
        "k": 2,
        "use_frozen_exemplar_assignments": True,
        "include_scores": False,
        "include_length_instruction": False,
    },
    "output_schema": {
        "Upside_Review": "string_or_null",
        "Downside_Review": "string_or_null",
    },
    "length_policy": "runtime_configurable",
    "generated_review_score": None,
}
EXPECTED_DECODING = {
    "decoding_config_id": "maideup_multigen_shared_sampling_v1",
    "do_sample": True,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 0,
    "max_new_tokens": 1024,
    "repetition_penalty": 1.0,
    "num_beams": 1,
    "min_new_tokens": 0,
    "use_cache": True,
}
EXPECTED_SENTIMENT_INSTRUCTIONS = {
    "POS": "Positive overall. The favorable aspects should outweigh any drawbacks. If a downside section is required, it may contain a limited or minor criticism without changing the overall positive experience.",
    "NEG": "Negative overall. The unfavorable aspects should outweigh any favorable points. If an upside section is required, it may contain a limited positive observation without changing the overall negative experience.",
}
EXPECTED_SECTION_INSTRUCTIONS = {
    "both_present": 'Set both "Upside_Review" and "Downside_Review" to non-empty strings. Use "Upside_Review" for favorable aspects and "Downside_Review" for unfavorable aspects.',
    "upside_only": 'Set "Upside_Review" to a non-empty string and set "Downside_Review" to null. Because only one section is requested, the non-null field must contain the complete review and reflect the requested overall sentiment.',
    "downside_only": 'Set "Upside_Review" to null and set "Downside_Review" to a non-empty string. Because only one section is requested, the non-null field must contain the complete review and reflect the requested overall sentiment.',
}


class ProtocolError(ValueError):
    """A frozen protocol or rendering invariant failed."""


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def bundle_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=False
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"cannot parse JSON {path}: {exc}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ProtocolError(f"{path}:{line_number}: expected object")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"cannot parse JSONL {path}: {exc}") from exc
    return rows


def _require_exact(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ProtocolError(f"{label} differs from frozen approved value")


def validate_configs(
    protocol: Mapping[str, Any],
    rules: Mapping[str, Any],
    decoding: Mapping[str, Any],
) -> None:
    _require_exact("prompt protocol", protocol, EXPECTED_PROTOCOL)
    _require_exact("shared decoding configuration", decoding, EXPECTED_DECODING)
    expected_rule_keys = {
        "candidate_length_modes",
        "candidate_policy_status",
        "language_names",
        "required_sentiment_section_audit_cells",
        "section_pattern_instructions",
        "sentiment_instructions",
        "single_section_semantics",
        "version",
    }
    if set(rules) != expected_rule_keys:
        raise ProtocolError("rendering rules contain missing or unknown fields")
    _require_exact("language names", rules["language_names"], list(LANGUAGES))
    _require_exact(
        "sentiment instructions",
        rules["sentiment_instructions"],
        EXPECTED_SENTIMENT_INSTRUCTIONS,
    )
    _require_exact(
        "section-pattern instructions",
        rules["section_pattern_instructions"],
        EXPECTED_SECTION_INSTRUCTIONS,
    )
    if tuple(rules["candidate_length_modes"]) != (
        "exact_sentence_count",
        "narrow_symmetric",
        "no_explicit_length",
        "p99_capped_narrow",
        "proportional_20pct",
    ):
        raise ProtocolError("candidate length mode set/order differs")
    if {
        item["status"] for item in rules["candidate_length_modes"].values()
    } != {"analysis_only_pilot_candidate"}:
        raise ProtocolError("length modes must all be pilot candidates")
    if "structural containers" not in rules["single_section_semantics"]:
        raise ProtocolError("single-section structural-container rule missing")
    fields = {
        field_name
        for _, field_name, _, _ in Formatter().parse(
            str(protocol["user_prompt_template"])
        )
        if field_name
    }
    if fields != {
        "output_language",
        "hotel_name",
        "city_name",
        "requested_sentiment_instruction",
        "section_pattern_instruction",
        "optional_length_instruction",
    }:
        raise ProtocolError("user template slots differ from approved set")


def load_configs(root: Path = PROJECT_ROOT) -> tuple[dict[str, Any], ...]:
    values = tuple(load_json(root / path) for path in CONFIG_RELATIVE_PATHS)
    validate_configs(*values)
    return values


def _validate_checksum_file(
    root: Path, checksum_path: str, target_relative_path: str | None = None
) -> None:
    path = root / checksum_path
    parts = path.read_text(encoding="ascii").strip().split()
    if len(parts) != 2:
        raise ProtocolError(f"malformed checksum file: {checksum_path}")
    target = (
        root / target_relative_path
        if target_relative_path is not None
        else path.parent / parts[1]
    )
    if not target.is_file() or sha256_file(target) != parts[0]:
        raise ProtocolError(f"checksum mismatch: {checksum_path}")


def verify_upstream(root: Path = PROJECT_ROOT) -> dict[str, str]:
    for relative in UPSTREAM_PATHS:
        if not (root / relative).is_file():
            raise ProtocolError(f"missing frozen upstream artifact: {relative}")
    checksum_targets = (
        (FINGERPRINT_CHECKSUM_PATH, FINGERPRINT_PATH),
        (
            "data/manifests/maideup_multigen_v1/human_reviews_v1.sha256",
            HUMAN_PATH,
        ),
        (
            "data/manifests/maideup_multigen_v1/human_review_lengths_v1.sha256",
            LENGTH_PATH,
        ),
        (
            "data/manifests/maideup_multigen_v1/human_review_splits_v1.sha256",
            SPLIT_PATH,
        ),
        (
            "data/manifests/maideup_multigen_v1/human_review_exemplars_v1.sha256",
            EXEMPLAR_PATH,
        ),
    )
    for checksum, target in checksum_targets:
        _validate_checksum_file(root, checksum, target)
    manifest_specs = (
        ("human_reviews_v1_manifest.json", "normalized_dataset", HUMAN_PATH),
        (
            "human_review_lengths_v1_manifest.json",
            "output_annotation",
            LENGTH_PATH,
        ),
        ("human_review_splits_v1_manifest.json", "output", SPLIT_PATH),
        ("human_review_exemplars_v1_manifest.json", "output", EXEMPLAR_PATH),
    )
    manifest_root = root / "data/manifests/maideup_multigen_v1"
    for filename, record_key, relative in manifest_specs:
        manifest = load_json(manifest_root / filename)
        record = manifest[record_key]
        if record["relative_path"] != relative:
            raise ProtocolError(f"{filename}: frozen path mismatch")
        target = root / relative
        if record["sha256"] != sha256_file(target):
            raise ProtocolError(f"{filename}: frozen artifact hash mismatch")
        if record["size_bytes"] != target.stat().st_size:
            raise ProtocolError(f"{filename}: frozen artifact size mismatch")
        audit = manifest.get("audit")
        if audit is not None:
            audit_path = root / audit["relative_path"]
            if (
                audit["sha256"] != sha256_file(audit_path)
                or audit["size_bytes"] != audit_path.stat().st_size
            ):
                raise ProtocolError(f"{filename}: audit integrity mismatch")
    fingerprints = load_json(root / FINGERPRINT_PATH)
    _require_exact(
        "approved fingerprint backend keys",
        fingerprints["approved_backend_keys"],
        list(BACKEND_KEYS),
    )
    recorded = sorted(item["backend_key"] for item in fingerprints["models"])
    _require_exact("fingerprinted backend keys", recorded, list(BACKEND_KEYS))
    registry_text = (root / REGISTRY_PATH).read_text(encoding="utf-8")
    registry_keys = sorted(
        line.split(":", 1)[1].strip()
        for line in registry_text.splitlines()
        if line.strip().startswith("- backend_key:")
    )
    _require_exact("registry backend keys", registry_keys, list(BACKEND_KEYS))
    return {relative: sha256_file(root / relative) for relative in UPSTREAM_PATHS}


def load_records(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    human_rows = read_jsonl(root / HUMAN_PATH)
    length_rows = read_jsonl(root / LENGTH_PATH)
    split_rows = read_jsonl(root / SPLIT_PATH)
    exemplar_rows = read_jsonl(root / EXEMPLAR_PATH)
    if not all(
        len(rows) == EXPECTED_TOTAL
        for rows in (human_rows, length_rows, split_rows, exemplar_rows)
    ):
        raise ProtocolError("frozen upstream row count is not 9,985")
    humans = {row["human_review_id"]: row for row in human_rows}
    lengths = {row["human_review_id"]: row for row in length_rows}
    splits = {row["human_review_id"]: row for row in split_rows}
    exemplars = {row["human_review_id"]: row for row in exemplar_rows}
    if not (
        len(humans)
        == len(lengths)
        == len(splits)
        == len(exemplars)
        == EXPECTED_TOTAL
    ):
        raise ProtocolError("duplicate or unmatched frozen review IDs")
    if set(humans) != set(lengths) or set(humans) != set(splits) or set(
        humans
    ) != set(exemplars):
        raise ProtocolError("upstream review ID sets differ")
    for review_id in humans:
        human = humans[review_id]
        length = lengths[review_id]
        split = splits[review_id]
        pair = exemplars[review_id]
        for field in ("language", "language_code", "sentiment"):
            values = {human[field], length[field], split[field], pair[field]}
            if len(values) != 1:
                raise ProtocolError(f"{review_id}: upstream {field} mismatch")
        if split["section_pattern"] != length["section_pattern"]:
            raise ProtocolError(f"{review_id}: section pattern mismatch")
        for exemplar_key in ("exemplar_1_id", "exemplar_2_id"):
            exemplar_id = pair[exemplar_key]
            if exemplar_id not in humans or exemplar_id == review_id:
                raise ProtocolError(f"{review_id}: invalid frozen exemplar")
    return {
        "humans": humans,
        "human_rows": human_rows,
        "lengths": lengths,
        "splits": splits,
        "exemplars": exemplars,
    }


def resolve_length_instruction(mode: str, n: int) -> str:
    if mode not in LENGTH_MODES:
        raise ProtocolError(f"unknown candidate length mode: {mode}")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ProtocolError("source sentence count must be a positive integer")
    if mode == "no_explicit_length":
        return ""
    if mode == "exact_sentence_count":
        return (
            f"Use exactly {n} sentences or short sentence-like review fragments "
            "in total across the non-null sections."
        )
    effective_n = min(n, 17) if mode == "p99_capped_narrow" else n
    if mode == "proportional_20pct":
        tolerance = max(1, math.ceil(0.20 * n))
    else:
        tolerance = 1
    lower = max(1, effective_n - tolerance)
    upper = effective_n + tolerance
    return (
        f"Use between {lower} and {upper} sentences or short sentence-like "
        "review fragments in total across the non-null sections."
    )


def _safe_dynamic(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProtocolError(f"{label} must be a non-empty string")
    if "\r" in value or "\n" in value or any(
        ord(character) < 32 and character != "\t" for character in value
    ):
        raise ProtocolError(f"{label} contains a template-structure control")
    return value


def render_user_prompt(
    protocol: Mapping[str, Any],
    rules: Mapping[str, Any],
    *,
    output_language: str,
    hotel_name: str,
    city_name: str,
    sentiment: str,
    section_pattern: str,
    length_instruction: str = "",
) -> str:
    if output_language not in LANGUAGES:
        raise ProtocolError(f"unknown output language: {output_language}")
    if sentiment not in SENTIMENTS:
        raise ProtocolError(f"unknown sentiment: {sentiment}")
    if section_pattern not in SECTION_PATTERNS:
        raise ProtocolError(f"unknown section pattern: {section_pattern}")
    hotel = _safe_dynamic(hotel_name, "hotel name")
    city = _safe_dynamic(city_name, "city name")
    if length_instruction and (
        "\r" in length_instruction or "\n" in length_instruction
    ):
        raise ProtocolError("length instruction contains a newline")
    return str(protocol["user_prompt_template"]).format(
        output_language=output_language,
        hotel_name=hotel,
        city_name=city,
        requested_sentiment_instruction=rules["sentiment_instructions"][
            sentiment
        ],
        section_pattern_instruction=rules["section_pattern_instructions"][
            section_pattern
        ],
        optional_length_instruction=length_instruction,
    )


def exemplar_assistant_payload(human: Mapping[str, Any]) -> str:
    payload = OrderedDict(
        (
            ("Upside_Review", human["upside_review"]),
            ("Downside_Review", human["downside_review"]),
        )
    )
    for key, value in payload.items():
        if value is not None and (not isinstance(value, str) or not value):
            raise ProtocolError(f"invalid exemplar section {key}")
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=False
    )


def render_messages(
    review_id: str,
    length_mode: str,
    records: Mapping[str, Any],
    protocol: Mapping[str, Any],
    rules: Mapping[str, Any],
) -> list[dict[str, str]]:
    try:
        target = records["humans"][review_id]
        length = records["lengths"][review_id]
        pair = records["exemplars"][review_id]
    except KeyError as exc:
        raise ProtocolError(f"unknown target review ID: {review_id}") from exc
    messages = [{"role": "system", "content": protocol["system_prompt"]}]
    for pair_key in ("exemplar_1_id", "exemplar_2_id"):
        exemplar_id = pair[pair_key]
        exemplar = records["humans"][exemplar_id]
        exemplar_length = records["lengths"][exemplar_id]
        messages.extend(
            (
                {
                    "role": "user",
                    "content": render_user_prompt(
                        protocol,
                        rules,
                        output_language=exemplar["language"],
                        hotel_name=exemplar["hotel_name"],
                        city_name=exemplar["city_name"],
                        sentiment=exemplar["sentiment"],
                        section_pattern=exemplar_length["section_pattern"],
                    ),
                },
                {
                    "role": "assistant",
                    "content": exemplar_assistant_payload(exemplar),
                },
            )
        )
    messages.append(
        {
            "role": "user",
            "content": render_user_prompt(
                protocol,
                rules,
                output_language=target["language"],
                hotel_name=target["hotel_name"],
                city_name=target["city_name"],
                sentiment=target["sentiment"],
                section_pattern=length["section_pattern"],
                length_instruction=resolve_length_instruction(
                    length_mode, length["combined_sentence_count"]
                ),
            ),
        }
    )
    validate_message_bundle(messages)
    return messages


def validate_message_bundle(messages: Sequence[Mapping[str, str]]) -> None:
    if [message.get("role") for message in messages] != [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]:
        raise ProtocolError("message roles/order differ from frozen protocol")
    for message in messages:
        if set(message) != {"role", "content"}:
            raise ProtocolError("model-facing message contains metadata")
        if not isinstance(message["content"], str):
            raise ProtocolError("message content must be a string")
    for index in (2, 4):
        payload = json.loads(messages[index]["content"], object_pairs_hook=list)
        if [key for key, _ in payload] != list(OUTPUT_KEYS):
            raise ProtocolError("assistant exemplar output keys/order invalid")
    serialized = bundle_json_bytes(messages).decode("utf-8")
    hits = scan_prohibited_fields(serialized)
    if hits:
        raise ProtocolError(
            "prohibited model-facing metadata present: " + ", ".join(hits)
        )


def scan_prohibited_fields(serialized: str) -> list[str]:
    """Find prohibited metadata keys without rejecting legitimate prose values."""
    hits: list[str] = []
    for field in PROHIBITED_MODEL_FIELDS:
        quoted_key = json.dumps(field, ensure_ascii=False) + ":"
        escaped_key = json.dumps(quoted_key, ensure_ascii=False)[1:-1]
        if quoted_key in serialized or escaped_key in serialized:
            hits.append(field)
    return hits


def message_bundle_sha256(messages: Sequence[Mapping[str, str]]) -> str:
    return sha256_bytes(bundle_json_bytes(messages))


def _checkpoint_defaults(
    root: Path, fingerprints: Mapping[str, Any]
) -> list[dict[str, Any]]:
    registry_records = {
        record["backend_key"]: record for record in fingerprints["models"]
    }
    result: list[dict[str, Any]] = []
    for backend in BACKEND_KEYS:
        checkpoint = Path(registry_records[backend]["local_path"])
        metadata_path = checkpoint / "generation_config.json"
        differing: dict[str, dict[str, Any]] = {}
        status = "present"
        if metadata_path.is_file():
            local = load_json(metadata_path)
            for key in SHARED_DECODING_KEYS:
                if key in local and local[key] != EXPECTED_DECODING[key]:
                    differing[key] = {
                        "checkpoint_default": local[key],
                        "shared_override": EXPECTED_DECODING[key],
                    }
        else:
            status = "absent"
        result.append(
            {
                "backend_key": backend,
                "differing_shared_defaults_overridden": differing,
                "generation_config_status": status,
                "model_native_fields_excluded": list(MODEL_NATIVE_KEYS),
            }
        )
    return result


def integration_audit(
    records: Mapping[str, Any],
    protocol: Mapping[str, Any],
    rules: Mapping[str, Any],
    decoding: Mapping[str, Any],
) -> dict[str, Any]:
    language_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    cell_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    prohibited_hits: Counter[str] = Counter()
    roles = ("system", "user", "assistant", "user", "assistant", "user")
    render_count = 0
    for review_id in sorted(records["humans"]):
        human = records["humans"][review_id]
        length = records["lengths"][review_id]
        split = records["splits"][review_id]["split"]
        language_counts[human["language"]] += 1
        split_counts[split] += 1
        cell_counts[f"{human['sentiment']} × {length['section_pattern']}"] += 1
        pair = records["exemplars"][review_id]
        for mode in LENGTH_MODES:
            messages = render_messages(
                review_id, mode, records, protocol, rules
            )
            if tuple(message["role"] for message in messages) != roles:
                raise ProtocolError(f"{review_id}: message ordering failed")
            if pair["exemplar_1_id"] == pair["exemplar_2_id"]:
                raise ProtocolError(f"{review_id}: repeated exemplar")
            mode_counts[mode] += 1
            render_count += 1
            serialized = bundle_json_bytes(messages).decode("utf-8")
            for field in scan_prohibited_fields(serialized):
                prohibited_hits[field] += 1
    if render_count != EXPECTED_RENDER_TOTAL:
        raise ProtocolError("integration rendering count mismatch")
    if any(mode_counts[mode] != EXPECTED_TOTAL for mode in LENGTH_MODES):
        raise ProtocolError("candidate mode target coverage mismatch")
    backend_table = [
        {
            "backend_key": backend,
            "candidate_length_mode_source": "shared pilot request",
            "decoding_config_id": decoding["decoding_config_id"],
            "decoding_values": {
                key: decoding[key] for key in SHARED_DECODING_KEYS
            },
            "exemplar_pair_source": EXEMPLAR_PATH,
            "message_content": "backend_independent_identical",
            "output_schema": protocol["output_schema"],
            "prompt_version": protocol["prompt_version"],
            "sampling_override_allowed": False,
        }
        for backend in BACKEND_KEYS
    ]
    return {
        "backend_consistency_table": backend_table,
        "hard_validation_failure_count": 0,
        "prohibited_field_scan_results": {
            "fields_scanned": list(PROHIBITED_MODEL_FIELDS),
            "hit_counts": dict(sorted(prohibited_hits.items())),
            "passed": not prohibited_hits,
        },
        "prompt_language_verification": {
            "prompt_language": "English",
            "protocol_file_count": 1,
            "translated_prompt_files": [],
            "passed": True,
        },
        "render_counts_by_candidate_mode": dict(sorted(mode_counts.items())),
        "render_counts_by_language": dict(sorted(language_counts.items())),
        "render_counts_by_split": dict(sorted(split_counts.items())),
        "sentiment_by_section_pattern_counts": dict(sorted(cell_counts.items())),
    }


def build_snapshots(
    records: Mapping[str, Any],
    protocol: Mapping[str, Any],
    rules: Mapping[str, Any],
) -> dict[str, Any]:
    selected: list[str] = []
    by_cell: dict[tuple[str, str, str], list[str]] = {}
    for review_id in sorted(records["humans"]):
        human = records["humans"][review_id]
        length = records["lengths"][review_id]
        key = (
            human["language"],
            human["sentiment"],
            length["section_pattern"],
        )
        by_cell.setdefault(key, []).append(review_id)
    for language in LANGUAGES:
        for sentiment in SENTIMENTS:
            for section in SECTION_PATTERNS:
                candidates = by_cell.get((language, sentiment, section), [])
                if candidates:
                    selected.append(candidates[0])
    # Add the smallest target whose frozen exemplar payload demonstrates an
    # embedded newline when the cell representatives do not already do so.
    def exemplar_values(target_id: str) -> Iterable[str]:
        pair = records["exemplars"][target_id]
        for pair_key in ("exemplar_1_id", "exemplar_2_id"):
            human = records["humans"][pair[pair_key]]
            for section_key in ("upside_review", "downside_review"):
                value = human[section_key]
                if value is not None:
                    yield value

    if not any(
        "\n" in value for target_id in selected for value in exemplar_values(target_id)
    ):
        newline_target = next(
            target_id
            for target_id in sorted(records["humans"])
            if any("\n" in value for value in exemplar_values(target_id))
        )
        if newline_target not in selected:
            selected.append(newline_target)
    snapshots: list[dict[str, Any]] = []
    for index, review_id in enumerate(selected):
        human = records["humans"][review_id]
        length = records["lengths"][review_id]
        pair = records["exemplars"][review_id]
        mode = LENGTH_MODES[index % len(LENGTH_MODES)]
        messages = render_messages(review_id, mode, records, protocol, rules)
        snapshots.append(
            {
                "candidate_length_mode": mode,
                "exemplar_ids": [
                    pair["exemplar_1_id"],
                    pair["exemplar_2_id"],
                ],
                "human_review_id": review_id,
                "message_bundle_sha256": message_bundle_sha256(messages),
                "messages": messages,
                "output_language": human["language"],
                "requested_sentiment": human["sentiment"],
                "resolved_length_instruction": resolve_length_instruction(
                    mode, length["combined_sentence_count"]
                ),
                "section_pattern": length["section_pattern"],
                "split": records["splits"][review_id]["split"],
            }
        )
    return {
        "schema_version": "maideup_generation_prompt_snapshots_v1",
        "selection_rule": (
            "For each output language in frozen language order, then POS and NEG, "
            "then both_present, upside_only, and downside_only, select the "
            "lexicographically smallest human_review_id when that cell exists; "
            "if those cell representatives do not contain an embedded newline "
            "in either frozen exemplar payload, append the lexicographically "
            "smallest target whose frozen exemplar pair does; assign candidate "
            "modes cyclically in frozen candidate order."
        ),
        "snapshots": snapshots,
    }


def _snapshot_coverage(snapshots: Mapping[str, Any]) -> dict[str, Any]:
    rows = snapshots["snapshots"]
    exemplar_values: list[str] = []
    target_properties: list[str] = []
    for row in rows:
        for index in (2, 4):
            payload = json.loads(row["messages"][index]["content"])
            exemplar_values.extend(
                value for value in payload.values() if value is not None
            )
        target_lines = row["messages"][-1]["content"].splitlines()
        target_properties.extend(
            line.split(": ", 1)[1]
            for line in target_lines
            if line.startswith(("Hotel name: ", "City: "))
        )
    exemplar_text = "".join(exemplar_values)
    return {
        "candidate_length_modes": sorted(
            {row["candidate_length_mode"] for row in rows}
        ),
        "languages": sorted({row["output_language"] for row in rows}),
        "section_patterns": sorted({row["section_pattern"] for row in rows}),
        "sentiments": sorted({row["requested_sentiment"] for row in rows}),
        "snapshot_count": len(rows),
        "unicode_present": any(
            ord(character) > 127 for character in exemplar_text
        ),
        "embedded_newline_present": "\n" in exemplar_text,
        "quote_present": '"' in exemplar_text,
        "comma_present": "," in exemplar_text,
        "punctuated_hotel_or_city_present": any(
            not character.isalnum() and not character.isspace()
            for value in target_properties
            for character in value
        ),
        "requested_scripts_present": {
            "Chinese": "Chinese" in {row["output_language"] for row in rows},
            "Korean": "Korean" in {row["output_language"] for row in rows},
            "Russian": "Russian" in {row["output_language"] for row in rows},
            "Latin_script": any(
                row["output_language"]
                in {
                    "English",
                    "French",
                    "German",
                    "Italian",
                    "Romanian",
                    "Spanish",
                    "Turkish",
                }
                for row in rows
            ),
        },
    }


def build_generated_artifacts(root: Path = PROJECT_ROOT) -> dict[str, bytes]:
    protocol, rules, decoding = load_configs(root)
    upstream_hashes = verify_upstream(root)
    records = load_records(root)
    integration = integration_audit(records, protocol, rules, decoding)
    snapshots = build_snapshots(records, protocol, rules)
    snapshot_bytes = canonical_json_bytes(snapshots)
    fingerprints = load_json(root / FINGERPRINT_PATH)
    audit = {
        **integration,
        "checkpoint_generation_defaults_overridden": _checkpoint_defaults(
            root, fingerprints
        ),
        "schema_version": "maideup_generation_protocol_audit_v1",
        "snapshot_coverage": _snapshot_coverage(snapshots),
        "warnings": [
            "Candidate length modes are pilot candidates; no winner is selected.",
            "Checkpoint sampling defaults must be explicitly overridden by the future runner.",
        ],
    }
    audit_bytes = canonical_json_bytes(audit)
    config_hashes = {
        path: sha256_file(root / path) for path in CONFIG_RELATIVE_PATHS
    }
    manifest = {
        "allowed_length_candidates": list(LENGTH_MODES),
        "allowed_output_schema": protocol["output_schema"],
        "approved_backend_keys": list(BACKEND_KEYS),
        "configuration_sha256": config_hashes,
        "decoding_config_id": decoding["decoding_config_id"],
        "prompt_version": protocol["prompt_version"],
        "renderer_version": RENDERER_VERSION,
        "schema_version": "maideup_generation_protocol_manifest_v1",
        "snapshot": {
            "relative_path": SNAPSHOT_RELATIVE_PATH,
            "sha256": sha256_bytes(snapshot_bytes),
            "size_bytes": len(snapshot_bytes),
        },
        "upstream_artifact_sha256": dict(sorted(upstream_hashes.items())),
    }
    manifest_bytes = canonical_json_bytes(manifest)
    checksum_bytes = (
        f"{sha256_bytes(manifest_bytes)}  "
        f"{Path(MANIFEST_RELATIVE_PATH).name}\n"
    ).encode("ascii")
    return {
        SNAPSHOT_RELATIVE_PATH: snapshot_bytes,
        AUDIT_RELATIVE_PATH: audit_bytes,
        MANIFEST_RELATIVE_PATH: manifest_bytes,
        CHECKSUM_RELATIVE_PATH: checksum_bytes,
    }


def atomic_write_artifacts(
    root: Path, artifacts: Mapping[str, bytes], *, overwrite: bool
) -> None:
    targets = {root / relative: content for relative, content in artifacts.items()}
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        raise ProtocolError(
            "refusing to overwrite existing artifact: "
            + ", ".join(str(path) for path in existing)
        )
    temporary: dict[Path, Path] = {}
    backups: dict[Path, bytes] = {}
    committed: list[Path] = []
    try:
        for target, content in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backups[target] = target.read_bytes()
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{target.name}.", dir=target.parent
            )
            temporary_path = Path(temporary_name)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            temporary[target] = temporary_path
        for target, temporary_path in temporary.items():
            os.replace(temporary_path, target)
            committed.append(target)
    except Exception:
        for target in committed:
            if target in backups:
                target.write_bytes(backups[target])
            elif target.exists():
                target.unlink()
        raise
    finally:
        for temporary_path in temporary.values():
            if temporary_path.exists():
                temporary_path.unlink()


def create_outputs(
    root: Path = PROJECT_ROOT, *, output_root: Path | None = None, overwrite: bool
) -> None:
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise ProtocolError("PYTHONDONTWRITEBYTECODE must be set to 1")
    destination = output_root or root
    artifacts = build_generated_artifacts(root)
    if output_root is not None and output_root != root:
        for relative in CONFIG_RELATIVE_PATHS:
            artifacts[relative] = (root / relative).read_bytes()
    atomic_write_artifacts(destination, artifacts, overwrite=overwrite)


def verify_outputs(root: Path = PROJECT_ROOT) -> None:
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise ProtocolError("PYTHONDONTWRITEBYTECODE must be set to 1")
    expected = build_generated_artifacts(root)
    for relative, content in expected.items():
        path = root / relative
        if not path.is_file() or path.read_bytes() != content:
            raise ProtocolError(f"generated protocol artifact mismatch: {relative}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--root", type=Path, default=PROJECT_ROOT)
    create.add_argument("--output-root", type=Path)
    create.add_argument("--overwrite", action="store_true")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args(argv)
    try:
        if args.mode == "create":
            create_outputs(
                args.root,
                output_root=args.output_root,
                overwrite=args.overwrite,
            )
            print("generation protocol created, 0 failed")
        else:
            verify_outputs(args.root)
            print("generation protocol verified, 0 failed")
    except (ProtocolError, OSError, KeyError, TypeError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
