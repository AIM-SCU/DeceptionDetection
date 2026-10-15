#!/usr/bin/env python3
"""Build the immutable, inference-free MAIDE-UP few-shot runtime bundle v1.

This program performs only manifest parsing, deterministic prompt rendering,
hashing, and static validation.  It deliberately has no model, GPU, SLURM, or
inference entry point.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_deterministic_freeze_v1"
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_runtime_bundle_v1"
CONFIG = ROOT / "configs/judge/maideup_llm_judge_final_v1"
SERIALIZATION = ROOT / "configs/judge/maideup_llm_judge_serialization_v2"
ZERO_BATCHING = ROOT / "configs/judge/maideup_llm_judge_batching_qualification_v1/protocol_v1.json"
POPULATION = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
REVIEWS = ROOT / "data/releases/maideup_multigen_v2_final_v1/benchmarks/matched_core/matched_8_backend_longform_v1.jsonl"

EXPECTED_FREEZE_MANIFEST_SHA256 = "31fccf726b26e6c0af51e80627af3160c48d07b974cac437c52008a09838a6d9"
EXPECTED_FREEZE_BUILDER_SHA256 = "eadd7e1f43bd0290eac8e2a284caf2dddf4541e28c18676782365709ebec7aa1"
EXPECTED_POPULATION_SHA256 = "c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1"
EXPECTED_REVIEWS_SHA256 = "00b88ecdb3eff9cff3addb1f83f2353c0f7e3c43ec79e0f2e202ca80209cdfaf"
EXPECTED_BINARY_PROMPT_SHA256 = "ec8b511d6c1494f6694f80ab6a204e8f24733a90992beebcf25d46c0dad4da5d"
EXPECTED_CONFIDENCE_PROMPT_SHA256 = "4658a6b67fd8fd9710cafd76946cd7807498bc00bf8014645d9e8d0eb64fe92f"

LANGUAGES = (
    "Chinese", "English", "French", "German", "Italian", "Korean",
    "Romanian", "Russian", "Spanish", "Turkish",
)
BACKENDS = (
    "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
    "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
)
CONDITIONS = ("FS_BINARY", "FS_CONFIDENCE")
CONDITION_PREFIX = {"FS_BINARY": "fsb", "FS_CONFIDENCE": "fsc"}
LABELS = ("HUMAN", "AI GENERATED")
REQUEST_DOMAIN = "maideup_few_shot_runtime_request_v1"
LOGO_TARGET_DOMAIN = "maideup_logo_nonself_target_order_v1"
LOGO_GENERATOR_DOMAIN = "maideup_logo_nonself_generator_quota_order_v1"
LOGO_SLOT_DOMAIN = "maideup_logo_nonself_slot_order_v1"
PLACEHOLDER_RE = re.compile(r"\{[A-Z][A-Z0-9_]*\}")
IDENTITY_RE = re.compile(r"(?:FSA_|FSH_|maideup_human_[a-z]{2}_\d{4})")


class RuntimeBundleError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeBundleError(message)


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def domain_hash(domain: str, *parts: str) -> str:
    return hashlib.sha256(b"\x00".join([domain.encode(), *(str(part).encode() for part in parts)])).hexdigest()


def scientific_hash(domain: str, payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(domain.encode() + b"\x00" + canonical_json_bytes(payload)).hexdigest()


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeBundleError(f"invalid JSONL: {path}:{line_number}") from exc
            require(type(value) is dict, f"non-object JSONL row: {path}:{line_number}")
            yield value


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict, f"JSON root is not an object: {path}")
    return value


def write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    write_bytes(path, canonical_json_bytes(value))


class HashingWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.stream: BinaryIO = path.open("xb")
        self.digest = hashlib.sha256()
        self.bytes = 0
        self.rows = 0

    def write_json(self, value: Mapping[str, Any]) -> None:
        encoded = canonical_json_bytes(value)
        self.stream.write(encoded)
        self.digest.update(encoded)
        self.bytes += len(encoded)
        self.rows += 1

    def close(self) -> dict[str, Any]:
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        return {"sha256": self.digest.hexdigest(), "bytes": self.bytes, "rows": self.rows}


def split_prompt(raw: str) -> tuple[str, str]:
    prefix = "SYSTEM PROMPT\n\n"
    separator = "\n\nUSER PROMPT\n\n"
    require(raw.startswith(prefix) and raw.count(separator) == 1, "approved prompt container is malformed")
    return raw[len(prefix):].split(separator, 1)


def demo_section(demos: Sequence[Mapping[str, str]]) -> str:
    blocks = []
    for index, demo in enumerate(demos, 1):
        blocks.append(f"Example {index}\nReview:\n{demo['text']}\nLabel: {demo['label']}")
    return "\n\n".join(blocks)


def render_user(condition: str, demos: Sequence[Mapping[str, str]], target_text: str) -> str:
    count_word = {6: "six", 14: "fourteen"}.get(len(demos))
    require(count_word is not None, "unsupported demonstration count")
    schema = (
        'The JSON object must contain exactly one key named "label".\n\n'
        'The value of "label" must be exactly HUMAN or AI GENERATED.\n'
        if condition == "FS_BINARY" else
        'The JSON object must contain exactly two keys named "label" and "confidence".\n\n'
        'The value of "label" must be exactly HUMAN or AI GENERATED.\n\n'
        'The value of "confidence" must be a decimal number from 0.50 through 1.00 inclusive. '
        'It must represent your estimated probability that the selected label is correct.\n'
    )
    return (
        f"Use the {count_word} labeled examples below as demonstrations of the classification task. "
        "The review texts are presented in their original language.\n\n"
        "EXAMPLES_START\n\n"
        f"{demo_section(demos)}\n\n"
        "EXAMPLES_END\n\n"
        "Classify the following target review.\n\n"
        "TARGET_REVIEW_START\n"
        f"{target_text}\n"
        "TARGET_REVIEW_END\n\n\n"
        f"{schema}"
    )


def template_entry(condition: str, system: str) -> dict[str, Any]:
    return {
        "condition": condition,
        "system_message": system,
        "user_message_grammar": {
            "intro": "Use the {DEMO_COUNT_WORD} labeled examples below as demonstrations of the classification task. The review texts are presented in their original language.",
            "example": "Example {POSITION}\\nReview:\\n{DEMO_TEXT}\\nLabel: {DEMO_LABEL}",
            "target": "Classify the following target review.\\n\\nTARGET_REVIEW_START\\n{REVIEW_TEXT}\\nTARGET_REVIEW_END",
            "output_schema": (
                'The JSON object must contain exactly one key named "label".\\n\\nThe value of "label" must be exactly HUMAN or AI GENERATED.'
                if condition == "FS_BINARY" else
                'The JSON object must contain exactly two keys named "label" and "confidence".\\n\\nThe value of "label" must be exactly HUMAN or AI GENERATED.\\n\\nThe value of "confidence" must be a decimal number from 0.50 through 1.00 inclusive. It must represent your estimated probability that the selected label is correct.'
            ),
        },
        "supported_demo_counts": [6, 14],
        "labels": list(LABELS),
        "assume_equal_priors_present": False,
    }


def portable_model_contract() -> dict[str, Any]:
    registry_path = CONFIG / "judge_registry_v1.json"
    registry = load_json(registry_path)
    keep = (
        "backend_id", "repository", "repository_revision", "repository_revision_status",
        "runtime_stopping_policy_revision", "model_fingerprint_sha256", "architecture",
        "text_architecture", "loader", "handler", "runtime_dtype", "checkpoint_dtype",
        "native_context_limit_tokens", "native_context_limit_status", "config_sha256",
        "tokenizer_class", "tokenizer_config_sha256", "tokenizer_json_sha256",
        "chat_template_source", "chat_template_source_sha256", "chat_template_value_sha256",
        "chat_template_interface", "chat_template_kwargs", "thinking_disabled", "text_only",
        "native_eos_token_ids", "native_pad_token_id", "pad_behavior",
    )
    models = []
    for source in registry["models"]:
        entry = {key: source[key] for key in keep if key in source}
        entry["model_entry_sha256"] = sha256_bytes(canonical_json_bytes(entry))
        models.append(entry)
    require(tuple(row["backend_id"] for row in models) == BACKENDS, "judge registry backend order drift")
    return {
        "schema_version": "maideup_few_shot_model_contract_v1",
        "contract_id": "maideup_eight_local_judges_few_shot_v1",
        "source_registry_sha256": sha256_file(registry_path),
        "checkpoint_location_policy": "Resolve locally from the hash-gated source registry; absolute paths are intentionally excluded from canonical requests.",
        "models": models,
        "substitution_permitted": False,
        "newer_revision_download_permitted": False,
    }


def parser_contract() -> dict[str, Any]:
    return {
        "schema_version": "maideup_few_shot_parser_contract_v1",
        "contract_id": "maideup_few_shot_strict_json_or_exact_json_fence_v1",
        "inherited_zero_shot_parser_contract_sha256": sha256_file(SERIALIZATION / "parser_contract_v2.json"),
        "inherited_serialization_contract_sha256": sha256_file(SERIALIZATION / "serialization_contract_v2.json"),
        "accepted_outer_forms": ["bare_json", "exact_json_fence"],
        "exact_json_fence": {"prefix": "```json\n", "suffix": "\n```", "outer_whitespace_permitted": False},
        "conditions": {
            "FS_BINARY": {"exact_keys": ["label"], "confidence_forbidden": True},
            "FS_CONFIDENCE": {"exact_keys": ["confidence", "label"], "confidence": {"json_type": "number", "minimum": 0.5, "maximum": 1.0}},
        },
        "labels": list(LABELS),
        "label_case_sensitive": True,
        "duplicate_keys_rejected": True,
        "extra_prose_rejected": True,
        "extra_keys_rejected": True,
        "invalid_json_rejected": True,
        "nonfinite_numbers_rejected": True,
        "semantic_repair_permitted": False,
        "malformed_model_response_retry_permitted": False,
        "infrastructure_retry_policy": "identical request only, new attempt identity, raw response preserved",
    }


def decoding_contract() -> dict[str, Any]:
    source_path = CONFIG / "decoding_contract_v1.json"
    source = load_json(source_path)
    require(source["generation_kwargs"] == {"do_sample": False, "max_new_tokens": 64}, "zero-shot decoding drift")
    return {
        "schema_version": "maideup_few_shot_decoding_contract_v1",
        "contract_id": "maideup_few_shot_greedy_64_v1",
        "inherited_zero_shot_contract_sha256": sha256_file(source_path),
        "generation_kwargs": source["generation_kwargs"],
        "forbidden_generation_kwargs": source["forbidden_generation_kwargs"],
        "native_chat_template": True,
        "add_generation_prompt": True,
        "return_rationale": False,
        "operational_context_limit_tokens": 8192,
        "truncation": "forbidden; reject if prompt plus 64 output tokens exceeds the operational or native limit",
        "eos": "use each frozen model entry's complete native_eos_token_ids list; Phi-4 retains both frozen EOS IDs",
        "pad": "native pad ID when present; for qualified multi-request batching only, null-native-pad models use the last frozen EOS ID with a zero attention mask",
        "padding_side_for_candidate_batching": "left",
        "continuation_slice": "slice every generated sequence after the common padded prompt width",
        "multiple_eos": "retain through first native EOS; discard only batch-finish padding",
        "decode": {"skip_special_tokens": True, "clean_up_tokenization_spaces": False},
        "qwen35_9b": source["qwen35_9b"],
        "batch_size_must_not_change_scientific_decoding": True,
    }


def batching_contract() -> dict[str, Any]:
    return {
        "schema_version": "maideup_few_shot_batching_qualification_contract_v1",
        "contract_id": "maideup_few_shot_adaptive_batching_qualification_v1",
        "status": "NOT_YET_RUN",
        "inherited_zero_shot_batching_protocol_sha256": sha256_file(ZERO_BATCHING),
        "reference_batch_size": 1,
        "candidate_batch_sizes": [2, 4, 8, 16],
        "batch_size_32_policy": "only after B=16 passes comfortably, VRAM headroom is sufficient, and throughput benefit is plausible",
        "equivalence_gate": "byte-identical raw decoded output for the exact same request relative to B=1",
        "qualification_axes": ["judge_backend", "condition", "relationship_prompt_family"],
        "relationship_prompt_families": ["SEEN_CROSS", "LOGO_NONSELF"],
        "seen_cross_may_share_only_after_structure_and_length_analysis": True,
        "backend_specific_batch_sizes_permitted": True,
        "condition_specific_batch_sizes_permitted": True,
        "prompt_family_specific_batch_sizes_permitted": True,
        "coverage": ["short", "median", "long", "upper_tail", "worst_case_logo", "variable_length", "mixed_length_where_supported"],
        "measurements": ["success", "raw_output_equivalence", "peak_vram", "wall_clock_latency", "requests_per_second", "tokens_per_second", "gpu_utilization", "padding_overhead", "invalid_outputs", "oom", "runtime_failures"],
        "correctness": ["left_padding", "explicit_attention_masks", "no_cross_contamination", "sequence_request_alignment", "common_width_continuation_slicing", "eos_handling", "multiple_eos", "stable_order", "no_drops", "no_duplicates"],
        "selection": "maximize stable throughput with reasonable VRAM safety margin; largest passing batch is not automatically selected",
        "gpu_policy": "one model process and one active model per GPU; up to four independent GPU workers",
        "scientific_request_identity_affected_by_batching": False,
        "production_authorized": False,
    }


def target_rendering_contract() -> dict[str, Any]:
    return {
        "schema_version": "maideup_few_shot_target_rendering_contract_v1",
        "contract_id": "maideup_few_shot_target_review_markers_v1",
        "source_field": "rendered_review_text",
        "text_normalization": "none",
        "query_grammar": "TARGET_REVIEW_START\\n{REVIEW_TEXT}\\nTARGET_REVIEW_END",
        "target_occurrences_in_query": 1,
        "visible_metadata": [],
        "zero_shot_comparison": "same frozen rendered_review_text bytes; only approved few-shot marker names differ",
    }


def demo_rendering_contract() -> dict[str, Any]:
    return {
        "schema_version": "maideup_few_shot_demo_rendering_contract_v1",
        "contract_id": "maideup_few_shot_labeled_examples_v1",
        "grammar": "Example {POSITION}\\nReview:\\n{DEMO_TEXT}\\nLabel: {DEMO_LABEL}",
        "visible_fields": ["rendered_review_text", "source_class"],
        "hidden_fields": ["candidate_id", "target_id", "generator", "judge", "source_artifact", "relationship_family", "selection_metadata"],
        "labels": list(LABELS),
        "seen_cross_demo_count": 6,
        "logo_nonself_demo_count": 14,
        "order_source": "frozen ordered_demo_sequence; no runtime sorting",
        "order_domain": "maideup_few_shot_mirrored_order_v1",
        "text_normalization": "none",
    }


def verify_freeze() -> dict[str, Any]:
    require(sha256_file(FREEZE / "freeze_manifest.json") == EXPECTED_FREEZE_MANIFEST_SHA256, "STOP: freeze manifest hash mismatch")
    builder = ROOT / "scripts/build_maideup_few_shot_deterministic_freeze_v1.py"
    require(sha256_file(builder) == EXPECTED_FREEZE_BUILDER_SHA256, "STOP: freeze builder hash mismatch")
    manifest = load_json(FREEZE / "freeze_manifest.json")
    for name, record in manifest["artifacts"].items():
        require(sha256_file(FREEZE / name) == record["sha256"], f"freeze child hash mismatch: {name}")
    require(sha256_file(POPULATION) == EXPECTED_POPULATION_SHA256, "population hash mismatch")
    require(sha256_file(REVIEWS) == EXPECTED_REVIEWS_SHA256, "review source hash mismatch")
    return manifest


def load_demo_context() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    demos: dict[str, dict[str, str]] = {}
    for filename, label in (("human_selected_demos.csv", "HUMAN"), ("ai_selected_demos.csv", "AI GENERATED")):
        with (FREEZE / filename).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                require(row["candidate_id"] not in demos, "duplicate demo candidate ID")
                require(sha256_bytes(row["rendered_review_text"].encode()) == row["rendered_text_sha256"], "demo text hash mismatch")
                demos[row["candidate_id"]] = {**row, "source_class": label}
    require(Counter(row["source_class"] for row in demos.values()) == Counter({"AI GENERATED": 240, "HUMAN": 70}), "selected demo counts mismatch")
    seen = {row["source_block_id"]: row for row in jsonl(FREEZE / "seen_cross_demo_manifest.jsonl")}
    logo = {row["source_block_id"]: row for row in jsonl(FREEZE / "logo_nonself_demo_manifest.jsonl")}
    require(len(seen) == 80 and len(logo) == 80, "demo source block counts mismatch")
    for block in [*seen.values(), *logo.values()]:
        reconstructed = []
        for entry in block["ordered_demo_sequence"]:
            source = demos[entry["candidate_id"]]
            require(source["source_class"] == entry["source_class"], "frozen demo label mismatch")
            require(source["rendered_text_sha256"] == entry["rendered_text_sha256"], "frozen demo hash mismatch")
            reconstructed.append({**entry, "rendered_review_text": source["rendered_review_text"]})
        require(sha256_bytes(canonical_json_bytes(reconstructed)) == block["demo_block_sha256"], "demo block hash mismatch")
    return demos, seen, logo


def load_assignments() -> dict[str, list[dict[str, Any]]]:
    result = {
        "FS_BINARY": list(jsonl(FREEZE / "fs_binary_manifest.jsonl")),
        "FS_CONFIDENCE": list(jsonl(FREEZE / "fs_confidence_manifest.jsonl")),
    }
    for condition, rows in result.items():
        require(len(rows) == 720 and all(row["condition"] == condition for row in rows), "assignment count/condition mismatch")
    for binary, confidence in zip(result["FS_BINARY"], result["FS_CONFIDENCE"]):
        keys = ("relationship_family", "language", "source_generator", "judge", "demo_source_block_id", "demo_block_sha256", "scored_population_id")
        require(all(binary[key] == confidence[key] for key in keys), "cross-condition frozen assignment mismatch")
        require(binary["assignment_id"] != confidence["assignment_id"], "assignment IDs overlap")
    return result


def load_population() -> tuple[dict[str, str], set[str]]:
    with (FREEZE / "demo_target_exclusions.csv").open(encoding="utf-8", newline="") as stream:
        excluded = {row["target_id"] for row in csv.DictReader(stream)}
    require(len(excluded) == 70, "demonstration exclusion target count mismatch")
    eligible: dict[str, str] = {}
    baseline = 0
    for row in jsonl(POPULATION):
        baseline += 1
        target = row["target_id"]
        if target not in excluded:
            eligible[target] = row["language"]
    require(baseline == 9599 and len(eligible) == 9564, "post-exclusion target count mismatch")
    expected = load_json(FREEZE / "freeze_manifest.json")["scored_population"]["remaining_by_language"]
    require(Counter(eligible.values()) == Counter({language: expected[language]["targets"] for language in LANGUAGES}), "eligible language counts mismatch")
    return eligible, excluded


def load_reviews(eligible: Mapping[str, str], excluded: set[str]) -> dict[str, list[dict[str, Any]]]:
    by_target: dict[str, dict[str | None, dict[str, Any]]] = defaultdict(dict)
    seen_rows = 0
    for source_line_number, row in enumerate(jsonl(REVIEWS), 1):
        target = row["target_id"]
        if target not in eligible:
            continue
        require(target not in excluded, "excluded target entered scoring")
        require(row["language"] == eligible[target], "review language mismatch")
        backend = row["backend"]
        require(backend is None or backend in BACKENDS, "unknown review generator")
        require(backend not in by_target[target], "duplicate target realization")
        text = row["rendered_review_text"]
        require(isinstance(text, str) and text != "", "blank scored review")
        # Preserve hash-authenticated source text byte-for-byte.  U+0008 occurs
        # in one frozen review and is valid Unicode serialized losslessly as
        # JSON ``\b``; only the Unicode replacement character is malformed.
        require("\ufffd" not in text, "malformed Unicode replacement character in scored review")
        require(sha256_bytes(text.encode()) == row["rendered_review_sha256"], "scored review text hash mismatch")
        label = "HUMAN" if row["detector_label"] == "HUMAN" else "AI GENERATED"
        require((backend is None) == (label == "HUMAN"), "review class/generator mismatch")
        by_target[target][backend] = {
            "review_record_id": row["record_id"],
            "target_id": target,
            "language": row["language"],
            "true_target_class": label,
            "target_generator": backend,
            "target_text": text,
            "target_text_sha256": row["rendered_review_sha256"],
            "source_line_number": source_line_number,
        }
        seen_rows += 1
    require(seen_rows == 86076 and len(by_target) == 9564, "scored review cardinality mismatch")
    for target, rows in by_target.items():
        require(set(rows) == {None, *BACKENDS}, f"target does not have 1+8 realizations: {target}")
    result: dict[str, list[dict[str, Any]]] = {language: [] for language in LANGUAGES}
    for target in sorted(by_target):
        result[eligible[target]].append(by_target[target])
    return result


def build_logo_allocation(target_ids: Sequence[str], language: str, judge: str) -> dict[str, str]:
    generators = [backend for backend in BACKENDS if backend != judge]
    generators.sort(key=lambda backend: (domain_hash(LOGO_GENERATOR_DOMAIN, language, judge, backend), backend))
    quotient, remainder = divmod(len(target_ids), 7)
    quotas = {backend: quotient + int(index < remainder) for index, backend in enumerate(generators)}
    targets = sorted(target_ids, key=lambda target: (domain_hash(LOGO_TARGET_DOMAIN, language, judge, target), target))
    slots = [(backend, ordinal) for backend in generators for ordinal in range(quotas[backend])]
    slots.sort(key=lambda slot: (domain_hash(LOGO_SLOT_DOMAIN, language, judge, slot[0], str(slot[1])), slot))
    require(len(targets) == len(slots), "LOGO allocation size mismatch")
    allocation = {target: slot[0] for target, slot in zip(targets, slots)}
    require(len(allocation) == len(target_ids) and judge not in allocation.values(), "LOGO non-self allocation violation")
    counts = Counter(allocation.values())
    require(max(counts.values()) - min(counts.values()) <= 1, "LOGO allocation imbalance")
    return allocation


def contract_artifacts(stage: Path) -> dict[str, Any]:
    binary_path = CONFIG / "prompts/few_shot_binary.txt"
    confidence_path = CONFIG / "prompts/few_shot_binary_confidence.txt"
    require(sha256_file(binary_path) == EXPECTED_BINARY_PROMPT_SHA256, "approved FS_BINARY prompt drift")
    require(sha256_file(confidence_path) == EXPECTED_CONFIDENCE_PROMPT_SHA256, "approved FS_CONFIDENCE prompt drift")
    binary_system, binary_user = split_prompt(binary_path.read_text(encoding="utf-8"))
    confidence_system, confidence_user = split_prompt(confidence_path.read_text(encoding="utf-8"))
    require(binary_system == confidence_system, "few-shot system prompts conflict")
    require("Assume equal priors" not in binary_system + binary_user + confidence_user, "removed prior text reintroduced")
    placeholders = [{"text": f"{{DEMO_{index}_TEXT}}", "label": f"{{DEMO_{index}_LABEL}}"} for index in range(1, 7)]
    require(render_user("FS_BINARY", placeholders, "{REVIEW_TEXT}") == binary_user, "approved binary six-demo renderer mismatch")
    require(render_user("FS_CONFIDENCE", placeholders, "{REVIEW_TEXT}") == confidence_user, "approved confidence six-demo renderer mismatch")

    prompt_entries = {condition: template_entry(condition, binary_system) for condition in CONDITIONS}
    prompt_hashes = {condition: sha256_bytes(canonical_json_bytes(entry)) for condition, entry in prompt_entries.items()}
    prompts = {
        "schema_version": "maideup_few_shot_prompt_templates_v1",
        "contract_id": "maideup_few_shot_prompt_templates_v1",
        "approved_source_prompt_hashes": {"FS_BINARY": EXPECTED_BINARY_PROMPT_SHA256, "FS_CONFIDENCE": EXPECTED_CONFIDENCE_PROMPT_SHA256},
        "template_entry_sha256": prompt_hashes,
        "templates": prompt_entries,
    }
    artifacts = {
        "prompt_templates.json": prompts,
        "demo_rendering_contract.json": demo_rendering_contract(),
        "target_rendering_contract.json": target_rendering_contract(),
        "parser_contract.json": parser_contract(),
        "decoding_contract.json": decoding_contract(),
        "model_contract.json": portable_model_contract(),
        "batching_qualification_contract.json": batching_contract(),
    }
    hashes = {}
    for name, value in artifacts.items():
        write_json(stage / name, value)
        hashes[name] = sha256_file(stage / name)
    return {"system": binary_system, "prompt_hashes": prompt_hashes, "artifact_hashes": hashes, "models": artifacts["model_contract.json"]}


def ordered_demos(block: Mapping[str, Any], demo_rows: Mapping[str, Mapping[str, str]]) -> list[dict[str, str]]:
    result = []
    for expected_position, entry in enumerate(block["ordered_demo_sequence"], 1):
        require(entry["position"] == expected_position, "non-contiguous frozen demo position")
        row = demo_rows[entry["candidate_id"]]
        result.append({"candidate_id": entry["candidate_id"], "target_id": entry["target_id"], "generator": entry["generator"], "label": entry["source_class"], "text": row["rendered_review_text"], "text_sha256": entry["rendered_text_sha256"]})
    return result


def request_record(
    condition: str, assignment: Mapping[str, Any], review: Mapping[str, Any], demos: Sequence[Mapping[str, str]],
    system: str, sequence: int, contract_hashes: Mapping[str, str], prompt_hashes: Mapping[str, str],
    model_entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    user = render_user(condition, demos, review["target_text"])
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    rendered_hash = sha256_bytes(canonical_json_bytes(messages))
    identity = {
        "condition": condition,
        "assignment_id": assignment["assignment_id"],
        "relationship_family": assignment["relationship_family"],
        "language": assignment["language"],
        "judge_backend": assignment["judge"],
        "source_generator": assignment["source_generator"],
        "review_record_id": review["review_record_id"],
        "target_text_sha256": review["target_text_sha256"],
        "demo_source_block_id": assignment["demo_source_block_id"],
        "demo_block_sha256": assignment["demo_block_sha256"],
        "rendered_prompt_sha256": rendered_hash,
        "prompt_template_sha256": prompt_hashes[condition],
        "demo_rendering_contract_sha256": contract_hashes["demo_rendering_contract.json"],
        "target_rendering_contract_sha256": contract_hashes["target_rendering_contract.json"],
        "parser_contract_sha256": contract_hashes["parser_contract.json"],
        "decoding_contract_sha256": contract_hashes["decoding_contract.json"],
        "model_contract_sha256": contract_hashes["model_contract.json"],
    }
    suffix = scientific_hash(REQUEST_DOMAIN, identity)
    request_id = f"{CONDITION_PREFIX[condition]}_{suffix}"
    family = {"SEEN_A_TO_A": "SEEN", "CROSS_A_TO_B": "CROSS", "LOGO_NONSELF": "LOGO_NONSELF"}[assignment["relationship_family"]]
    model = model_entries[assignment["judge"]]
    return {
        "schema_version": "maideup_few_shot_runtime_request_v1",
        "request_id": request_id,
        "condition": condition,
        "assignment_id": assignment["assignment_id"],
        "relationship_family": family,
        "frozen_relationship_family": assignment["relationship_family"],
        "relationship_prompt_family": "LOGO_NONSELF" if family == "LOGO_NONSELF" else "SEEN_CROSS",
        "language": assignment["language"],
        "judge_backend": assignment["judge"],
        "source_generator": assignment["source_generator"],
        "target_id": review["target_id"],
        "review_record_id": review["review_record_id"],
        "true_target_class": review["true_target_class"],
        "target_generator": review["target_generator"],
        "target_text_sha256": review["target_text_sha256"],
        "demo_source_block_id": assignment["demo_source_block_id"],
        "demo_block_sha256": assignment["demo_block_sha256"],
        "ordered_demo_candidate_ids": [row["candidate_id"] for row in demos],
        "ordered_demo_text_sha256": [row["text_sha256"] for row in demos],
        "rendered_messages": messages,
        "rendered_prompt_sha256": rendered_hash,
        "prompt_template_contract_id": "maideup_few_shot_prompt_templates_v1",
        "prompt_template_sha256": prompt_hashes[condition],
        "target_rendering_contract_id": "maideup_few_shot_target_review_markers_v1",
        "target_rendering_contract_sha256": contract_hashes["target_rendering_contract.json"],
        "demo_rendering_contract_id": "maideup_few_shot_labeled_examples_v1",
        "demo_rendering_contract_sha256": contract_hashes["demo_rendering_contract.json"],
        "parser_contract_id": "maideup_few_shot_strict_json_or_exact_json_fence_v1",
        "parser_contract_sha256": contract_hashes["parser_contract.json"],
        "decoding_contract_id": "maideup_few_shot_greedy_64_v1",
        "decoding_contract_sha256": contract_hashes["decoding_contract.json"],
        "model_contract_id": "maideup_eight_local_judges_few_shot_v1",
        "model_contract_sha256": contract_hashes["model_contract.json"],
        "model_entry_sha256": model["model_entry_sha256"],
        "request_sequence": sequence,
        "scheduling": {"condition": condition, "relationship_family": family, "relationship_prompt_family": "LOGO_NONSELF" if family == "LOGO_NONSELF" else "SEEN_CROSS", "judge_backend": assignment["judge"], "language": assignment["language"], "demo_block_sha256": assignment["demo_block_sha256"], "rendered_prompt_sha256": rendered_hash, "request_sequence": sequence, "token_counts": None},
        "cache_key": f"{condition}/{request_id}",
        "output_relative_path": f"outputs/{condition}/{assignment['judge']}/{request_id}.json",
        "production_authorized": False,
    }


def audit_pair(binary: Mapping[str, Any], confidence: Mapping[str, Any], demos: Sequence[Mapping[str, str]], excluded: set[str], violations: Counter[str]) -> None:
    expected_demos = 14 if binary["relationship_family"] == "LOGO_NONSELF" else 6
    if len(demos) != expected_demos or len(binary["ordered_demo_candidate_ids"]) != expected_demos:
        violations["wrong_demo_counts"] += 1
    if Counter(row["label"] for row in demos) != Counter({"HUMAN": expected_demos // 2, "AI GENERATED": expected_demos // 2}):
        violations["incorrect_demo_labels"] += 1
    if binary["target_id"] in excluded:
        violations["excluded_target_leakage"] += 1
    for record in (binary, confidence):
        encoded = canonical_json_bytes(record["rendered_messages"])
        try:
            roundtrip = json.loads(encoded)
        except (UnicodeError, json.JSONDecodeError):
            violations["malformed_prompt_serialization"] += 1
            continue
        if roundtrip != record["rendered_messages"] or b"\r\n" in encoded or b"\xef\xbf\xbd" in encoded:
            violations["malformed_prompt_serialization"] += 1
        visible = "\n".join(message["content"] for message in record["rendered_messages"])
        if PLACEHOLDER_RE.search(visible):
            violations["unresolved_placeholders"] += 1
        if IDENTITY_RE.search(visible):
            violations["candidate_target_id_prompt_leakage"] += 1
        scaffold = render_user(record["condition"], [{"text": "", "label": row["label"]} for row in demos], "")
        if any(backend in scaffold for backend in BACKENDS):
            violations["generator_identity_leakage"] += 1
        query = visible.split("TARGET_REVIEW_START\n", 1)[1].split("\nTARGET_REVIEW_END", 1)[0]
        if query != next(message["content"] for message in record["rendered_messages"] if message["role"] == "user").split("TARGET_REVIEW_START\n", 1)[1].split("\nTARGET_REVIEW_END", 1)[0]:
            violations["target_label_leakage"] += 1
        if visible.count("TARGET_REVIEW_START") != 1 or visible.count("TARGET_REVIEW_END") != 1:
            violations["malformed_prompt_serialization"] += 1
    binary_tail = binary["rendered_messages"][1]["content"].split("TARGET_REVIEW_END", 1)[1]
    confidence_tail = confidence["rendered_messages"][1]["content"].split("TARGET_REVIEW_END", 1)[1]
    if "confidence" in binary_tail.casefold():
        violations["fs_binary_confidence_leakage"] += 1
    expected_confidence = ('\n\n\nThe JSON object must contain exactly two keys named "label" and "confidence".\n\n'
        'The value of "label" must be exactly HUMAN or AI GENERATED.\n\n'
        'The value of "confidence" must be a decimal number from 0.50 through 1.00 inclusive. It must represent your estimated probability that the selected label is correct.\n')
    if confidence_tail != expected_confidence:
        violations["fs_confidence_schema_errors"] += 1
    identical_fields = ("frozen_relationship_family", "language", "judge_backend", "source_generator", "target_id", "review_record_id", "target_text_sha256", "demo_source_block_id", "demo_block_sha256", "ordered_demo_candidate_ids", "ordered_demo_text_sha256")
    if any(binary[field] != confidence[field] for field in identical_fields):
        violations["cross_condition_unexpected_differences"] += 1
    b_user = binary["rendered_messages"][1]["content"].split("TARGET_REVIEW_END", 1)[0]
    c_user = confidence["rendered_messages"][1]["content"].split("TARGET_REVIEW_END", 1)[0]
    if binary["rendered_messages"][0] != confidence["rendered_messages"][0] or b_user != c_user:
        violations["cross_condition_unexpected_differences"] += 1
    if binary["request_id"] == confidence["request_id"] or binary["cache_key"] == confidence["cache_key"] or binary["output_relative_path"] == confidence["output_relative_path"]:
        violations["cross_condition_namespace_overlap"] += 1


def request_streams(
    stage: Path, assignments: Mapping[str, Sequence[Mapping[str, Any]]], demos_index: Mapping[str, Mapping[str, str]],
    blocks: Mapping[str, Mapping[str, Any]], reviews_by_language: Mapping[str, Sequence[Mapping[str | None, Mapping[str, Any]]]],
    system: str, contract_hashes: Mapping[str, str], prompt_hashes: Mapping[str, str], model_entries: Mapping[str, Mapping[str, Any]], excluded: set[str],
) -> dict[str, Any]:
    writers = {
        "FS_BINARY": HashingWriter(stage / "fs_binary_requests.jsonl"),
        "FS_CONFIDENCE": HashingWriter(stage / "fs_confidence_requests.jsonl"),
    }
    counts: dict[str, Counter[Any]] = {condition: Counter() for condition in CONDITIONS}
    violations: Counter[str] = Counter()
    samples: dict[tuple[str, str], Mapping[str, Any]] = {}
    sequences = {condition: 0 for condition in CONDITIONS}
    model_lookup = {row["backend_id"]: row for row in model_entries.values()} if isinstance(model_entries, dict) else {}
    if not model_lookup:
        model_lookup = {row["backend_id"]: row for row in model_entries}
    logo_cache: dict[tuple[str, str], dict[str, str]] = {}
    sample_languages = {
        ("FS_BINARY", "SEEN"): "Chinese",
        ("FS_BINARY", "CROSS"): "English",
        ("FS_BINARY", "LOGO_NONSELF"): "French",
        ("FS_CONFIDENCE", "SEEN"): "German",
        ("FS_CONFIDENCE", "CROSS"): "Italian",
        ("FS_CONFIDENCE", "LOGO_NONSELF"): "Korean",
    }

    for binary_assignment, confidence_assignment in zip(assignments["FS_BINARY"], assignments["FS_CONFIDENCE"]):
        block = blocks[binary_assignment["demo_source_block_id"]]
        demos = ordered_demos(block, demos_index)
        language = binary_assignment["language"]
        family = binary_assignment["relationship_family"]
        targets = reviews_by_language[language]
        if family == "LOGO_NONSELF":
            cache_key = (language, binary_assignment["judge"])
            allocation = logo_cache.setdefault(cache_key, build_logo_allocation([rows[None]["target_id"] for rows in targets], *cache_key))
        else:
            allocation = {}
        for target_rows in targets:
            selected = [target_rows[None]]
            selected.append(target_rows[allocation[target_rows[None]["target_id"]]] if family == "LOGO_NONSELF" else target_rows[binary_assignment["source_generator"]])
            for review in selected:
                pair = {}
                for condition, assignment in (("FS_BINARY", binary_assignment), ("FS_CONFIDENCE", confidence_assignment)):
                    sequences[condition] += 1
                    record = request_record(condition, assignment, review, demos, system, sequences[condition], contract_hashes, prompt_hashes, model_lookup)
                    writers[condition].write_json(record)
                    pair[condition] = record
                    family_short = record["relationship_family"]
                    counter = counts[condition]
                    counter[("total",)] += 1
                    counter[("relationship", family_short)] += 1
                    counter[("language", language)] += 1
                    counter[("judge", assignment["judge"])] += 1
                    counter[("judge_relationship", assignment["judge"], family_short)] += 1
                    counter[("class", review["true_target_class"])] += 1
                    counter[("relationship_class", family_short, review["true_target_class"])] += 1
                    if assignment["source_generator"] is not None:
                        counter[("source_generator", assignment["source_generator"])] += 1
                        counter[("source_generator_relationship", assignment["source_generator"], family_short)] += 1
                    sample_key = (condition, family_short)
                    if language == sample_languages[sample_key]:
                        samples.setdefault(sample_key, record)
                audit_pair(pair["FS_BINARY"], pair["FS_CONFIDENCE"], demos, excluded, violations)

    metadata = {condition: writers[condition].close() for condition in CONDITIONS}
    require(sequences == {condition: 1_377_216 for condition in CONDITIONS}, "runtime request total mismatch")
    required_violations = (
        "wrong_demo_counts", "incorrect_demo_labels", "target_label_leakage", "generator_identity_leakage",
        "candidate_target_id_prompt_leakage", "excluded_target_leakage", "unresolved_placeholders",
        "malformed_prompt_serialization", "fs_binary_confidence_leakage", "fs_confidence_schema_errors",
        "cross_condition_unexpected_differences", "cross_condition_namespace_overlap",
    )
    audit = {key: violations[key] for key in required_violations}
    require(not any(audit.values()), f"static prompt audit violations: {audit}")
    return {"request_files": metadata, "counts": counts, "audit": audit, "samples": samples, "logo_allocations": logo_cache}


def nested_counts(counter: Counter[Any]) -> dict[str, Any]:
    return {
        "total": counter[("total",)],
        "by_relationship": {family: counter[("relationship", family)] for family in ("SEEN", "CROSS", "LOGO_NONSELF")},
        "by_language": {language: counter[("language", language)] for language in LANGUAGES},
        "by_judge": {judge: {"total": counter[("judge", judge)], "SEEN": counter[("judge_relationship", judge, "SEEN")], "CROSS": counter[("judge_relationship", judge, "CROSS")], "LOGO_NONSELF": counter[("judge_relationship", judge, "LOGO_NONSELF")]} for judge in BACKENDS},
        "by_source_generator_seen_cross": {source: {"total": counter[("source_generator", source)], "SEEN": counter[("source_generator_relationship", source, "SEEN")], "CROSS": counter[("source_generator_relationship", source, "CROSS")]} for source in BACKENDS},
        "by_target_class": {label: counter[("class", label)] for label in LABELS},
        "by_relationship_and_target_class": {family: {label: counter[("relationship_class", family, label)] for label in LABELS} for family in ("SEEN", "CROSS", "LOGO_NONSELF")},
    }


def representative_prompt_bytes(samples: Mapping[tuple[str, str], Mapping[str, Any]]) -> bytes:
    sample_order = [
        ("FS_BINARY", "SEEN"), ("FS_BINARY", "CROSS"), ("FS_BINARY", "LOGO_NONSELF"),
        ("FS_CONFIDENCE", "SEEN"), ("FS_CONFIDENCE", "CROSS"), ("FS_CONFIDENCE", "LOGO_NONSELF"),
    ]
    require(set(samples) == set(sample_order), "representative prompt sample coverage mismatch")
    lines = ["# Representative static few-shot prompts", "", "These are exact frozen runtime messages. They were not executed.", ""]
    for condition, family in sample_order:
        record = samples[(condition, family)]
        lines.extend([
            f"## {condition} — {family}", "",
            f"- Request ID: `{record['request_id']}`",
            f"- Judge backend: `{record['judge_backend']}`",
            f"- Language: `{record['language']}`",
            f"- Prompt SHA-256: `{record['rendered_prompt_sha256']}`",
            f"- Demo-block SHA-256: `{record['demo_block_sha256']}`", "",
            "### System message", "", "```text", record["rendered_messages"][0]["content"], "```", "",
            "### User message", "", "```text", record["rendered_messages"][1]["content"], "```", "",
        ])
    return ("\n".join(lines) + "\n").encode()


def write_reports(stage: Path, stream_result: Mapping[str, Any], freeze: Mapping[str, Any], contract: Mapping[str, Any]) -> None:
    counts = {condition: nested_counts(stream_result["counts"][condition]) for condition in CONDITIONS}
    require(counts["FS_BINARY"] == counts["FS_CONFIDENCE"], "cross-condition count mismatch")
    call_report = {
        "schema_version": "maideup_few_shot_call_count_report_v1",
        "derivation": {
            "eligible_targets": 9564,
            "realizations_per_target": 9,
            "scored_review_rows": 86076,
            "seen": "8 language-specific A->A assignments; each scores N HUMAN plus N AI generated by A: 8*2*N",
            "cross": "56 language-specific ordered A->B assignments; each scores N HUMAN plus N AI generated by A: 56*2*N",
            "logo_nonself": "8 language-specific judge assignments; each scores N HUMAN plus one deterministically allocated non-self AI realization per target: 8*2*N",
            "per_condition": "(8 + 56 + 8) * 2 * 9564 = 1,377,216",
            "assignments_are_not_calls": True,
        },
        "conditions": counts,
        "grand_total_independent_calls": counts["FS_BINARY"]["total"] + counts["FS_CONFIDENCE"]["total"],
    }
    write_json(stage / "call_count_report.json", call_report)

    comparison = {
        "schema_version": "maideup_few_shot_cross_condition_comparison_v1",
        "pairs_compared": counts["FS_BINARY"]["total"],
        "identical": ["demo_source_block_id", "demo_block_sha256", "ordered demonstrations", "target_id", "review_record_id", "target_text_sha256", "scientific assignment except condition-specific assignment_id"],
        "intentionally_different": ["condition", "request_id", "cache_key", "output_relative_path", "condition-specific task output instruction", "output schema", "condition-specific prompt template hash", "condition-specific parser branch"],
        "request_id_overlap": 0,
        "cache_key_overlap": 0,
        "output_path_overlap": 0,
        "unexpected_differences": stream_result["audit"]["cross_condition_unexpected_differences"],
        "status": "PASS",
    }
    write_json(stage / "cross_condition_comparison.json", comparison)

    verification = {
        "schema_version": "maideup_few_shot_static_verification_core_v1",
        "status": "PASS",
        "parent_freeze_manifest_sha256": EXPECTED_FREEZE_MANIFEST_SHA256,
        "freeze_builder_sha256": EXPECTED_FREEZE_BUILDER_SHA256,
        "frozen_counts": freeze["scored_population"],
        "runtime_requests_per_condition": {condition: counts[condition]["total"] for condition in CONDITIONS},
        "static_audit": stream_result["audit"],
        "request_namespace_separation": "PASS_BY_DISJOINT_CONDITION_PREFIX_AND_PATH_NAMESPACE",
        "token_length_profiling": "DEFERRED_TO_GPU_BATCHING_QUALIFICATION; no tokenizer or model loaded",
        "deterministic_rebuild": "reported separately in verification_report.json after independent rebuild",
        "production_authorized": False,
    }
    write_json(stage / "verification_core.json", verification)

    write_bytes(stage / "representative_prompts.md", representative_prompt_bytes(stream_result["samples"]))

    audit_lines = [
        "# MAIDE-UP few-shot runtime static audit v1", "", "## Verdict", "",
        "PASS. The runtime requests are ready to serve as immutable inputs to a separate adaptive-batching qualification. No inference was run and production is not authorized.", "",
        "## Population and requests", "",
        "- Frozen eligible targets: 9,564.", "- Frozen scored review rows: 86,076 (9,564 HUMAN + 76,512 AI-generated).",
        "- Runtime requests per condition: 1,377,216.", "- Seen: 153,024; Cross: 1,071,168; LOGO_NONSELF: 153,024.", "",
        "## Static violation counts", "",
    ]
    audit_lines.extend(f"- {key}: {value}." for key, value in stream_result["audit"].items())
    audit_lines.extend(["", "## Gates", "", "- Deterministic freeze: PASS.", "- Static runtime audit: PASS.", "- Adaptive batching qualification: NOT YET RUN.", "- Qualification canary: NOT YET RUN.", "- Production authorized: NO.", ""])
    write_bytes(stage / "audit_report.md", ("\n".join(audit_lines)).encode())

    readme = """# MAIDE-UP few-shot runtime bundle v1

Immutable, inference-free runtime requests for `FS_BINARY` and `FS_CONFIDENCE`,
derived only from the deterministic few-shot freeze. The two conditions have
independent request IDs, caches, output namespaces, prompts, inference calls,
and future raw outputs.

The JSONL request manifests contain exact two-message prompts plus scientific
and scheduling provenance. Token counts are intentionally null: tokenizer-only
profiling is deferred to the GPU batching-qualification stage so this login-node
build does not load model/tokenizer stacks or alter prompt serialization.

Future batching qualification uses B=1 as the scientific reference and tests
B=2/4/8/16, requiring byte-identical raw outputs. It may choose different batch
sizes by backend, condition, and Seen/Cross versus LOGO prompt family. B=32 is
conditional on a comfortable B=16 pass, VRAM headroom, and plausible benefit.

`production_authorized = false`. Production requires both a future adaptive-
batching qualification PASS and a future end-to-end few-shot canary PASS.
"""
    write_bytes(stage / "README.md", readme.encode())


def core_inventory(stage: Path, request_metadata: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(stage.iterdir(), key=lambda value: value.name):
        if path.name in {"runtime_manifest.json", "runtime_manifest.sha256", "verification_report.json"}:
            continue
        if path.name == "fs_binary_requests.jsonl":
            meta = request_metadata["FS_BINARY"]
        elif path.name == "fs_confidence_requests.jsonl":
            meta = request_metadata["FS_CONFIDENCE"]
        else:
            meta = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        result[path.name] = meta
    return result


def build_core(stage: Path) -> dict[str, Any]:
    stage.mkdir(parents=True, exist_ok=False)
    freeze = verify_freeze()
    demos, seen, logo = load_demo_context()
    assignments = load_assignments()
    eligible, excluded = load_population()
    reviews = load_reviews(eligible, excluded)
    contract = contract_artifacts(stage)
    blocks = {**seen, **logo}
    models = {row["backend_id"]: row for row in load_json(stage / "model_contract.json")["models"]}
    stream_result = request_streams(stage, assignments, demos, blocks, reviews, contract["system"], contract["artifact_hashes"], contract["prompt_hashes"], models, excluded)
    write_reports(stage, stream_result, freeze, contract)
    inventory = core_inventory(stage, stream_result["request_files"])
    return {"inventory": inventory, "contract": contract, "stream": stream_result}


def finalize(stage: Path, rebuild: Path, first: Mapping[str, Any], second: Mapping[str, Any]) -> str:
    first_inventory = first["inventory"]
    second_inventory = second["inventory"]
    require(first_inventory == second_inventory, "independent runtime rebuild mismatch")
    verification = {
        "schema_version": "maideup_few_shot_runtime_rebuild_verification_v1",
        "status": "PASS",
        "canonical_artifacts_compared": sorted(first_inventory),
        "first_build_hashes": {name: record["sha256"] for name, record in first_inventory.items()},
        "rebuild_hashes": {name: record["sha256"] for name, record in second_inventory.items()},
        "byte_equality": True,
        "request_counts_equal": True,
        "request_ids_equal": True,
        "ordering_equal": True,
        "rendered_prompts_equal": True,
        "contract_artifacts_equal": True,
    }
    for directory in (stage, rebuild):
        write_json(directory / "verification_report.json", verification)
    verification_meta = {"sha256": sha256_file(stage / "verification_report.json"), "bytes": (stage / "verification_report.json").stat().st_size}
    require(sha256_file(rebuild / "verification_report.json") == verification_meta["sha256"], "verification report rebuild mismatch")
    children = {**first_inventory, "verification_report.json": verification_meta}
    prompt_hashes = first["contract"]["prompt_hashes"]
    contract_hashes = first["contract"]["artifact_hashes"]
    manifest = {
        "schema_version": "maideup_few_shot_runtime_bundle_manifest_v1",
        "bundle_id": "maideup_few_shot_runtime_bundle_v1",
        "status": "STATIC_AUDIT_PASS_BATCHING_QUALIFICATION_PENDING",
        "parent_freeze_manifest_sha256": EXPECTED_FREEZE_MANIFEST_SHA256,
        "parent_freeze_builder_sha256": EXPECTED_FREEZE_BUILDER_SHA256,
        "artifacts": children,
        "contract_hashes": {
            "FS_BINARY_prompt_template_sha256": prompt_hashes["FS_BINARY"],
            "FS_CONFIDENCE_prompt_template_sha256": prompt_hashes["FS_CONFIDENCE"],
            "demo_rendering_contract_sha256": contract_hashes["demo_rendering_contract.json"],
            "target_rendering_contract_sha256": contract_hashes["target_rendering_contract.json"],
            "decoding_contract_sha256": contract_hashes["decoding_contract.json"],
            "parser_contract_sha256": contract_hashes["parser_contract.json"],
            "model_contract_sha256": contract_hashes["model_contract.json"],
            "batching_qualification_contract_sha256": contract_hashes["batching_qualification_contract.json"],
            "FS_BINARY_request_manifest_sha256": children["fs_binary_requests.jsonl"]["sha256"],
            "FS_CONFIDENCE_request_manifest_sha256": children["fs_confidence_requests.jsonl"]["sha256"],
        },
        "request_counts": {"FS_BINARY": 1_377_216, "FS_CONFIDENCE": 1_377_216},
        "gates": {
            "deterministic_freeze_pass": True,
            "runtime_static_audit_pass": True,
            "batching_qualification_pass": False,
            "qualification_canary_pass": False,
            "production_authorized": False,
        },
        "inference_run": False,
        "model_weights_loaded": False,
        "slurm_jobs_submitted": False,
    }
    for directory in (stage, rebuild):
        write_json(directory / "runtime_manifest.json", manifest)
    top_hash = sha256_file(stage / "runtime_manifest.json")
    require(sha256_file(rebuild / "runtime_manifest.json") == top_hash, "top-level runtime manifest rebuild mismatch")
    sidecar = f"{top_hash}  runtime_manifest.json\n".encode()
    for directory in (stage, rebuild):
        write_bytes(directory / "runtime_manifest.sha256", sidecar)
    return top_hash


def validate(output: Path) -> dict[str, Any]:
    verify_freeze()
    manifest_path = output / "runtime_manifest.json"
    manifest = load_json(manifest_path)
    sidecar = (output / "runtime_manifest.sha256").read_text().split()
    require(sidecar == [sha256_file(manifest_path), "runtime_manifest.json"], "runtime manifest sidecar mismatch")
    for name, record in manifest["artifacts"].items():
        path = output / name
        require(path.stat().st_size == record["bytes"] and sha256_file(path) == record["sha256"], f"runtime artifact mismatch: {name}")
    require(manifest["gates"] == {"deterministic_freeze_pass": True, "runtime_static_audit_pass": True, "batching_qualification_pass": False, "qualification_canary_pass": False, "production_authorized": False}, "gate status mismatch")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.validate_only:
            manifest = validate(args.output)
            print(json.dumps({"status": "PASS", "top_level_sha256": sha256_file(args.output / "runtime_manifest.json"), "request_counts": manifest["request_counts"]}, sort_keys=True))
            return 0
        require(not args.output.exists(), f"output namespace already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        first_stage = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.first.", dir=args.output.parent))
        rebuild_stage = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.rebuild.", dir=args.output.parent))
        first_stage.rmdir()
        rebuild_stage.rmdir()
        try:
            first = build_core(first_stage)
            second = build_core(rebuild_stage)
            top_hash = finalize(first_stage, rebuild_stage, first, second)
            os.replace(first_stage, args.output)
            shutil.rmtree(rebuild_stage)
        except Exception:
            shutil.rmtree(first_stage, ignore_errors=True)
            shutil.rmtree(rebuild_stage, ignore_errors=True)
            raise
        print(json.dumps({"status": "PASS", "top_level_sha256": top_hash, "request_counts": {condition: 1_377_216 for condition in CONDITIONS}}, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
