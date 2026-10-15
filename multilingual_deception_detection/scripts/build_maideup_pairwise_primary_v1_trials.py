#!/usr/bin/env python3
"""Build and statically validate Checkpoint 4 only; never load or run a model."""

import ast
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile

import maideup_pairwise_primary_v1_protocol as protocol
from maideup_pairwise_primary_v1_protocol import require

ROOT = Path(__file__).resolve().parents[1]
CONFIG_REL = Path("configs/judge/maideup_pairwise_primary_v1")
DATA_REL = Path("data/manifests/maideup_pairwise_primary_v1")
PAIR_REL = DATA_REL / "pair_manifest_v1.jsonl"
FREEZE_REL = DATA_REL / "pair_manifest_freeze_v1.json"
PAIR_SHA = "494bc0e2b5bcb2ee5ed0bc982dd8b7a6f4f8a2d92666e3bf733eed968f9c31f2"
FREEZE_SHA = "e46b25ad99a70d55d6367f636afd30490ec2714f490700e43673bcb1d4aafa59"
JUDGE_REL = Path("configs/judge/maideup_llm_judge_final_v1/judge_registry_v1.json")
BACKENDS = ("qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
            "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b")
TRANSFORMERS = Path("/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/lib/python3.10/site-packages/transformers")
OUTPUT_NAMES = ("blind_review_store_v1.jsonl", "scientific_trial_manifest_v1.jsonl",
                "execution_trial_manifest_v1.jsonl")
CONTRACT_NAMES = ("prompt_contract_v1.json", "parser_contract_v1.json",
                  "decoding_contract_v1.json", "judge_runtime_registry_v1.json")


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return protocol.strict_json(Path(path).read_text(encoding="utf-8"))


def jsonl(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            row = protocol.strict_json(line)
            require(type(row) is dict, "nonobject JSONL row")
            yield row


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write((json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                allow_nan=False) + "\n").encode("utf-8"))


def write_row(handle, row):
    handle.write((json.dumps(row, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8"))


def verify_upstream(root=ROOT):
    hashes = {str(PAIR_REL): file_sha(root / PAIR_REL),
              str(FREEZE_REL): file_sha(root / FREEZE_REL)}
    require(hashes[str(PAIR_REL)] == PAIR_SHA and hashes[str(FREEZE_REL)] == FREEZE_SHA,
            "frozen pair/freeze hash mismatch")
    freeze = read_json(root / FREEZE_REL)
    require(freeze["audit_status"] == "PASS" and freeze["pair_manifest_frozen"] is True,
            "pair freeze audit is not PASS")
    require(freeze["experiment_id"] == protocol.EXPERIMENT_ID
            and freeze["root_seed"] == protocol.ROOT_SEED
            and freeze["pair_manifest"] == {"path": str(PAIR_REL), "sha256": PAIR_SHA},
            "freeze identity/binding mismatch")
    require(freeze["pair_count"] == 9599, "frozen pair count")
    # Check all frozen artifact bindings, not just the two mandatory gate files.
    for item in freeze["checkpoint2_artifacts"] + freeze["independent_artifacts"]:
        require(file_sha(root / item["path"]) == item["sha256"], "frozen artifact drift: " + item["path"])
    return hashes, freeze


def _function_ast(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == name]
    require(len(functions) == 1, "static function unresolved: " + name)
    return functions[0]


def static_runtime_audit(root, source_registry):
    """Read only explicit source/metadata paths, without importing ML packages."""
    sources = []
    def bind(path):
        require(path.is_file(), "static runtime source missing: " + str(path))
        if not any(item["path"] == str(path) for item in sources):
            sources.append({"path": str(path), "sha256": file_sha(path)})
        return path.read_text(encoding="utf-8")

    config_path = TRANSFORMERS / "generation/configuration_utils.py"
    generation_path = TRANSFORMERS / "generation/utils.py"
    config_source = bind(config_path)
    generation_source = bind(generation_path)
    config_tree = ast.parse(config_source)
    top_k_assignment = any(isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Attribute) and t.attr == "top_k" for t in n.targets)
                           and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                           and n.value.func.attr == "pop" and n.value.args
                           and isinstance(n.value.args[0], ast.Constant) and n.value.args[0].value == "top_k"
                           for n in ast.walk(config_tree))
    require(top_k_assignment, "STOP: GenerationConfig cannot represent top_k")
    require("generation_config.top_k != 0" in generation_source
            and "TopKLogitsWarper(top_k=generation_config.top_k" in generation_source,
            "STOP: installed top_k=0 disabling semantics unresolved")
    kwargs_bound = {n.value for n in ast.walk(config_tree) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str)}
    require(set(protocol.GENERATION_KWARGS) <= kwargs_bound, "STOP: generation kwargs unsupported")
    generation_tree = ast.parse(generation_source)
    require(any(isinstance(n, ast.FunctionDef) and n.name == "generate"
                and n.args.kwarg is not None for n in ast.walk(generation_tree)),
            "STOP: native generate kwargs unavailable")

    for relative in ("scripts/run_maideup_generation.py", "scripts/run_maideup_generation_v2.py",
                     "scripts/run_maideup_generation_v3.py", "scripts/run_maideup_generation_v4.py",
                     "configs/generation/model_registry_v2.yaml",
                     "configs/generation/runtime_config_v4.json",
                     "configs/generation/backend_native_chat_v2.json"):
        bind(root / relative)
    qwen_route = _function_ast(root / "scripts/run_maideup_generation_v3.py", "render_qwen_direct_response")
    require(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "apply_chat_template"
                and any(k.arg == "enable_thinking" and isinstance(k.value, ast.Constant)
                        and k.value.value is False for k in n.keywords) for n in ast.walk(qwen_route)),
            "STOP: Qwen native route lacks enable_thinking=False")
    architecture_modules = {
        "qwen35_9b": "qwen3_5", "gemma3_12b": "gemma3", "llama31_8b_instruct": "llama",
        "ministral_8b": "mistral", "aya_expanse_8b": "cohere", "command_r7b": "cohere2",
        "phi_4": "phi3", "pangea_7b": "llava_next"}
    models = []
    for model in source_registry["models"]:
        backend = model["backend_id"]
        module = architecture_modules[backend]
        model_source = bind(TRANSFORMERS / f"models/{module}/modeling_{module}.py")
        definitions = [n for n in ast.parse(model_source).body if isinstance(n, ast.ClassDef)
                       and n.name == model["architecture"]]
        require(len(definitions) == 1 and any(isinstance(b, ast.Name) and b.id == "GenerationMixin"
                                              for b in definitions[0].bases),
                "STOP: native generation path unresolved: " + backend)
        require(not any(isinstance(n, ast.FunctionDef) and n.name == "generate"
                        for n in definitions[0].body), "STOP: model overrides native generate")
        path = Path(model["local_path"])
        require(path.is_dir(), "STOP: local checkpoint path unavailable: " + backend)
        metadata = []
        for name, expected in (("config.json", model["config_sha256"]),
                               ("tokenizer_config.json", model["tokenizer_config_sha256"]),
                               (model["chat_template_source"].split(":")[0],
                                model["chat_template_source_sha256"])):
            actual = file_sha(path / name)
            require(actual == expected, "STOP: registry metadata drift: " + backend + "/" + name)
            metadata.append({"path": str(path / name), "sha256": actual})
        if backend == "qwen35_9b":
            template = (path / model["chat_template_source"]).read_text(encoding="utf-8")
            require("enable_thinking is false" in template, "STOP: Qwen template toggle missing")
        # EOS/pad are passed through the new pairwise kwargs function, never inferred from old decoding.
        kwargs = protocol.generation_kwargs(model["native_eos_token_ids"], model["native_pad_token_id"])
        require(all(kwargs[k] == v for k, v in protocol.GENERATION_KWARGS.items()), "decoding propagation")
        models.append({"backend_id": backend, "native_generation_mixin": True,
                       "metadata_bindings": metadata, "pairwise_generation_kwargs": kwargs})
    return {"status": "STATICALLY_COMPATIBLE_NOT_GENERATION_QUALIFIED",
            "top_k_zero_semantics": "top-k filtering disabled",
            "inspection_method": "source AST and explicit metadata reads; no ML imports",
            "source_bindings": sources, "models": models}


def make_contracts(root=ROOT):
    protocol.template_text()
    source = read_json(root / JUDGE_REL)
    require(tuple(source["backend_order"]) == BACKENDS
            and tuple(m["backend_id"] for m in source["models"]) == BACKENDS, "eight-judge identity/order")
    require(all(not any("batch" in key for key in m) for m in source["models"]),
            "source registry contains unexpected batch fields")
    evidence = static_runtime_audit(root, source)
    routes = {
        "qwen35_9b": "run_maideup_generation_v3.render_qwen_direct_response",
        "gemma3_12b": "run_maideup_generation_v3.render_gemma_processor_inputs",
        "phi_4": "run_maideup_generation_v4.render_phi_inputs",
        "pangea_7b": "run_maideup_generation_v4.render_pangea_inputs"}
    judges = []
    for m in source["models"]:
        b = m["backend_id"]
        judges.append({
            "pairwise_judge_id": "pairwise_primary_v1::" + b,
            "canonical_backend_id": b,
            "model_binding": m,
            "loader_adapter_route": "scripts/run_maideup_generation_v4.py::BackendAdapterV4.load",
            "tokenizer_processor_source": m["local_path"],
            "native_template_route": routes.get(b, "run_maideup_generation_v2.BackendAdapterV2.prepare_text_only_inputs"),
            "native_template_interface": m["chat_template_interface"],
            "thinking_configuration": "enable_thinking=False" if b == "qwen35_9b" else "not_applicable",
            "native_eos_token_ids": m["native_eos_token_ids"],
            "native_pad_token_id": m["native_pad_token_id"],
            "pad_handling": m.get("pad_behavior", "explicit native pad ID"),
            "generation_kwargs_route": "maideup_pairwise_primary_v1_protocol.generation_kwargs",
            "future_generation_route": "loaded adapter._model.generate(**native_inputs, **pairwise_generation_kwargs)",
            "historical_generate_wrappers_authorized": False,
            "prompt_contract_id": protocol.PROMPT_ID, "parser_contract_id": protocol.PARSER_ID,
            "decoding_contract_id": protocol.DECODING_ID, "reference_batch_size": 1,
            "production_batch_status": "UNQUALIFIED",
            "rendered_chat_qualification_status": "PENDING_CHECKPOINT_5"})
    execution_schema = {
        "type": "object", "required": sorted(protocol.EXECUTION_FIELDS), "additionalProperties": False,
        "properties": {name: {"type": "integer" if name in {"decoding_seed", "pass_order"} else "string"}
                       for name in sorted(protocol.EXECUTION_FIELDS)}}
    prompt = {"schema_version": "maideup_pairwise_primary_prompt_contract_v1",
              "contract_id": protocol.PROMPT_ID, "experiment_id": protocol.EXPERIMENT_ID,
              "template_path": str(CONFIG_REL / "primary_prompt_v1.txt"),
              "template_sha256": protocol.PROMPT_SHA, "template_byte_length": 830,
              "encoding": "UTF-8", "line_breaks": "LF", "bom": False, "trailing_newline": False,
              "message_structure": [{"role": "user", "content": "rendered_user_content"}],
              "system_message": False, "demonstrations": False, "anti_position_instruction": False,
              "renderer_inputs": ["language", "review_A_text", "review_B_text"],
              "text_transformations": "one simultaneous placeholder substitution; no other transformations",
              "messages_hash_serialization": {"ensure_ascii": False, "separators": [",", ":"],
                                               "key_order": ["role", "content"], "trailing_newline": False},
              "execution_record_schema": execution_schema,
              "blind_store_fields": sorted(protocol.BLIND_FIELDS)}
    parser = {"schema_version": "maideup_pairwise_primary_parser_contract_v1",
              "contract_id": protocol.PARSER_ID, "experiment_id": protocol.EXPERIMENT_ID,
              "required_keys": ["review_A", "review_B"], "additional_keys": False,
              "labels": ["HUMAN", "AI GENERATED"], "each_label_exactly_once": True,
              "key_order": "either", "outer_whitespace": "JSON whitespace only (space, tab, CR, LF)",
              "duplicate_keys": "reject", "non_string_values": "reject",
              "fences": "reject", "multiple_objects": "reject", "normalization": False,
              "repair": False, "semantic_reprompt": False, "preserve_raw_output": True,
              "invalid_terminal_status": "model_invalid", "infrastructure_retry_implemented": False,
              "implementation": "scripts/maideup_pairwise_primary_v1_protocol.py::parse_response"}
    decoding = {"schema_version": "maideup_pairwise_primary_decoding_contract_v1",
                "contract_id": protocol.DECODING_ID, "experiment_id": protocol.EXPERIMENT_ID,
                "generation_kwargs": protocol.GENERATION_KWARGS,
                "top_k_semantics": "top-k filtering disabled", "fresh_conversation_per_trial": True,
                "native_chat_template": True, "constrained_decoding": False,
                "thinking_disabled_where_applicable": True, "semantic_reprompt": False,
                "seed_source": "frozen pair manifest seed_R1/seed_R2/seed_R3",
                "seed_application": "one frozen trial seed per future native generation invocation",
                "generation_kwargs_route": "maideup_pairwise_primary_v1_protocol.generation_kwargs",
                "native_eos_pad_source": str(JUDGE_REL),
                "generation_qualification_status": "PENDING_CHECKPOINT_5"}
    registry = {"schema_version": "maideup_pairwise_primary_judge_runtime_registry_v1",
                "runtime_contract_id": protocol.RUNTIME_ID, "experiment_id": protocol.EXPERIMENT_ID,
                "source_registry": {"path": str(JUDGE_REL), "sha256": file_sha(root / JUDGE_REL)},
                "judge_order": [j["pairwise_judge_id"] for j in judges], "judges": judges,
                "logical_message_roles": ["user"],
                "rendered_chat_qualification_status": "PENDING_CHECKPOINT_5",
                "production_batch_status": "UNQUALIFIED", "static_compatibility": evidence}
    return dict(zip(CONTRACT_NAMES, (prompt, parser, decoding, registry)))


def validate_pairs(pairs, expected_count):
    require(len(pairs) == expected_count, "pair count")
    require(len({p["pair_id"] for p in pairs}) == expected_count, "duplicate pair identity")
    require(len({p["target_id"] for p in pairs}) == expected_count, "duplicate target identity")
    require([p["target_id"] for p in pairs] == sorted(p["target_id"] for p in pairs), "frozen pair order")
    for p in pairs:
        require(p["experiment_id"] == protocol.EXPERIMENT_ID and p["root_seed"] == protocol.ROOT_SEED,
                "pair experiment identity")
        require(p["pair_id"] == "pairwise_primary_v1::" + p["target_id"], "pair identity")
        require(p["language"] in protocol.LANGUAGES, "pair language")
        require(p["assigned_generator"] in BACKENDS, "pair generator")
        require(p["human_record_id"] != p["ai_record_id"], "source record collision")
        for orient in ("o1", "o2"):
            require({p[f"{orient}_review_A_source"], p[f"{orient}_review_B_source"]} == {"HUMAN", "AI"},
                    "pair source labels")
            for side in ("A", "B"):
                source = "human" if p[f"{orient}_review_{side}_source"] == "HUMAN" else "ai"
                for suffix in ("record_id", "rendered_review_sha256"):
                    require(p[f"{orient}_review_{side}_{suffix}"] == p[f"{source}_{suffix}"], "pair source binding")
        for suffix in ("record_id", "source", "rendered_review_sha256"):
            require(p["o1_review_A_" + suffix] == p["o2_review_B_" + suffix]
                    and p["o1_review_B_" + suffix] == p["o2_review_A_" + suffix], "pair swap")
        seeds = [p["seed_" + repeat] for repeat in ("R1", "R2", "R3")]
        require(all(type(seed) is int and 0 <= seed < 2**63 for seed in seeds)
                and len(set(seeds)) == 3, "pair repeat seeds")


def selected_texts(pairs, source_path):
    needed = {}
    for p in pairs:
        for source in ("human", "ai"):
            record_id = p[source + "_record_id"]
            require(record_id not in needed, "duplicate selected source record identity")
            needed[record_id] = p[source + "_rendered_review_sha256"]
    texts = {}
    for row in jsonl(source_path):
        key = row["record_id"]
        if key not in needed:
            continue
        require(key not in texts, "duplicate selected authoritative source")
        text = row["rendered_review_text"]
        require(type(text) is str and protocol.text_sha(text) == needed[key]
                and row["rendered_review_sha256"] == needed[key], "authoritative selected text hash")
        texts[key] = text
    require(set(texts) == set(needed), "missing selected authoritative reviews")
    return texts


def expected_trials(pairs, texts):
    for order, (pass_id, suffix, orientation, repeat) in enumerate(protocol.PASSES, 1):
        for pair in pairs:
            orient = orientation.lower()
            execution = {"schema_version": protocol.EXECUTION_SCHEMA,
                         "experiment_id": protocol.EXPERIMENT_ID,
                         "trial_id": pair["pair_id"] + "::" + suffix,
                         "pair_id": pair["pair_id"], "pass_id": pass_id, "pass_order": order,
                         "orientation": orientation, "repeat_id": repeat, "language": pair["language"],
                         "decoding_seed": pair["seed_" + repeat],
                         "prompt_contract_id": protocol.PROMPT_ID,
                         "decoding_contract_id": protocol.DECODING_ID, "runtime_contract_id": protocol.RUNTIME_ID}
            source_fields = {}
            review_texts = []
            for side in ("A", "B"):
                prefix = f"review_{side}_"
                record_id = pair[f"{orient}_{prefix}record_id"]
                execution[prefix + "blind_key"] = protocol.blind_review_key(pair["pair_id"], record_id)
                execution[prefix + "rendered_review_sha256"] = pair[f"{orient}_{prefix}rendered_review_sha256"]
                source_fields[prefix + "record_id"] = record_id
                source_fields[prefix + "source"] = pair[f"{orient}_{prefix}source"]
                review_texts.append(texts[record_id])
            user_hash, messages_hash = protocol.prompt_hashes(protocol.render_messages(pair["language"], *review_texts))
            execution.update(user_content_sha256=user_hash, messages_sha256=messages_hash)
            protocol.validate_execution_record(execution)
            scientific = dict(execution, **source_fields)
            scientific.update(schema_version=protocol.SCIENTIFIC_SCHEMA, target_id=pair["target_id"],
                              assigned_generator=pair["assigned_generator"], pair_manifest_sha256=PAIR_SHA,
                              pair_freeze_sha256=FREEZE_SHA, pair_schema_version=pair["schema_version"],
                              pair_contract_version=pair["contract_version"],
                              pair_hash_contract_version=pair["hash_contract_version"])
            yield scientific, execution


def build_trial_files(pairs, texts, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    with (output_dir / OUTPUT_NAMES[0]).open("xb") as blind:
        for pair in pairs:
            for source in ("human", "ai"):
                record_id = pair[source + "_record_id"]
                key = protocol.blind_review_key(pair["pair_id"], record_id)
                require(key not in seen, "blind key collision")
                seen.add(key)
                row = {"schema_version": protocol.BLIND_SCHEMA, "experiment_id": protocol.EXPERIMENT_ID,
                       "blind_review_key": key, "rendered_review_text": texts[record_id],
                       "rendered_review_sha256": pair[source + "_rendered_review_sha256"]}
                protocol.validate_blind_record(row)
                write_row(blind, row)
    with (output_dir / OUTPUT_NAMES[1]).open("xb") as scientific, (output_dir / OUTPUT_NAMES[2]).open("xb") as execution:
        for s, e in expected_trials(pairs, texts):
            write_row(scientific, s)
            write_row(execution, e)


def validate_trial_files(pairs, texts, output_dir):
    """Read back both layers, verify exact frozen bindings and every blind join."""
    reviews = {}
    for row in jsonl(output_dir / OUTPUT_NAMES[0]):
        protocol.validate_blind_record(row)
        key = row["blind_review_key"]
        require(key not in reviews, "duplicate blind key")
        reviews[key] = row
    require(len(reviews) == 2 * len(pairs), "blind count")
    for pair in pairs:
        for source in ("human", "ai"):
            rid = pair[source + "_record_id"]
            key = protocol.blind_review_key(pair["pair_id"], rid)
            require(key in reviews and reviews[key]["rendered_review_text"] == texts[rid]
                    and reviews[key]["rendered_review_sha256"] == pair[source + "_rendered_review_sha256"],
                    "blind/source exact binding")
    ids, references = set(), Counter()
    pass_counts, pair_counts = Counter(), Counter()
    o1, seeds = {}, {}
    invariant = Counter()
    sentinel = object()
    actual_s = jsonl(output_dir / OUTPUT_NAMES[1])
    actual_e = jsonl(output_dir / OUTPUT_NAMES[2])
    for expected, scientific, execution in itertools.zip_longest(
            expected_trials(pairs, texts), actual_s, actual_e, fillvalue=sentinel):
        require(expected is not sentinel and scientific is not sentinel and execution is not sentinel,
                "trial row count/layer join mismatch")
        s, e = expected
        protocol.validate_execution_record(execution)
        require(scientific == s and execution == e, "trial exact identity/order/provenance mismatch")
        require(execution["trial_id"] not in ids, "duplicate trial ID")
        ids.add(execution["trial_id"])
        pass_counts[execution["pass_id"]] += 1
        pair_counts[execution["pair_id"]] += 1
        for side in ("A", "B"):
            references[execution[f"review_{side}_blind_key"]] += 1
        protocol.messages_for_execution(execution, reviews)
        pid = execution["pair_id"]
        order = execution["pass_order"]
        if order == 1:
            o1[pid] = execution
            seeds[pid] = {execution["decoding_seed"]}
        elif order == 2:
            first = o1[pid]
            require(execution["decoding_seed"] == first["decoding_seed"], "swap seed mismatch")
            invariant["swap_seed_matches"] += 1
            for suffix in ("blind_key", "rendered_review_sha256"):
                require(execution["review_A_" + suffix] == first["review_B_" + suffix]
                        and execution["review_B_" + suffix] == first["review_A_" + suffix], "exact swap mismatch")
            invariant["review_key_hash_swaps"] += 1
        else:
            first = o1[pid]
            for field in ("review_A_blind_key", "review_B_blind_key", "review_A_rendered_review_sha256",
                          "review_B_rendered_review_sha256", "user_content_sha256", "messages_sha256"):
                require(execution[field] == first[field], "repeat content mismatch")
            require(execution["decoding_seed"] not in seeds[pid], "repeat seed collision")
            seeds[pid].add(execution["decoding_seed"])
            if order == 4:
                require(len(seeds[pid]) == 3, "three distinct repeat seeds")
                invariant["o1_repeat_content_hash_matches"] += 1
                invariant["distinct_repeat_seeds"] += 1
    n = len(pairs)
    require(len(ids) == 4*n and set(pair_counts.values()) == {4} and len(pair_counts) == n, "trial universe")
    require(dict(pass_counts) == {p[0]: n for p in protocol.PASSES}, "pass counts")
    require(set(references) == set(reviews) and set(references.values()) == {4}, "blind join/orphan/reference count")
    require(all(invariant[k] == n for k in ("swap_seed_matches", "review_key_hash_swaps",
                                           "o1_repeat_content_hash_matches", "distinct_repeat_seeds")), "four-pass invariants")
    return {"pairs": n, "scientific_rows": 4*n, "execution_rows": 4*n, "unique_trial_ids": len(ids),
            "rows_per_pass": dict(pass_counts), "four_trials_per_pair": n,
            "blind_store_rows": len(reviews), "unique_blind_keys": len(reviews), "blind_key_collisions": 0,
            "unresolved_references": 0, "orphan_keys": 0, "text_hash_mismatches": 0,
            "execution_forbidden_fields": 0, "four_pass_invariants": dict(invariant)}


def run_focused_tests(root):
    results = []
    for pattern in ("test_maideup_pairwise_primary_v1_protocol.py",
                    "test_build_maideup_pairwise_primary_v1_trials.py"):
        command = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-v"]
        result = subprocess.run(command, cwd=str(root), capture_output=True, text=True)
        sys.stdout.write(result.stdout)
        sys.stdout.write(result.stderr)
        require(result.returncode == 0, "focused tests failed: " + pattern)
        require("Ran " in result.stderr and "\nOK\n" in result.stderr, "tests did not run")
        results.append({"command": command, "exit_code": result.returncode,
                        "stdout": result.stdout, "stderr": result.stderr})
    return results


def main():
    require(len(sys.argv) == 1, "Checkpoint 4 builder accepts no arguments")
    before, freeze = verify_upstream()
    contracts = make_contracts()
    output_rel = [CONFIG_REL / name for name in CONTRACT_NAMES] + [DATA_REL / name for name in OUTPUT_NAMES]
    report_rel = DATA_REL / "trial_manifest_build_report_v1.json"
    bundle_rel = CONFIG_REL / "checkpoint4_bundle_manifest_v1.json"
    require(all(not (ROOT / p).exists() for p in output_rel + [report_rel, bundle_rel]), "candidate outputs already exist")
    tests = run_focused_tests(ROOT)
    # Builder tests include a streamed source -> trial files -> readback synthetic build.
    # Full construction starts only after that small end-to-end gate passes.
    pairs = list(jsonl(ROOT / PAIR_REL))
    validate_pairs(pairs, 9599)
    source_binding = next(item for item in freeze["authoritative_inputs"] if item["path"].endswith("matched_8_backend_longform_v1.jsonl"))
    texts = selected_texts(pairs, ROOT / source_binding["path"])
    # Compact selected strings only; no release-wide dictionaries/dataframes.
    selected_utf8_bytes = sum(len(t.encode("utf-8")) for t in texts.values())
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 1024*1024, "STOP: prebuild RSS exceeds conservative gate")
    with tempfile.TemporaryDirectory(prefix="maideup_c4_candidate_") as temporary:
        stage = Path(temporary)
        for name, value in contracts.items():
            write_json(stage / CONFIG_REL / name, value)
        build_trial_files(pairs, texts, stage / DATA_REL)
        validation = validate_trial_files(pairs, texts, stage / DATA_REL)
        after, _ = verify_upstream()
        require(after == before, "frozen upstream mutated")
        require(file_sha(ROOT / JUDGE_REL) == contracts[CONTRACT_NAMES[3]]["source_registry"]["sha256"], "judge registry changed")
        own_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        require(own_rss + child_rss < 2*1024*1024, "STOP: conservative RSS bound exceeds 2 GiB")
        report = {"schema_version": "maideup_pairwise_primary_trial_build_report_v1",
                  "checkpoint_status": "PASS", "bundle_status": "BUILT_NOT_QUALIFIED",
                  "experiment_id": protocol.EXPERIMENT_ID,
                  "experiment_id_sha256": protocol.text_sha(protocol.EXPERIMENT_ID),
                  "root_seed": protocol.ROOT_SEED,
                  "frozen_upstream_before": before, "frozen_upstream_after": after,
                  "source_text_binding": dict(source_binding, whole_file_hash_recomputed=False,
                                               selected_text_hashes_verified=len(texts)),
                  "source_judge_registry": contracts[CONTRACT_NAMES[3]]["source_registry"],
                  "prompt_sha256": protocol.PROMPT_SHA, "prompt_bytes": 830,
                  "validation": validation, "focused_tests": tests,
                  "expected_future_judge_calls": 307168, "judge_expanded_calls_materialized": False,
                  "rendered_chat_qualification_status": "PENDING_CHECKPOINT_5",
                  "resource_safety": {"peak_rss_kib": own_rss, "largest_test_child_peak_rss_kib": child_rss,
                                      "conservative_combined_bound_kib": own_rss + child_rss,
                                      "selected_text_utf8_bytes": selected_utf8_bytes,
                                      "source_streaming": True, "multiprocessing": False,
                                      "model_loading": False, "inference": False, "gpu": False, "slurm": False},
                  "scientific_outcomes_computed": False, "checkpoint5_started": False,
                  "deviations": [], "blockers": []}
        write_json(stage / report_rel, report)
        output_rel.append(report_rel)
        artifact_rel = ([CONFIG_REL / "primary_prompt_v1.txt",
                         Path("scripts/maideup_pairwise_primary_v1_protocol.py"),
                         Path("scripts/build_maideup_pairwise_primary_v1_trials.py"),
                         Path("tests/test_maideup_pairwise_primary_v1_protocol.py"),
                         Path("tests/test_build_maideup_pairwise_primary_v1_trials.py")] + output_rel)
        inventory = [{"path": str(p), "sha256": file_sha(stage / p if p in output_rel else ROOT / p)} for p in artifact_rel]
        bundle = {"schema_version": "maideup_pairwise_primary_checkpoint4_bundle_v1",
                  "experiment_id": protocol.EXPERIMENT_ID, "status": "BUILT_NOT_QUALIFIED",
                  "checkpoint_status": "PASS", "artifacts": inventory,
                  "frozen_pair_manifest": {"path": str(PAIR_REL), "sha256": PAIR_SHA},
                  "frozen_pair_freeze_manifest": {"path": str(FREEZE_REL), "sha256": FREEZE_SHA},
                  "source_judge_registry": contracts[CONTRACT_NAMES[3]]["source_registry"],
                  "static_runtime_source_bindings": contracts[CONTRACT_NAMES[3]]["static_compatibility"]["source_bindings"],
                  "runtime_execution_inputs": [str(DATA_REL / OUTPUT_NAMES[0]), str(DATA_REL / OUTPUT_NAMES[2])],
                  "scientific_manifest_for_evaluation_only": str(DATA_REL / OUTPUT_NAMES[1]),
                  "reference_batch_size": 1, "production_batch_status": "UNQUALIFIED",
                  "rendered_chat_qualification_status": "PENDING_CHECKPOINT_5",
                  "production_authorized": False, "checkpoint5_started": False,
                  "candidate_change_policy": "Do not silently mutate this hashed candidate; version affected contracts if qualification requires scientific changes."}
        write_json(stage / bundle_rel, bundle)
        verify_upstream()
        # Exclusive publication prevents overwriting any existing scientific artifact.
        for p in output_rel + [bundle_rel]:
            (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
            with (stage / p).open("rb") as source, (ROOT / p).open("xb") as destination:
                shutil.copyfileobj(source, destination, length=1024*1024)
        require(verify_upstream()[0] == before, "post-publication frozen upstream mutation")
        for item in inventory:
            require(file_sha(ROOT / item["path"]) == item["sha256"], "published artifact hash mismatch")
        print(json.dumps({"checkpoint_status": "PASS", "bundle_status": "BUILT_NOT_QUALIFIED",
                          "validation": validation, "peak_rss_kib": own_rss,
                          "bundle_manifest_sha256": file_sha(ROOT / bundle_rel)}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (protocol.ProtocolError, OSError, KeyError, ValueError) as exc:
        print(("STOP" if "STOP:" in str(exc) else "FAIL") + ": " + str(exc), file=sys.stderr)
        sys.exit(1)
