from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from .config import ResolvedConfig
from .runtime.model_registry import resolve_local_model


PACKAGE_NAMES: tuple[str, ...] = (
    "torch",
    "transformers",
    "accelerate",
    "scikit-learn",
    "pandas",
    "numpy",
    "peft",
)

MODEL_METADATA_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors.index.json",
)

MATRIX_CONTRACT_ENV = "INTERIM_F1_MATRIX_CONTRACT_JSON"


def build_run_provenance(*, config: ResolvedConfig, cli_command: str, repo_root: Path) -> str:
    started_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "schema_version": 1,
        "created_at_utc": started_at,
        "started_at_utc": started_at,
        "completed_at_utc": None,
        "final_run_outcome": "running",
        "final_verifier_outcome": None,
        "run": {
            "run_id": config.run_id,
            "run_mode": config.run_mode,
            "condition": _condition_name(config),
            "language": config.language,
            "domain": config.domain,
            "generator_backend": config.generator_backend,
            "single_judge_backend": config.single_judge_backend,
            "pairwise_judge_backend": config.pairwise_judge_backend,
            "out_root": str(config.out_root),
            "run_root": str(config.run_root),
        },
        "git": _git_metadata(repo_root),
        "cli": {"command": cli_command},
        "environment": _environment_metadata(),
        "packages": _package_versions(),
        "cuda": _cuda_metadata(),
        "model": _model_metadata(config),
        "decoding": {
            "generator_temperature": config.generator_temperature,
            "generator_top_p": config.generator_top_p,
            "generator_max_new_tokens": config.generator_max_new_tokens,
            "thinking_enabled": config.thinking_enabled,
        },
        "random_seeds": {
            "seed": config.seed,
            "length_match_seed": config.length_match_seed,
            "detector_fraction_seeds": list(config.detector_fraction_seeds),
        },
        "retry_policy": {
            "length_match_mode": config.length_match_mode,
            "length_match_enforcement": config.length_match_enforcement,
            "length_match_max_attempts": config.length_match_max_attempts,
            "length_match_accept_best_on_failure": config.length_match_accept_best_on_failure,
            "length_match_best_attempt_metric": config.length_match_best_attempt_metric,
            "generated_text_wrapper_policy": config.generated_text_wrapper_policy,
        },
        "input_split_contract": {
            "human_dataset": str(config.human_dataset),
            "split_manifest": str(config.split_manifest),
            "gen_prompt_config": str(config.gen_prompt_config),
            "single_judge_prompt_config": str(config.single_judge_prompt_config),
            "pairwise_judge_prompt_config": str(config.pairwise_judge_prompt_config),
        },
        "detector": {
            "detector_backend": config.detector_backend,
            "tfidf_ngram_min": config.tfidf_ngram_min,
            "tfidf_ngram_max": config.tfidf_ngram_max,
            "tfidf_char_ngram_min": config.tfidf_char_ngram_min,
            "tfidf_char_ngram_max": config.tfidf_char_ngram_max,
            "tfidf_lr_c": config.tfidf_lr_c,
            "tfidf_lr_max_iter": config.tfidf_lr_max_iter,
        },
        "stage_status": "written_at_bootstrap_before_stage_execution",
    }
    matrix_contract = matrix_contract_from_environment()
    if matrix_contract is not None:
        payload["matrix"] = matrix_contract
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def build_matrix_contract(*, matrix: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    return {
        "matrix_id": matrix.get("matrix_id"),
        "experiment": matrix.get("experiment"),
        "cell_id": cell.get("cell_id"),
        "condition": cell.get("condition"),
        "generator_backend": cell.get("generator_backend"),
        "run_id": cell.get("run_id"),
        "run_mode": matrix.get("run_mode", cell.get("run_mode")),
        "output_root": matrix.get("output_root"),
        "expected_counts": cell.get("expected_counts"),
        "retry_policy": matrix.get("retry_policy"),
        "required_stage_contract": matrix.get("required_stage_contract"),
        "prompt_config_paths": {
            "generation": cell.get("gen_prompt_config"),
            "single_judge": cell.get("single_judge_prompt_config"),
            "pairwise_judge": cell.get("pairwise_judge_prompt_config"),
        },
        "split_contract": {
            "human_dataset": cell.get("human_dataset"),
            "split_manifest": cell.get("split_manifest"),
            "expected_counts": cell.get("expected_counts"),
        },
    }


def matrix_contract_from_environment() -> dict[str, Any] | None:
    raw = os.environ.get(MATRIX_CONTRACT_ENV)
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{MATRIX_CONTRACT_ENV} must be a JSON object") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{MATRIX_CONTRACT_ENV} must be a JSON object")
    return payload


def upsert_matrix_provenance(
    provenance_path: Path,
    *,
    matrix_contract: dict[str, Any],
    repo_root: Path,
    run_id: str,
    run_mode: str | None,
    final_run_outcome: str,
    final_verifier_outcome: str | None,
    completed: bool,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    if provenance_path.exists():
        payload = json.loads(provenance_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"expected provenance JSON object: {provenance_path}")
    else:
        payload = {
            "schema_version": 1,
            "created_at_utc": now,
            "started_at_utc": now,
            "run": {
                "run_id": run_id,
                "run_mode": run_mode,
                "condition": matrix_contract.get("condition"),
                "generator_backend": matrix_contract.get("generator_backend"),
            },
            "git": _git_metadata(repo_root),
        }
    payload.setdefault("schema_version", 1)
    payload.setdefault("created_at_utc", now)
    payload.setdefault("started_at_utc", now)
    run_payload = payload.get("run") if isinstance(payload.get("run"), dict) else {}
    run_payload["run_id"] = run_id
    if run_mode is not None:
        run_payload["run_mode"] = run_mode
    if matrix_contract.get("condition") is not None:
        run_payload.setdefault("condition", matrix_contract.get("condition"))
    if matrix_contract.get("generator_backend") is not None:
        run_payload.setdefault("generator_backend", matrix_contract.get("generator_backend"))
    payload["run"] = run_payload
    payload["matrix"] = matrix_contract
    payload.setdefault("git", _git_metadata(repo_root))
    payload["completed_at_utc"] = now if completed else None
    payload["final_run_outcome"] = final_run_outcome
    payload["final_verifier_outcome"] = final_verifier_outcome
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _condition_name(config: ResolvedConfig) -> str:
    prompt_name = config.gen_prompt_config.name
    if config.language == "english":
        return "english_lenmatched"
    if "fs2" in prompt_name:
        return "nepali_fs2_lenmatched"
    if "zs" in prompt_name:
        return "nepali_zs_lenmatched"
    return f"{config.language}_{config.domain}"


def _git_metadata(repo_root: Path) -> dict[str, Any]:
    return {
        "repo_root": str(repo_root),
        "commit_sha": _run_git(repo_root, "rev-parse", "HEAD"),
        "branch": _run_git(repo_root, "branch", "--show-current"),
        "dirty_status": _run_git(repo_root, "status", "--short", "--untracked-files=all"),
    }


def update_run_provenance_outcome(
    provenance_path: Path,
    *,
    final_run_outcome: str,
    final_verifier_outcome: str | None,
) -> None:
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["final_run_outcome"] = final_run_outcome
    payload["final_verifier_outcome"] = final_verifier_outcome
    provenance_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _run_git(repo_root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ("git", *args),
            cwd=repo_root,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _environment_metadata() -> dict[str, Any]:
    return {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package_name in PACKAGE_NAMES:
        try:
            versions[package_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            versions[package_name] = None
    return versions


def _cuda_metadata() -> dict[str, Any]:
    payload: dict[str, Any] = {"torch_cuda_available": None, "torch_cuda_version": None, "visible_gpus": []}
    try:
        import torch  # type: ignore

        payload["torch_cuda_available"] = bool(torch.cuda.is_available())
        payload["torch_cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception as exc:  # pragma: no cover - environment dependent.
        payload["torch_error"] = type(exc).__name__

    try:
        completed = subprocess.run(
            ("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError:
        return payload
    if completed.returncode == 0:
        payload["visible_gpus"] = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return payload


def _model_metadata(config: ResolvedConfig) -> dict[str, Any]:
    try:
        resolved = resolve_local_model(
            config.generator_backend,
            model_path_override=config.generator_model_path_override,
        )
    except Exception as exc:
        return {
            "backend_key": config.generator_backend,
            "local_path": str(config.generator_model_path_override) if config.generator_model_path_override else None,
            "metadata_files": {},
            "metadata_error": f"{type(exc).__name__}: {exc}",
        }
    model_path = resolved.model_path
    metadata_files = {}
    for relative_name in MODEL_METADATA_FILES:
        path = model_path / relative_name
        if path.exists() and path.is_file():
            metadata_files[relative_name] = {
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    return {
        "backend_key": resolved.spec.backend_name,
        "loader_kind": resolved.spec.loader_kind,
        "local_path": str(model_path),
        "adapter_path": str(config.generator_adapter_path) if config.generator_adapter_path is not None else None,
        "metadata_files": metadata_files,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
