#!/usr/bin/env python3
"""
qwen_judge_single.py

LLM-as-judge (single-review) using local Qwen3.
- Reads a generator CSV (movie reviews, etc.)
- For each row, prompts judge to output STRICT JSON:
  { "prediction": "HUMAN"/"AI", "ai_probability": 0-1, "confidence": 0-1, "rationale": <= 40 words }
- Supports n_samples self-consistency + resume (append mode)

Key robustness features:
- Safe templating: substitutes only known placeholders like {review_text} and keeps all other braces literal.
- JSON extraction from messy outputs (code fences, extra text).
- Streaming append to out_csv (no duplicate headers).
"""

import os
import re
import json
import csv
import time
import math
import random
import argparse
import hashlib
from typing import Any, Dict, Optional, List

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------
# Qwen3 model backend config
# ---------------------------
QWEN_MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "/WAVE/datasets/oignat_lab/QWEN3")

_tokenizer = None
_model = None

def _load_qwen():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME, local_files_only=True)
        _model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME,
            torch_dtype="auto",
            device_map="auto",
            local_files_only=True,
        )
        _model.eval()
    return _tokenizer, _model

def _seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_completion_from_messages(messages, seed: int, temperature: float, top_p: float, max_new_tokens: int) -> str:
    tokenizer, model = _load_qwen()
    _seed_everything(seed)

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):]
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()

# ---------------------------
# Utilities
# ---------------------------

def safe_utf8(x: Any) -> str:
    try:
        s = str(x)
    except Exception:
        s = repr(x)
    return s.encode("utf-8", errors="replace").decode("utf-8", errors="replace")

def _extract_first_json(text: str) -> str:
    t = (text or "").strip()
    # strip code fences
    t = re.sub(r"^\s*```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)

    # fast path: already pure JSON
    try:
        json.loads(t)
        return t
    except Exception:
        pass

    # fallback: first {...}
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in model output. Got: {t[:250]}")
    candidate = m.group(0)
    json.loads(candidate)  # validate
    return candidate

def stable_row_id(row: pd.Series, cols_for_id: List[str]) -> str:
    key_parts = [safe_utf8(row.get(c, "")) for c in cols_for_id]
    key = "||".join(key_parts)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

def require_cols(df: pd.DataFrame, cols: List[str], name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Missing required columns for {name}: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

def detect_col(df: pd.DataFrame, candidates: List[str], purpose: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise RuntimeError(
        f"Could not find {purpose} column. Tried: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )

def safe_format_braces(template: str, **kwargs) -> str:
    """
    Safely substitute only placeholders like {review_text} (and other kwargs keys),
    while preserving all other braces literally (e.g., JSON schema blocks).

    Strategy:
      1) Replace each {key} with a unique token.
      2) Escape all remaining braces by doubling them.
      3) Replace tokens with actual values.
    """
    t = template if template is not None else ""
    tokens: Dict[str, str] = {}
    for k, v in kwargs.items():
        token = f"__FMT_{k.upper()}__"
        t = t.replace("{" + k + "}", token)
        tokens[token] = "" if v is None else str(v)

    # escape remaining braces
    t = t.replace("{", "{{").replace("}", "}}")

    # restore tokens
    for token, val in tokens.items():
        t = t.replace(token, val)

    return t

def append_row_csv(path: str, fieldnames: List[str], row: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = (not os.path.exists(path)) or (os.path.getsize(path) == 0)

    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)

def load_prompt_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ["prompt_version", "system_prompt", "user_prompt_template"]:
        if k not in cfg:
            raise RuntimeError(f"Prompt config missing key: {k}")
    genp = cfg.get("generation_params", {}) or {}
    cfg["generation_params"] = {
        "temperature": float(genp.get("temperature", 0.2)),
        "top_p": float(genp.get("top_p", 1.0)),
        "max_new_tokens": int(genp.get("max_new_tokens", 220)),
    }
    return cfg

# ---------------------------
# Main
# ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--prompt_config", required=True)
    ap.add_argument("--seed_base", type=int, default=12345)
    ap.add_argument("--n_samples", type=int, default=1, help="self-consistency samples per row")
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    cfg = load_prompt_config(args.prompt_config)
    prompt_version = cfg["prompt_version"]
    system_prompt = cfg["system_prompt"]
    user_tmpl = cfg["user_prompt_template"]
    temperature = cfg["generation_params"]["temperature"]
    top_p = cfg["generation_params"]["top_p"]
    max_new_tokens = cfg["generation_params"]["max_new_tokens"]

    df = pd.read_csv(args.in_csv)
    if args.max_rows is not None:
        df = df.head(args.max_rows).copy()

    # Detect the review column
    col_review = detect_col(df, ["Review", "review", "text", "gen_review", "review_text"], "review text")

    # Build resume set (judge_row_id)
    already = set()
    if args.resume and os.path.exists(args.out_csv) and os.path.getsize(args.out_csv) > 0:
        prev = pd.read_csv(args.out_csv)
        if "judge_row_id" in prev.columns:
            already = set(prev["judge_row_id"].astype(str).tolist())

    # Stable ID columns (prefer run_id+target_id if present)
    cols_for_id = []
    for c in ["run_id", "target_id", col_review]:
        if c in df.columns:
            cols_for_id.append(c)
    if not cols_for_id:
        cols_for_id = [col_review]

    # Define output fields (keep original columns + judge columns)
    base_fields = list(df.columns)
    judge_fields = [
        "judge_row_id",
        "judge_model",
        "judge_prompt_version",
        "judge_prompt_config",
        "judge_n_samples",
        "judge_ai_probability_mean",
        "judge_ai_probability_std",
        "judge_confidence_mean",
        "judge_confidence_std",
        "judge_label",
        "judge_rationale",
        "judge_raw_json",
        "judge_status",
    ]
    fieldnames = base_fields + [c for c in judge_fields if c not in base_fields]

    new_rows = 0

    for i, row in df.iterrows():
        rid = stable_row_id(row, cols_for_id)
        if rid in already:
            continue

        review_text = "" if pd.isna(row.get(col_review, "")) else str(row.get(col_review, "")).strip()

        # Prepare prompt
        user_prompt = safe_format_braces(
            user_tmpl,
            review_text=review_text,
        )

        probs: List[float] = []
        confs: List[float] = []
        preds: List[str] = []
        last_raw = ""
        last_err: Optional[str] = None
        last_obj: Optional[Dict[str, Any]] = None

        for s in range(args.n_samples):
            seed = args.seed_base + i * 1000 + s
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            try:
                raw = get_completion_from_messages(
                    messages,
                    seed=seed,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                )
                last_raw = raw
                obj = json.loads(_extract_first_json(raw))

                # Validate keys strictly
                for k in ["prediction", "ai_probability", "confidence", "rationale"]:
                    if k not in obj:
                        raise ValueError(f"Missing key: {k}")

                pred = str(obj.get("prediction", "")).strip().upper()
                if pred not in ("AI", "HUMAN"):
                    raise ValueError(f"Bad prediction: {pred}")

                ai_p = float(obj["ai_probability"])
                conf = float(obj["confidence"])
                rat = str(obj.get("rationale", "")).strip()

                if not (0.0 <= ai_p <= 1.0):
                    raise ValueError(f"ai_probability out of range: {ai_p}")
                if not (0.0 <= conf <= 1.0):
                    raise ValueError(f"confidence out of range: {conf}")

                probs.append(ai_p)
                confs.append(conf)
                preds.append(pred)
                last_obj = {
                    "prediction": pred,
                    "ai_probability": ai_p,
                    "confidence": conf,
                    "rationale": rat,
                }
                last_err = None

            except Exception as e:
                last_err = safe_utf8(e)
                continue

        out = dict(row.to_dict())
        out["judge_row_id"] = rid
        out["judge_model"] = QWEN_MODEL_NAME
        out["judge_prompt_version"] = prompt_version
        out["judge_prompt_config"] = args.prompt_config
        out["judge_n_samples"] = args.n_samples

        if len(probs) == 0 or last_obj is None:
            out["judge_ai_probability_mean"] = None
            out["judge_ai_probability_std"] = None
            out["judge_confidence_mean"] = None
            out["judge_confidence_std"] = None
            out["judge_label"] = None
            out["judge_rationale"] = f"JUDGE_FAILED: {last_err}"
            out["judge_raw_json"] = last_raw
            out["judge_status"] = "JUDGE_FAILED"
        else:
            p_mean = sum(probs) / len(probs)
            c_mean = sum(confs) / len(confs)
            p_std = math.sqrt(sum((x - p_mean) ** 2 for x in probs) / max(1, len(probs) - 1)) if len(probs) > 1 else 0.0
            c_std = math.sqrt(sum((x - c_mean) ** 2 for x in confs) / max(1, len(confs) - 1)) if len(confs) > 1 else 0.0

            # Majority vote label if n_samples>1
            label = max(set(preds), key=preds.count)

            out["judge_ai_probability_mean"] = p_mean
            out["judge_ai_probability_std"] = p_std
            out["judge_confidence_mean"] = c_mean
            out["judge_confidence_std"] = c_std
            out["judge_label"] = label
            out["judge_rationale"] = last_obj.get("rationale", "")
            out["judge_raw_json"] = json.dumps(last_obj, ensure_ascii=False)
            out["judge_status"] = "OK"

        append_row_csv(args.out_csv, fieldnames, out)
        new_rows += 1

        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"Wrote: {args.out_csv} | new rows: {new_rows}")

if __name__ == "__main__":
    main()
