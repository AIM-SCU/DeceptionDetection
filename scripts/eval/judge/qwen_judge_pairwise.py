#!/usr/bin/env python3
import os, re, json, csv, time, random, argparse, hashlib
from typing import Any, Dict, Optional, List, Tuple

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------
# Qwen3 local model config
# ---------------------------
QWEN_MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "/WAVE/datasets/oignat_lab/QWEN3")

_tokenizer = None
_model = None

def _load_qwen():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        local_only = os.path.isdir(QWEN_MODEL_NAME)
        _tokenizer = AutoTokenizer.from_pretrained(
            QWEN_MODEL_NAME,
            local_files_only=local_only,
            trust_remote_code=True,
        )
        _model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME,
            torch_dtype="auto",
            device_map="auto",
            local_files_only=local_only,
            trust_remote_code=True,
        )
        _model.eval()
    return _tokenizer, _model

def _apply_chat_template(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

def _seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def safe_utf8(x: Any) -> str:
    if x is None:
        return ""
    if not isinstance(x, str):
        x = str(x)
    return x.encode("utf-8", errors="replace").decode("utf-8", errors="replace")

def _extract_first_json(text: str) -> Dict[str, Any]:
    t = safe_utf8(text).strip()
    # strip code fences if any
    if t.startswith("```"):
        t = re.sub(r"^\s*```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t).strip()

    # fast path: direct JSON
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # fallback: find first { ... }
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found. Got: {t[:250]}")
    cand = m.group(0).strip()
    obj = json.loads(cand)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj

def get_completion(messages: List[Dict[str, str]], seed: int, temperature: float, top_p: float, max_new_tokens: int) -> str:
    tok, model = _load_qwen()
    _seed_everything(seed)

    chat_text = _apply_chat_template(tok, messages)
    inputs = tok([chat_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            max_new_tokens=int(max_new_tokens),
            pad_token_id=tok.eos_token_id,
        )

    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return safe_utf8(tok.decode(gen_ids, skip_special_tokens=True)).strip()

def load_prompt_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ["prompt_version", "system_prompt", "user_prompt_template"]:
        if k not in cfg:
            raise RuntimeError(f"prompt_config missing required key: {k}")
    return cfg

def detect_col(df: pd.DataFrame, candidates: List[str], name: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise RuntimeError(
        f"Could not find {name} column. Tried: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )

def stable_row_id(row: pd.Series, cols: List[str]) -> str:
    key = "||".join([safe_utf8(row.get(c, "")) for c in cols])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--prompt_config", required=True)
    ap.add_argument("--seed_base", type=int, default=12345)
    ap.add_argument("--n_samples", type=int, default=1)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    cfg = load_prompt_config(args.prompt_config)
    prompt_version = cfg["prompt_version"]
    system_prompt = cfg["system_prompt"]
    user_tmpl = cfg["user_prompt_template"]
    gen_params = cfg.get("generation_params", {}) or {}
    temperature = float(gen_params.get("temperature", 0.2))
    top_p = float(gen_params.get("top_p", 1.0))
    max_new_tokens = int(gen_params.get("max_new_tokens", 220))

    df = pd.read_csv(args.in_csv)
    if args.max_rows is not None:
        df = df.head(args.max_rows).copy()

    # Try to auto-detect the pair columns (covers common naming variants)
    col_a = detect_col(
        df,
        ["real_review", "review_a", "Review_A", "text_a", "text_A", "A", "a"],
        "review A"
    )
    col_b = detect_col(
        df,
        ["gen_review", "review_b", "Review_B", "text_b", "text_B", "B", "b"],
        "review B"
    )

    # Resume set
    already = set()
    if args.resume and os.path.exists(args.out_csv):
        prev = pd.read_csv(args.out_csv)
        if "judge_row_id" in prev.columns:
            already = set(prev["judge_row_id"].astype(str).tolist())

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    need_header = not os.path.exists(args.out_csv) or os.path.getsize(args.out_csv) == 0 or not args.resume

    # Output columns = input columns + judge fields
    judge_cols = [
        "judge_row_id",
        "judge_model",
        "judge_prompt_version",
        "judge_n_samples",
        "judge_more_human",
        "judge_ai_probability_A_mean",
        "judge_ai_probability_A_std",
        "judge_ai_probability_B_mean",
        "judge_ai_probability_B_std",
        "judge_confidence_mean",
        "judge_confidence_std",
        "judge_rationale",
        "judge_raw_json",
        "judge_status",
    ]
    out_fieldnames = list(df.columns) + [c for c in judge_cols if c not in df.columns]

    with open(args.out_csv, "a", newline="", encoding="utf-8", errors="replace") as f:
        w = csv.DictWriter(f, fieldnames=out_fieldnames)
        if need_header:
            w.writeheader()

        for i, row in df.iterrows():
            rid = stable_row_id(row, cols=["target_id"] if "target_id" in df.columns else [col_a, col_b])
            if args.resume and rid in already:
                continue

            review_a = safe_utf8(row.get(col_a, ""))
            review_b = safe_utf8(row.get(col_b, ""))

            probs_a, probs_b, confs = [], [], []
            last_raw, last_err = "", None
            last_obj: Optional[Dict[str, Any]] = None

            for s in range(args.n_samples):
                seed = args.seed_base + i * 1000 + s
                user_prompt = user_tmpl.replace("{review_a}", review_a).replace("{review_b}", review_b)
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]

                try:
                    raw = get_completion(messages, seed=seed, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)
                    last_raw = raw
                    obj = _extract_first_json(raw)

                    # required keys per your config
                    for k in ["more_human","ai_probability_A","ai_probability_B","confidence","rationale"]:
                        if k not in obj:
                            raise ValueError(f"Missing key: {k}")

                    probs_a.append(float(obj["ai_probability_A"]))
                    probs_b.append(float(obj["ai_probability_B"]))
                    confs.append(float(obj["confidence"]))
                    last_obj = obj
                    last_err = None
                except Exception as e:
                    last_err = str(e)
                    continue

            out = dict(row.to_dict())
            out["judge_row_id"] = rid
            out["judge_model"] = QWEN_MODEL_NAME
            out["judge_prompt_version"] = prompt_version
            out["judge_n_samples"] = args.n_samples

            if len(probs_a) == 0 or last_obj is None:
                out["judge_more_human"] = None
                out["judge_ai_probability_A_mean"] = None
                out["judge_ai_probability_A_std"] = None
                out["judge_ai_probability_B_mean"] = None
                out["judge_ai_probability_B_std"] = None
                out["judge_confidence_mean"] = None
                out["judge_confidence_std"] = None
                out["judge_rationale"] = f"JUDGE_FAILED: {last_err}"
                out["judge_raw_json"] = last_raw
                out["judge_status"] = "FAIL"
            else:
                import math
                def mean(xs): return sum(xs) / len(xs)
                def std(xs):
                    if len(xs) <= 1: return 0.0
                    m = mean(xs)
                    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

                out["judge_more_human"] = safe_utf8(last_obj.get("more_human", ""))
                out["judge_ai_probability_A_mean"] = mean(probs_a)
                out["judge_ai_probability_A_std"] = std(probs_a)
                out["judge_ai_probability_B_mean"] = mean(probs_b)
                out["judge_ai_probability_B_std"] = std(probs_b)
                out["judge_confidence_mean"] = mean(confs)
                out["judge_confidence_std"] = std(confs)
                out["judge_rationale"] = safe_utf8(last_obj.get("rationale", ""))
                out["judge_raw_json"] = json.dumps(last_obj, ensure_ascii=False)
                out["judge_status"] = "OK"

            w.writerow(out)
            f.flush()

            if args.sleep > 0:
                time.sleep(args.sleep)

    print(f"Wrote: {args.out_csv}")

if __name__ == "__main__":
    main()
