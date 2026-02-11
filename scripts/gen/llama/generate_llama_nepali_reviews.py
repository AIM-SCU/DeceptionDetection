#!/usr/bin/env python3
import os
import re
import json
import time
import csv
import random
import argparse
from typing import Dict, List, Any, Optional, Tuple

import pandas as pd
import torch
import transformers
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

MODEL_ID = os.environ.get("LLAMA_MODEL_ID", "/WAVE/datasets/oignat_lab/Meta-Llama-3.1-8B-Instruct")

MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "260"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("TOP_P", "1.0"))

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")



def safe_utf8(x: Any) -> str:
    if x is None:
        return ""
    if not isinstance(x, str):
        x = str(x)
    return x.encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", safe_utf8(s).strip())


def is_devanagari_only(text: str) -> int:
    s = safe_utf8(text)
    if LATIN_RE.search(s):
        return 0
    if not DEVANAGARI_RE.search(s):
        return 0
    return 1


def _seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def append_row_csv(out_csv: str, fieldnames: List[str], row: Dict[str, Any]):
    clean = {}
    for k in fieldnames:
        v = row.get(k, "")
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        if v is None:
            v = ""
        if not isinstance(v, (int, float)):
            v = safe_utf8(v)
        clean[k] = v

    need_header = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, "a", newline="", encoding="utf-8", errors="replace") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if need_header:
            w.writeheader()
        w.writerow(clean)
        f.flush()


def load_prompt_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "prompt_version" not in cfg:
        raise RuntimeError("prompt_config missing required key: prompt_version")
    if "system_prompt" not in cfg or "user_prompt_templates" not in cfg:
        raise RuntimeError("prompt_config must include system_prompt and user_prompt_templates")
    return cfg


def load_fewshot_pool(cfg: Dict[str, Any]) -> Optional[pd.DataFrame]:
    fs = cfg.get("fewshot", {}) or {}
    if not fs.get("enabled", False):
        return None

    train_csv = fs.get("train_csv")
    if not train_csv:
        raise RuntimeError("fewshot.enabled=true but fewshot.train_csv missing in prompt_config")

    df = pd.read_csv(train_csv)
    text_col = fs.get("text_col", "review_text")
    label_col = fs.get("label_col", "label")
    if text_col not in df.columns or label_col not in df.columns:
        raise RuntimeError(f"fewshot train_csv missing required cols: {text_col}, {label_col}")

    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str).map(normalize_ws)
    df = df[df[text_col].str.strip() != ""]
    df = df[df[text_col].map(lambda s: is_devanagari_only(s) == 1)]
    return df.reset_index(drop=True)


def pick_fewshot_examples(
    pool_df: pd.DataFrame,
    cfg: Dict[str, Any],
    sentiment: str,
    domain: str,
    prompt_lang: str,
    seed: int,
) -> Tuple[List[Dict[str, str]], str, int]:
    fs = cfg.get("fewshot", {}) or {}
    if not fs.get("enabled", False) or pool_df is None or len(pool_df) == 0:
        return [], "", 0

    k = int(fs.get("k", 0))
    if k <= 0:
        return [], "", 0

    text_col = fs.get("text_col", "review_text")
    label_col = fs.get("label_col", "label")
    match_sent = bool(fs.get("match_sentiment", True))
    seed_offset = int(fs.get("seed_offset", 0))

    rng = random.Random(int(seed) + seed_offset)

    if match_sent:
        want_label = 1 if sentiment == "POS" else 0
        cand = pool_df[pool_df[label_col].astype(int) == want_label]
    else:
        cand = pool_df
    cand = cand.reset_index(drop=True)
    if len(cand) == 0:
        return [], "", 0

    k_used = min(k, len(cand))
    idxs = rng.sample(range(len(cand)), k_used)

    pl = prompt_lang.lower()
    user_tmpl = cfg["user_prompt_templates"][sentiment][pl]
    user_prompt = user_tmpl.format(domain=domain)

    if sentiment == "POS":
        smin = int(fs.get("pos_score_min", 7))
        smax = int(fs.get("pos_score_max", 10))
    else:
        smin = int(fs.get("neg_score_min", 1))
        smax = int(fs.get("neg_score_max", 6))

    pairs: List[Dict[str, str]] = []
    example_ids: List[str] = []
    for j in idxs:
        ex = cand.iloc[j]
        ex_text = normalize_ws(ex[text_col])
        ex_score = rng.randint(smin, smax)
        assistant_obj = {"Review": ex_text, "Review_Score": ex_score}

        pairs.append({"role": "user", "content": user_prompt})
        pairs.append({"role": "assistant", "content": json.dumps(assistant_obj, ensure_ascii=False)})

        example_ids.append(f"poolrow={int(ex.name)};label={int(ex[label_col])}")

    return pairs, "|".join(example_ids), k_used


def build_messages_from_config(
    cfg: Dict[str, Any],
    prompt_lang: str,
    sentiment: str,
    domain: str,
    fewshot_pairs: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    pl = prompt_lang.lower()
    system_prompt = cfg["system_prompt"][pl]
    user_tmpl = cfg["user_prompt_templates"][sentiment][pl]
    user_prompt = user_tmpl.format(domain=domain)

    messages = [{"role": "system", "content": system_prompt}]
    if fewshot_pairs:
        messages.extend(fewshot_pairs)
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _extract_first_json_obj(text: str) -> Optional[Dict[str, Any]]:
    """
    Best-effort: return the first JSON *object* (dict) found in the text.
    Uses JSONDecoder.raw_decode from the first '{' like your Qwen script.
    """
    t = safe_utf8(text).strip()

    # strip accidental code fences
    if t.startswith("```"):
        t = re.sub(r"^\s*```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t).strip()

    # collapse doubled quotes seen in some llama outputs
    for _ in range(3):
        t = t.replace('""', '"')

    i = t.find("{")
    if i < 0:
        return None

    try:
        obj, _end = json.JSONDecoder().raw_decode(t[i:])
    except Exception:
        return None

    # Sometimes model returns a JSON *string* that itself contains JSON-ish content
    if isinstance(obj, str):
        inner = obj.strip()
        j = inner.find("{")
        if j >= 0:
            try:
                obj2, _ = json.JSONDecoder().raw_decode(inner[j:])
                if isinstance(obj2, dict):
                    return obj2
            except Exception:
                return None
        return None

    if isinstance(obj, dict):
        return obj

    return None


def _extract_score_any(text: str) -> Optional[int]:
    """
    Pull an integer 1..10 score from common patterns, including Devanagari digits.
    """
    t = safe_utf8(text).translate(DEV_DIGITS)
    for _ in range(3):
        t = t.replace('""', '"')

    pats = [
        r'(?i)"?Review_Score"?\s*:\s*([0-9]{1,2})',
        r'(?i)\breview[_\s]*score\b\s*[:=]\s*([0-9]{1,2})',
        r'([0-9]{1,2})\s*/\s*10',
    ]
    for p in pats:
        m = re.search(p, t)
        if m:
            s = int(m.group(1))
            if 1 <= s <= 10:
                return s
    return None


def _try_salvage_kv_or_freeform(text: str) -> Optional[Dict[str, Any]]:
    """
    Salvage when the model prints:
      - freeform Nepali text + Review_Score: N
      - Review: ... (possibly unquoted)
      - doubled quotes, etc.
    If Review key is missing, we treat the *remaining text* (minus score lines) as Review.
    """
    t = safe_utf8(text).translate(DEV_DIGITS)
    for _ in range(3):
        t = t.replace('""', '"')

    score = _extract_score_any(t)
    if score is None:
        return None

    # Try explicit Review field first
    m_review = re.search(r'(?i)"?Review"?\s*:\s*"([^"]+)"', t, flags=re.DOTALL)
    if not m_review:
        m_review = re.search(r'(?i)"?Review"?\s*:\s*([^\n\r]+)', t)

    if m_review:
        review_val = normalize_ws(m_review.group(1).strip().strip('"'))
    else:
        # Fallback: use the whole text minus obvious score lines as the Review
        review_val = t
        review_val = re.sub(r'(?i)"?Review_Score"?\s*:\s*[0-9]{1,2}', " ", review_val)
        review_val = re.sub(r'(?i)\breview[_\s]*score\b\s*[:=]\s*[0-9]{1,2}', " ", review_val)
        review_val = re.sub(r'[0-9]{1,2}\s*/\s*10', " ", review_val)
        review_val = review_val.strip().strip('"').strip("'").strip()
        review_val = normalize_ws(review_val)

    if not review_val:
        return None

    return {"Review": review_val, "Review_Score": score}



def _validate_obj(obj: Dict[str, Any]) -> Tuple[str, int]:
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")

    if "Review" not in obj:
        raise ValueError("Missing key: Review")
    if "Review_Score" not in obj:
        raise ValueError("Missing key: Review_Score")

    review = normalize_ws(obj.get("Review", ""))
    if not review:
        raise ValueError("Empty Review")

    score = obj.get("Review_Score", None)
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if not isinstance(score, int):
        raise ValueError("Review_Score is not an integer")
    if not (1 <= score <= 10):
        raise ValueError("Review_Score out of 1..10")

    return review, score


class LlamaGenerator:
    def __init__(self, model_id: str):
        self.pipe = transformers.pipeline(
            "text-generation",
            model=model_id,
            device_map="auto",
            dtype=torch.bfloat16,
        )
        try:
            self.pipe.tokenizer.pad_token_id = self.pipe.tokenizer.eos_token_id
            self.pipe.model.config.pad_token_id = self.pipe.tokenizer.eos_token_id
        except Exception:
            pass

    def generate(self, messages: List[Dict[str, str]], seed: int, temperature: float, top_p: float, max_new_tokens: int) -> str:
        _seed_everything(seed)
        tok = self.pipe.tokenizer
        prompt_text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        outs = self.pipe(
            prompt_text,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            return_full_text=False,
        )
        return safe_utf8(outs[0].get("generated_text", "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--domain", default="movie")
    ap.add_argument("--prompt_lang", choices=["nepali", "english"], default="nepali")
    ap.add_argument("--prompt_config", required=True)
    ap.add_argument("--max_tries", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    cfg = load_prompt_config(args.prompt_config)
    prompt_version = cfg.get("prompt_version", "unknown")

    gen_params = cfg.get("generation_params", {}) or {}
    temperature = float(gen_params.get("temperature", TEMPERATURE))
    top_p = float(gen_params.get("top_p", TOP_P))
    max_new_tokens = int(gen_params.get("max_new_tokens", MAX_NEW_TOKENS))

    targets = pd.read_csv(args.targets_csv)
    if "domain" not in targets.columns:
        targets["domain"] = args.domain
    else:
        targets["domain"] = args.domain

    already_ok = set()
    if args.resume and os.path.exists(args.out_csv):
        try:
            prev = pd.read_csv(args.out_csv)
            if "target_id" in prev.columns and "status" in prev.columns:
                ok_prev = prev[prev["status"] == "OK"]["target_id"]
                already_ok = set(ok_prev.astype(int).tolist())
        except Exception:
            already_ok = set()

    fieldnames = [
        "run_id",
        "target_id",
        "seed",
        "label",
        "sentiment",
        "domain",
        "prompt_lang",
        "Review",
        "Review_Score",
        "is_devanagari_ok",
        "raw_model_output",
        "llama_model_name",
        "prompt_version",
        "prompt_config",
        "fewshot_k",
        "fewshot_example_ids",
        "status",
    ]

    fewshot_pool = load_fewshot_pool(cfg)
    gen = LlamaGenerator(MODEL_ID)

    new_rows = 0
    for _, row in targets.iterrows():
        target_id = int(row["target_id"]) if "target_id" in row else int(row.name)
        if args.resume and target_id in already_ok:
            continue

        seed = int(row["seed"]) if "seed" in row and pd.notna(row["seed"]) else (12345 + target_id)
        label = int(row["label"]) if "label" in row and pd.notna(row["label"]) else ""
        sentiment = str(row["sentiment"]).strip().upper() if "sentiment" in row and pd.notna(row["sentiment"]) else ""
        domain = str(row["domain"]) if "domain" in row and pd.notna(row["domain"]) else args.domain

        out_review = ""
        out_score: Any = ""
        is_ok = 0
        raw_out = ""
        status = "OK"

        fewshot_pairs, fewshot_ids, fewshot_k = pick_fewshot_examples(
            pool_df=fewshot_pool,
            cfg=cfg,
            sentiment=sentiment,
            domain=domain,
            prompt_lang=args.prompt_lang,
            seed=seed,
        )
        messages = build_messages_from_config(cfg, args.prompt_lang, sentiment, domain, fewshot_pairs)

        for attempt in range(1, args.max_tries + 1):
            try:
                raw_out = gen.generate(
                    messages,
                    seed=seed + (attempt - 1),
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                )

                # 1) Try strict JSON object extraction (best case)
                obj = _extract_first_json_obj(raw_out)

                # 2) If that fails, salvage from semi-structured / freeform outputs
                salvaged = False
                if obj is None:
                    obj = _try_salvage_kv_or_freeform(raw_out)
                    salvaged = obj is not None

                if obj is None:
                    raise ValueError(
                        "No JSON object found and salvage failed. Got: "
                        + safe_utf8(raw_out)[:250]
                    )

                # Validate schema + types/ranges
                review, score = _validate_obj(obj)

                # Must be Devanagari-only
                is_ok = is_devanagari_only(review)
                if is_ok != 1:
                    status = "RETRY_NON_DEVANAGARI"
                    continue

                out_review = review
                out_score = score
                status = "OK_SALVAGED" if salvaged else "OK"
                break

            except Exception as e:
                status = f"FAIL_ATTEMPT_{attempt}: {type(e).__name__}: {safe_utf8(e)}"

        out_row = {
            "run_id": args.run_id,
            "target_id": target_id,
            "seed": seed,
            "label": label,
            "sentiment": sentiment,
            "domain": domain,
            "prompt_lang": args.prompt_lang,
            "Review": out_review,
            "Review_Score": out_score,
            "is_devanagari_ok": is_ok,
            "raw_model_output": safe_utf8(raw_out),
            "llama_model_name": MODEL_ID,
            "prompt_version": prompt_version,
            "prompt_config": args.prompt_config,
            "fewshot_k": fewshot_k,
            "fewshot_example_ids": fewshot_ids,
            "status": status,
        }

        append_row_csv(args.out_csv, fieldnames, out_row)
        new_rows += 1

        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"Wrote: {args.out_csv} | new rows: {new_rows}")


if __name__ == "__main__":
    main()
