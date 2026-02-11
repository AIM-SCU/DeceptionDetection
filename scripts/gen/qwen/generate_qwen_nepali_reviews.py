#!/usr/bin/env python3
import os
import re
import csv
import json
import time
import random
import argparse
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------------------
# Qwen3 local model config
# ---------------------------
QWEN_MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "/WAVE/datasets/oignat_lab/QWEN3")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("TOP_P", "1.0"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "260"))

_tokenizer = None
_model = None

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def safe_utf8(x: Any) -> str:
    if x is None:
        return ""
    if not isinstance(x, str):
        x = str(x)
    return x.encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", safe_utf8(s).strip())


def _seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def load_prompt_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "prompt_version" not in cfg:
        raise RuntimeError("prompt_config missing required key: prompt_version")
    if "system_prompt" not in cfg or "user_prompt_templates" not in cfg:
        raise RuntimeError("prompt_config must include system_prompt and user_prompt_templates")
    return cfg


def extract_first_json(text: str) -> Dict[str, Any]:
    t = safe_utf8(text).strip()

    if t.startswith("```"):
        t = re.sub(r"^\s*```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t).strip()

    i = t.find("{")
    if i < 0:
        raise ValueError(f"No '{{' found. Got: {t[:200]}")

    decoder = json.JSONDecoder()
    obj, _end = decoder.raw_decode(t[i:])
    if not isinstance(obj, dict):
        raise ValueError("First JSON value is not an object/dict.")
    return obj


def is_devanagari_only(text: str) -> int:
    s = safe_utf8(text)
    if LATIN_RE.search(s):
        return 0
    if not DEVANAGARI_RE.search(s):
        return 0
    return 1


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

    # keep only clean Devanagari rows (and non-empty)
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
    """
    Returns:
      (messages_pairs, example_ids_str, k_used)

    messages_pairs is a list like:
      [{"role":"user","content":...}, {"role":"assistant","content":"{...json...}"} , ...]
    """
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

    # map label -> sentiment
    # label=1 => POS, label=0 => NEG (your dataset)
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

    # prompts used for examples: reuse the same final user prompt template
    sys_prompt = cfg["system_prompt"][prompt_lang.lower()]
    user_tmpl = cfg["user_prompt_templates"][sentiment][prompt_lang.lower()]
    user_prompt = user_tmpl.format(domain=domain)

    # choose score ranges from config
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

        # track example ids deterministically: use pool row number + original label
        example_ids.append(f"poolrow={int(ex.name)};label={int(ex[label_col])}")

    # Note: system prompt is not included here; caller will include it once.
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


def qwen_generate(messages: List[Dict[str, str]], seed: int, temperature: float, top_p: float, max_new_tokens: int) -> str:
    tokenizer, model = _load_qwen()
    _seed_everything(seed)

    chat_text = _apply_chat_template(tokenizer, messages)
    inputs = tokenizer([chat_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            max_new_tokens=int(max_new_tokens),
        )

    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return safe_utf8(tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--domain", default="movie")
    ap.add_argument("--prompt_lang", choices=["nepali", "english"], default="nepali")
    ap.add_argument("--prompt_config", required=True, help="JSON prompt config (tracks prompt_version + fewshot settings)")
    ap.add_argument("--max_tries", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    cfg = load_prompt_config(args.prompt_config)
    prompt_version = cfg.get("prompt_version", "unknown")

    # (optional) allow config to override decoding params
    gen_params = cfg.get("generation_params", {}) or {}
    temperature = float(gen_params.get("temperature", TEMPERATURE))
    top_p = float(gen_params.get("top_p", TOP_P))
    max_new_tokens = int(gen_params.get("max_new_tokens", MAX_NEW_TOKENS))

    # Load targets
    tdf = pd.read_csv(args.targets_csv)
    required_cols = ["target_id", "seed", "sentiment"]
    missing = [c for c in required_cols if c not in tdf.columns]
    if missing:
        raise RuntimeError(f"targets_csv missing columns: {missing}")

    # Few-shot pool (optional)
    fewshot_pool = load_fewshot_pool(cfg)

    out_cols = [
        "run_id", "target_id", "seed", "label", "sentiment", "domain", "prompt_lang",
        "Review", "Review_Score", "is_devanagari_ok", "raw_model_output",
        "qwen_model_name", "prompt_version", "prompt_config",
        "fewshot_k", "fewshot_example_ids",
        "status"
    ]

    already = set()
    if args.resume and os.path.exists(args.out_csv):
        try:
            prev = pd.read_csv(args.out_csv)
            if "target_id" in prev.columns:
                already = set(prev["target_id"].astype(int).tolist())
        except Exception:
            already = set()

    write_header = not (args.resume and os.path.exists(args.out_csv))

    with open(args.out_csv, "a", newline="", encoding="utf-8", errors="replace") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        if write_header:
            w.writeheader()

        for _, row in tdf.iterrows():
            tid = int(row["target_id"])
            if args.resume and tid in already:
                continue

            seed = int(row["seed"])
            sentiment = str(row["sentiment"]).strip().upper()
            label = row["label"] if "label" in row else ""

            fewshot_pairs, fewshot_ids, fewshot_k = pick_fewshot_examples(
                pool_df=fewshot_pool,
                cfg=cfg,
                sentiment=sentiment,
                domain=args.domain,
                prompt_lang=args.prompt_lang,
                seed=seed,
            )

            messages = build_messages_from_config(cfg, args.prompt_lang, sentiment, args.domain, fewshot_pairs)

            review_text = ""
            review_score: Any = ""
            is_ok = 0
            raw_out = ""
            status = "OK"

            for attempt in range(1, args.max_tries + 1):
                try:
                    raw_out = qwen_generate(
                        messages,
                        seed=seed + (attempt - 1),
                        temperature=temperature,
                        top_p=top_p,
                        max_new_tokens=max_new_tokens,
                    )
                    obj = extract_first_json(raw_out)

                    review_text = normalize_ws(obj.get("Review", ""))
                    review_score = obj.get("Review_Score", "")

                    if isinstance(review_score, str) and review_score.strip().isdigit():
                        review_score = int(review_score.strip())

                    is_ok = is_devanagari_only(review_text)
                    if is_ok != 1:
                        status = "RETRY_NON_DEVANAGARI"
                        continue

                    # Score sanity
                    if isinstance(review_score, int):
                        if sentiment == "POS" and not (7 <= review_score <= 10):
                            status = "WARN_SCORE_OUT_OF_RANGE_POS"
                        elif sentiment == "NEG" and not (1 <= review_score <= 6):
                            status = "WARN_SCORE_OUT_OF_RANGE_NEG"
                        else:
                            status = "OK"
                    else:
                        status = "WARN_SCORE_NOT_INT"

                    break

                except Exception as e:
                    status = f"FAIL_ATTEMPT_{attempt}: {type(e).__name__}: {safe_utf8(e)}"
                    if not raw_out:
                        raw_out = status

            w.writerow({
                "run_id": args.run_id,
                "target_id": tid,
                "seed": seed,
                "label": label,
                "sentiment": sentiment,
                "domain": args.domain,
                "prompt_lang": args.prompt_lang,
                "Review": review_text,
                "Review_Score": review_score,
                "is_devanagari_ok": is_ok,
                "raw_model_output": safe_utf8(raw_out),
                "qwen_model_name": QWEN_MODEL_NAME,
                "prompt_version": prompt_version,
                "prompt_config": args.prompt_config,
                "fewshot_k": fewshot_k,
                "fewshot_example_ids": fewshot_ids,
                "status": status,
            })
            f.flush()

            if args.sleep > 0:
                time.sleep(args.sleep)

    print(f"Wrote: {args.out_csv}")


if __name__ == "__main__":
    main()
