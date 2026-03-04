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

# Qwen3 local model config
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


def extract_first_json_array(text: str) -> List[Any]:
    t = safe_utf8(text).strip()
    if t.startswith("```"):
        t = re.sub(r"^\s*```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t).strip()

    try:
        obj = json.loads(t)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass

    m = re.search(r"\[.*\]", t, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON array found in model output")

    obj2 = json.loads(m.group(0))
    if not isinstance(obj2, list):
        raise ValueError("Extracted JSON value is not an array")
    return obj2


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
    pool_df: Optional[pd.DataFrame],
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
    # label=1 => POS, label=0 => NEG 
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

# (optional) load a request plan from JSON, otherwise use target csv directly
def load_request_plan(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception as e:
                raise RuntimeError(f"Invalid JSON in request plan line {ln}: {e}")
            if "row_idx" not in obj:
                raise RuntimeError(f"request plan line {ln} missing row_idx")
            if "messages" not in obj:
                raise RuntimeError(f"request plan line {ln} missing messages")
            rows.append(obj)

    rows = sorted(rows, key=lambda r: int(r.get("row_idx", 0)))
    seen = set()
    for r in rows:
        idx = int(r["row_idx"])
        if idx in seen:
            raise RuntimeError(f"Duplicate row_idx in request plan: {idx}")
        seen.add(idx)
    return rows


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


def generate_seq_row(
    *,
    messages: List[Dict[str, str]],
    seed: int,
    sentiment: str,
    max_tries: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> Dict[str, Any]:
    review_text = ""
    review_score: Any = ""
    is_ok = 0
    raw_out = ""
    status = "OK"

    for attempt in range(1, max_tries + 1):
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

    return {
        "Review": review_text,
        "Review_Score": review_score,
        "is_devanagari_ok": is_ok,
        "raw_model_output": safe_utf8(raw_out),
        "status": status,
    }


def build_batch_ctx_messages(chunk_rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    payload = []
    for r in chunk_rows:
        payload.append(
            {
                "row_idx": int(r["row_idx"]),
                "messages": r["messages"],
            }
        )

    system = (
        "You are a precise generator. Return VALID JSON ONLY. "
        "No markdown, no commentary, no extra keys."
    )
    user = (
        "Generate one Nepali movie review text for each request below. "
        "Use each request's provided conversation context as instructions.\n"
        "Output STRICTLY a JSON array of length K where each item is exactly:\n"
        '{"row_idx": <int>, "text": "<review text>"}\n'
        "Do not include Review_Score here.\n"
        f"K={len(chunk_rows)}\n"
        f"REQUESTS_JSON={json.dumps(payload, ensure_ascii=False)}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_batch_response(raw: str, expected_row_idxs: List[int]) -> Tuple[Dict[int, str], str]:
    expected = set(expected_row_idxs)
    try:
        arr = extract_first_json_array(raw)
    except Exception as e:
        return {}, f"BATCH_PARSE_FAIL:{type(e).__name__}:{safe_utf8(e)}"

    valid: Dict[int, str] = {}
    notes: List[str] = []

    if len(arr) != len(expected):
        notes.append(f"len={len(arr)} expected={len(expected)}")

    for item in arr:
        if not isinstance(item, dict):
            continue
        rid = item.get("row_idx", None)
        if isinstance(rid, str) and rid.strip().isdigit():
            rid = int(rid.strip())
        elif isinstance(rid, float) and rid.is_integer():
            rid = int(rid)
        if not isinstance(rid, int) or rid not in expected:
            continue

        txt = normalize_ws(item.get("text", ""))
        if txt:
            valid[rid] = txt

    if set(valid.keys()) != expected:
        miss = sorted(list(expected - set(valid.keys())))
        notes.append(f"missing_row_idx={miss}")

    return valid, ("|".join(notes) if notes else "OK")


def coerce_runtime_rows(
    *,
    targets_df: pd.DataFrame,
    cfg: Dict[str, Any],
    prompt_lang: str,
    domain_default: str,
    fewshot_pool: Optional[pd.DataFrame],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, row in targets_df.iterrows():
        sentiment = str(row["sentiment"]).strip().upper()
        seed = int(row["seed"])
        target_id = int(row["target_id"])
        label = row["label"] if "label" in row else ""
        domain = str(row["domain"]).strip() if "domain" in row and pd.notna(row["domain"]) else domain_default

        fewshot_pairs, fewshot_ids, fewshot_k = pick_fewshot_examples(
            pool_df=fewshot_pool,
            cfg=cfg,
            sentiment=sentiment,
            domain=domain,
            prompt_lang=prompt_lang,
            seed=seed,
        )
        messages = build_messages_from_config(cfg, prompt_lang, sentiment, domain, fewshot_pairs)

        rows.append(
            {
                "row_idx": int(i),
                "target_id": target_id,
                "seed": seed,
                "label": label,
                "sentiment": sentiment,
                "domain": domain,
                "prompt_lang": prompt_lang,
                "fewshot_k": int(fewshot_k),
                "fewshot_example_ids": fewshot_ids,
                "messages": messages,
            }
        )
    return rows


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

    ap.add_argument("--request_plan_jsonl", default="")
    ap.add_argument("--gen_mode", choices=["seq", "batch_ctx"], default="seq")
    ap.add_argument("--n_total", type=int, default=0, help="0 means all rows from source")
    ap.add_argument("--call_batch_size", type=int, default=10)

    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    cfg = load_prompt_config(args.prompt_config)
    prompt_version = cfg.get("prompt_version", "unknown")

    # allow config to override decoding params
    gen_params = cfg.get("generation_params", {}) or {}
    temperature = float(gen_params.get("temperature", TEMPERATURE))
    top_p = float(gen_params.get("top_p", TOP_P))
    max_new_tokens = int(gen_params.get("max_new_tokens", MAX_NEW_TOKENS))

    # Build runtime rows either from request_plan or direct targets CSV
    runtime_rows: List[Dict[str, Any]] = []
    request_plan_path = args.request_plan_jsonl.strip()
    if request_plan_path:
        plan_rows = load_request_plan(request_plan_path)
        if args.n_total > 0:
            plan_rows = plan_rows[: args.n_total]
        for r in plan_rows:
            runtime_rows.append(
                {
                    "row_idx": int(r.get("row_idx", len(runtime_rows))),
                    "target_id": int(r.get("target_id")),
                    "seed": int(r.get("seed")),
                    "label": r.get("label", ""),
                    "sentiment": str(r.get("sentiment", "")).strip().upper(),
                    "domain": str(r.get("domain", args.domain)),
                    "prompt_lang": str(r.get("prompt_lang", args.prompt_lang)),
                    "fewshot_k": int(r.get("fewshot_k", 0)),
                    "fewshot_example_ids": str(r.get("fewshot_example_ids", "")),
                    "messages": r.get("messages", []),
                }
            )
    else:
        tdf = pd.read_csv(args.targets_csv)
        required_cols = ["target_id", "seed", "sentiment"]
        missing = [c for c in required_cols if c not in tdf.columns]
        if missing:
            raise RuntimeError(f"targets_csv missing columns: {missing}")
        if args.n_total > 0:
            tdf = tdf.head(args.n_total).copy()

        fewshot_pool = load_fewshot_pool(cfg)
        runtime_rows = coerce_runtime_rows(
            targets_df=tdf,
            cfg=cfg,
            prompt_lang=args.prompt_lang,
            domain_default=args.domain,
            fewshot_pool=fewshot_pool,
        )

    out_cols = [
        "run_id", "target_id", "seed", "label", "sentiment", "domain", "prompt_lang",
        "Review", "Review_Score", "is_devanagari_ok", "raw_model_output",
        "qwen_model_name", "prompt_version", "prompt_config",
        "fewshot_k", "fewshot_example_ids",
        "gen_mode", "request_plan_jsonl", "plan_row_idx", "batch_chunk_id", "batch_fallback_used", "batch_parse_note",
        "status",
    ]

    already = set()
    if args.resume and os.path.exists(args.out_csv):
        try:
            prev = pd.read_csv(args.out_csv)
            if "target_id" in prev.columns:
                already = set(pd.to_numeric(prev["target_id"], errors="coerce").dropna().astype(int).tolist())
        except Exception:
            already = set()

    # Non-resume runs should overwrite the file to avoid duplicate rows/header rows.
    if (not args.resume) and os.path.exists(args.out_csv):
        os.remove(args.out_csv)

    write_header = not os.path.exists(args.out_csv)
    mode = "a" if args.resume else "w"

    with open(args.out_csv, mode, newline="", encoding="utf-8", errors="replace") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        if write_header:
            w.writeheader()

        # Apply resume filter before mode-specific processing
        work_rows = [r for r in runtime_rows if (not args.resume) or (int(r["target_id"]) not in already)]

        if args.gen_mode == "seq":
            for r in work_rows:
                seq = generate_seq_row(
                    messages=r["messages"],
                    seed=int(r["seed"]),
                    sentiment=str(r["sentiment"]),
                    max_tries=int(args.max_tries),
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                )
                w.writerow(
                    {
                        "run_id": args.run_id,
                        "target_id": int(r["target_id"]),
                        "seed": int(r["seed"]),
                        "label": r.get("label", ""),
                        "sentiment": str(r.get("sentiment", "")),
                        "domain": str(r.get("domain", args.domain)),
                        "prompt_lang": str(r.get("prompt_lang", args.prompt_lang)),
                        "Review": seq["Review"],
                        "Review_Score": seq["Review_Score"],
                        "is_devanagari_ok": seq["is_devanagari_ok"],
                        "raw_model_output": seq["raw_model_output"],
                        "qwen_model_name": QWEN_MODEL_NAME,
                        "prompt_version": prompt_version,
                        "prompt_config": args.prompt_config,
                        "fewshot_k": int(r.get("fewshot_k", 0)),
                        "fewshot_example_ids": str(r.get("fewshot_example_ids", "")),
                        "gen_mode": "seq",
                        "request_plan_jsonl": request_plan_path,
                        "plan_row_idx": int(r.get("row_idx", -1)),
                        "batch_chunk_id": "",
                        "batch_fallback_used": 0,
                        "batch_parse_note": "",
                        "status": seq["status"],
                    }
                )
                f.flush()
                if args.sleep > 0:
                    time.sleep(args.sleep)

        else:
            bsz = max(1, int(args.call_batch_size))
            for chunk_id in range(0, len(work_rows), bsz):
                chunk = work_rows[chunk_id : chunk_id + bsz]
                chunk_no = (chunk_id // bsz) + 1
                expected_row_idxs = [int(x["row_idx"]) for x in chunk]

                batch_messages = build_batch_ctx_messages(chunk)
                raw_batch = qwen_generate(
                    batch_messages,
                    seed=int(chunk[0]["seed"]),
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                )
                valid_texts, parse_note = parse_batch_response(raw_batch, expected_row_idxs)

                for r in chunk:
                    row_idx = int(r["row_idx"])
                    fallback_used = 0
                    review = ""
                    review_score: Any = ""
                    is_ok = 0
                    raw_out = raw_batch
                    status = "OK_BATCH"

                    txt = normalize_ws(valid_texts.get(row_idx, ""))
                    if txt:
                        review = txt
                        is_ok = is_devanagari_only(review)
                        if is_ok != 1:
                            txt = ""

                    if not txt:
                        fallback_used = 1
                        seq = generate_seq_row(
                            messages=r["messages"],
                            seed=int(r["seed"]),
                            sentiment=str(r["sentiment"]),
                            max_tries=int(args.max_tries),
                            temperature=temperature,
                            top_p=top_p,
                            max_new_tokens=max_new_tokens,
                        )
                        review = seq["Review"]
                        review_score = seq["Review_Score"]
                        is_ok = seq["is_devanagari_ok"]
                        raw_out = seq["raw_model_output"]
                        status = f"{seq['status']}|BATCH_FALLBACK"

                    w.writerow(
                        {
                            "run_id": args.run_id,
                            "target_id": int(r["target_id"]),
                            "seed": int(r["seed"]),
                            "label": r.get("label", ""),
                            "sentiment": str(r.get("sentiment", "")),
                            "domain": str(r.get("domain", args.domain)),
                            "prompt_lang": str(r.get("prompt_lang", args.prompt_lang)),
                            "Review": review,
                            "Review_Score": review_score,
                            "is_devanagari_ok": is_ok,
                            "raw_model_output": safe_utf8(raw_out),
                            "qwen_model_name": QWEN_MODEL_NAME,
                            "prompt_version": prompt_version,
                            "prompt_config": args.prompt_config,
                            "fewshot_k": int(r.get("fewshot_k", 0)),
                            "fewshot_example_ids": str(r.get("fewshot_example_ids", "")),
                            "gen_mode": "batch_ctx",
                            "request_plan_jsonl": request_plan_path,
                            "plan_row_idx": row_idx,
                            "batch_chunk_id": int(chunk_no),
                            "batch_fallback_used": int(fallback_used),
                            "batch_parse_note": parse_note,
                            "status": status,
                        }
                    )
                    f.flush()
                if args.sleep > 0:
                    time.sleep(args.sleep)

    print(f"Wrote: {args.out_csv}")


if __name__ == "__main__":
    main()
