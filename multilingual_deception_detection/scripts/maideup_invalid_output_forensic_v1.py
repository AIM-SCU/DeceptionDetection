#!/usr/bin/env python3
"""Ground-truth-blind forensic categories; never emits primary predictions."""
import json
import re

CATEGORIES = [
    'EMPTY_OR_WHITESPACE', 'TRUNCATED_OUTPUT', 'MULTIPLE_JSON_OBJECTS',
    'SAME_LABEL_BOTH_REVIEWS', 'MISSING_REVIEW_LABEL',
    'THINKING_OR_REASONING_CONTAMINATION', 'MALFORMED_JSON_RECOVERABLE_STRUCTURE',
    'EXTRA_JSON_KEYS', 'WRONG_KEY_NAMES', 'LABEL_VARIANT',
    'VALID_JSON_WRAPPED_MARKDOWN', 'VALID_JSON_WITH_SURROUNDING_TEXT',
    'PLAIN_TEXT_EXPLICIT_ASSIGNMENT', 'EXPLANATION_ONLY',
    'NONSENSICAL_OR_UNINTERPRETABLE', 'OTHER',
]
KEYS = {'review_A': 'A', 'review_B': 'B', 'A': 'A', 'B': 'B',
        'reviewA': 'A', 'reviewB': 'B', 'label_A': 'A', 'label_B': 'B',
        'Review A': 'A', 'Review B': 'B'}
LABELS = {'human': 'HUMAN', 'ai generated': 'AI GENERATED',
          'ai-generated': 'AI GENERATED', 'ai_generated': 'AI GENERATED',
          'ai': 'AI GENERATED', 'human-written': 'HUMAN', 'human written': 'HUMAN'}
FENCE = re.compile(r'\A\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*\Z', re.S | re.I)
PAIR = re.compile(r'(?<![\w])(?P<q>["\']?)(?P<key>review_A|review_B|reviewA|reviewB|label_A|label_B|Review A|Review B|A|B)(?P=q)\s*:\s*(?:"(?P<d>[^"\r\n]*)"|\'(?P<s>[^\'\r\n]*)\'|(?P<u>[^,;{}\r\n]+))')

def label(value):
    return LABELS.get(value.strip().lower()) if isinstance(value, str) else None

def objects(raw):
    """Nonoverlapping decoder spans; preserve duplicate keys as pair lists."""
    dec = json.JSONDecoder(object_pairs_hook=lambda p: p)
    spans = []; at = 0
    while at < len(raw):
        start = raw.find('{', at)
        if start < 0: break
        try:
            obj, used = dec.raw_decode(raw[start:])
            spans.append((start, start + used, obj)); at = start + used
        except (ValueError, RecursionError): at = start + 1
    return spans

def scan_pairs(raw):
    return [(m.group('key'), m.group('d') if m.group('d') is not None else
             m.group('s') if m.group('s') is not None else m.group('u').strip())
            for m in PAIR.finditer(raw)]

def procedure_one(raw):
    """JSON decoder, or complete line grammar. No malformed JSON repair."""
    spans = objects(raw)
    if len(spans) != 1:
        if spans or '{' in raw or '}' in raw: return None
        # Plain text must consist solely of two explicit assignment clauses.
        clauses = re.split(r'[;\n]+', raw.strip())
        clauses = [c.strip() for c in clauses if c.strip()]
        if len(clauses) != 2: return None
        pairs = []
        for clause in clauses:
            if ':' not in clause: return None
            key, val = clause.split(':', 1)
            if key.strip() not in KEYS: return None
            pairs.append((key.strip(), val.strip()))
    else:
        start, end, pairs = spans[0]
        # External prose is accepted only if it contains no possible assignment,
        # reasoning, uncertainty or other label-bearing assertion.
        external = raw[:start] + raw[end:]
        if re.search(r'\b(?:human|ai|review|probably|maybe|either|think|reason|analysis)\b|<(?:think|analysis)', external, re.I):
            return None
        if raw.count('{') != 1 or raw.count('}') != 1: return None
        if any(not isinstance(v, str) for _, v in pairs): return None
        if len({k for k, _ in pairs}) != len(pairs): return None
        if any(k not in KEYS for k, _ in pairs): return None
    mapped = [(KEYS.get(k), label(v)) for k, v in pairs]
    if len(mapped) != 2 or {k for k, _ in mapped} != {'A','B'}: return None
    if {v for _, v in mapped} != {'HUMAN','AI GENERATED'}: return None
    return tuple(v for _, v in sorted(mapped))

def classify(raw, cap_hit, stop_reason, second):
    """Only the raw response and termination metadata cross this boundary."""
    spans = objects(raw); lexical = scan_pairs(raw)
    pairs = spans[0][2] if len(spans) == 1 else lexical
    usable = [(KEYS[k], label(v)) for k, v in pairs if k in KEYS and label(v)]
    sides = {k for k, _ in usable}; flags = set(); details = []
    first = procedure_one(raw)
    # Independent procedure must concur; classifications never become predictions.
    if first is not None and second is not None and first == second:
        recovery = 'RECOVERABLE_UNAMBIGUOUS'
    elif first is not None or second is not None or len(spans) > 1 or (
            sides == {'A','B'} and ({v for _,v in usable} == {'HUMAN','AI GENERATED'} or len(usable) > 2)):
        recovery = 'AMBIGUOUS'
    else: recovery = 'NONRECOVERABLE'
    if not raw.strip(): flags.add('EMPTY_OR_WHITESPACE')
    if len(spans) > 1: flags.add('MULTIPLE_JSON_OBJECTS')
    if len(usable) == 2 and sides == {'A','B'} and len({v for _,v in usable}) == 1:
        flags.add('SAME_LABEL_BOTH_REVIEWS')
    if len(sides) == 1: flags.add('MISSING_REVIEW_LABEL')
    reasoning = bool(re.search(r'<(?:think|analysis)>|\b(?:let me think|chain of thought|because|therefore)\b|\b(?:reasoning|analysis):', raw, re.I))
    if reasoning: flags.add('THINKING_OR_REASONING_CONTAMINATION')
    # A cap hit is not alone evidence of an incomplete answer.
    incomplete = cap_hit and stop_reason == 'max_new_tokens' and recovery != 'RECOVERABLE_UNAMBIGUOUS' and sides != {'A','B'}
    if incomplete: flags.add('TRUNCATED_OUTPUT')
    if not spans and lexical and ('{' in raw or '}' in raw or re.search(r'"(?:review_A|review_B|reviewA|reviewB|label_A|label_B|A|B)"\s*:', raw)):
        flags.add('MALFORMED_JSON_RECOVERABLE_STRUCTURE')
    if len(spans) == 1:
        start, end, obj = spans[0]; keyset = {k for k,_ in obj}
        if {'review_A','review_B'} <= keyset and keyset != {'review_A','review_B'}:
            flags.add('EXTRA_JSON_KEYS')
        if keyset != {'review_A','review_B'}:
            flags.add('WRONG_KEY_NAMES')
        if any(k in KEYS and label(v) and v not in ('HUMAN','AI GENERATED') for k,v in obj):
            flags.add('LABEL_VARIANT')
        otherwise_valid = len(obj) == 2 and keyset == {'review_A','review_B'} and {v for _,v in obj if isinstance(v,str)} == {'HUMAN','AI GENERATED'}
        fence = FENCE.fullmatch(raw)
        if otherwise_valid and fence and fence.group(1).strip() == raw[start:end].strip():
            flags.add('VALID_JSON_WRAPPED_MARKDOWN')
        elif otherwise_valid and (raw[:start].strip() or raw[end:].strip()):
            flags.add('VALID_JSON_WITH_SURROUNDING_TEXT')
        if len(keyset) != len(obj): details.append('DUPLICATE_JSON_KEYS')
        if any(not isinstance(v,str) for _,v in obj): details.append('NON_STRING_VALUE')
        if keyset == {'review_A','review_B'} and any(label(v) is None for _,v in obj):
            details.append('UNKNOWN_OR_UNUSABLE_LABEL')
    if not spans and '{' not in raw and recovery == 'RECOVERABLE_UNAMBIGUOUS':
        flags.add('PLAIN_TEXT_EXPLICIT_ASSIGNMENT')
    if raw.strip() and not spans and not lexical and re.search(r'\b(?:review|human|generated|artificial|text|language|writing|cannot|unable|sorry)\b',raw,re.I):
        flags.add('EXPLANATION_ONLY')
    if raw.strip() and recovery == 'NONRECOVERABLE' and not flags:
        flags.add('NONSENSICAL_OR_UNINTERPRETABLE')
    if not flags: flags.add('OTHER')
    ordered = [c for c in CATEGORIES if c in flags]
    return {'primary_failure_reason': ordered[0], 'all_failure_flags': ordered,
            'secondary_structure_details': details, 'recoverability': recovery,
            'independent_procedures_agree': first is not None and first == second,
            'diagnostic_procedure_disagreement': (first is None) != (second is None) or
                (first is not None and second is not None and first != second)}
