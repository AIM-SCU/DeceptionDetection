#!/usr/bin/env python3
"""Parser A: hand-written delimiter/string grammar; raw-only recovery."""
import hashlib
import json
import re
from pathlib import Path

CONTRACT_PATH = Path(__file__).resolve().parents[1] / 'configs/judge/maideup_pairwise_primary_v1/relaxed_parser_sensitivity_contract_v1.json'
RULES = json.loads(CONTRACT_PATH.read_bytes())
WS = ' \t\r\n'

class Rejected(ValueError):
    pass

def reject(reason):raise Rejected(reason)

def string_at(text, at):
    quote=text[at]
    if quote not in ('"',"'"):reject('EXPECTED_QUOTED_STRING')
    at+=1;json_body=[]
    while at<len(text):
        ch=text[at];at+=1
        if ch==quote:
            try:return json.loads('"'+''.join(json_body)+'"'),at,quote
            except ValueError:reject('INVALID_STRING_ESCAPE')
        if ord(ch)<32:reject('UNESCAPED_CONTROL_CHARACTER')
        if ch=='\\':
            if at==len(text):reject('INCOMPLETE_ESCAPE')
            nxt=text[at];at+=1
            if nxt=="'" and quote=="'":json_body.append("'")
            elif nxt in '"\\/bfnrt':json_body.append('\\'+nxt)
            elif nxt=='u':
                digits=text[at:at+4]
                if len(digits)!=4 or not all(c in '0123456789abcdefABCDEF' for c in digits):reject('INVALID_UNICODE_ESCAPE')
                json_body.append('\\u'+digits);at+=4
            else:reject('UNSUPPORTED_ESCAPE')
        elif ch=='"':json_body.append('\\"')
        else:json_body.append(ch)
    reject('UNCLOSED_STRING')

def flat_objects(text):
    spans=[];at=0;opened=None
    while at<len(text):
        ch=text[at]
        if ch in ('"',"'"):
            _,at,_=string_at(text,at);continue
        if ch=='{':
            if opened is not None:reject('NESTED_JSON_STRUCTURE')
            opened=at
        elif ch=='}':
            if opened is None:reject('UNBALANCED_JSON_STRUCTURE')
            spans.append((opened,at+1));opened=None
        at+=1
    if opened is not None:reject('INCOMPLETE_JSON_STRUCTURE')
    return spans

def harmless(text):
    if not text.strip(WS):return True
    if not text.isascii():return False
    if re.search(r'\b(?:review[_ ]?[ab]|label_[ab]|b)\b',text,re.I|re.A):return False
    if any(not(ch.isalpha() or ch in RULES['surrounding_prose_allowed_punctuation'] or ch in WS) for ch in text):return False
    words=re.findall(r'[A-Za-z]+',text.lower())
    return all(word in RULES['surrounding_prose_vocabulary'] for word in words)

def object_pairs(body):
    at=1;pairs=[];single=False;trailing=False
    def skip(pos):
        while pos<len(body) and body[pos] in WS:pos+=1
        return pos
    at=skip(at)
    if body[at:]=='}':return pairs,single,trailing
    while at<len(body):
        key,at,quote=string_at(body,at);single|=quote=="'";at=skip(at)
        if body[at:at+1]!=':':reject('EXPECTED_COLON')
        at=skip(at+1)
        value,at,quote=string_at(body,at);single|=quote=="'";pairs.append((key,value));at=skip(at)
        if body[at:at+1]=='}' and at+1==len(body):return pairs,single,trailing
        if body[at:at+1]!=',':reject('EXPECTED_COMMA_OR_END')
        at=skip(at+1)
        if body[at:]=='}':trailing=True;return pairs,single,trailing
    reject('INCOMPLETE_OBJECT')

def plain_pairs(text):
    # Only complete two-clause plain text, no prose extraction or positional lists.
    pieces=re.split(r'[,;\n]',text)
    clauses=[p.strip(WS) for p in pieces if p.strip(WS)]
    if len(clauses)!=2:reject('PLAIN_TEXT_NOT_TWO_CLAUSES')
    pairs=[];single=False
    for clause in clauses:
        match=re.fullmatch(r'([^:=]+?)\s*[:=]\s*(.+)',clause,re.A)
        if not match:reject('PLAIN_TEXT_NO_EXPLICIT_MAPPING')
        key=match[1].strip(WS);value=match[2].strip(WS)
        if key not in RULES['key_aliases']:reject('UNKNOWN_KEY')
        if value.startswith(('"',"'")):
            value,end,quote=string_at(value,0)
            if end!=len(match[2].strip(WS)):reject('PLAIN_TEXT_TRAILING_CONTENT')
            single|=quote=="'"
        elif any(ch in value for ch in '"\'{}[]:='):reject('PLAIN_TEXT_UNSUPPORTED_CONTENT')
        pairs.append((key,value))
    return pairs,single

def recover(raw):
    """No status, judge, pass, other calls, task text or correctness arguments."""
    path=[]
    try:
        if not isinstance(raw,str):reject('RAW_RESPONSE_NOT_STRING')
        text=raw.strip(WS)
        if text!=raw:path.append('OUTER_WHITESPACE_REMOVAL')
        if not text:reject('EMPTY_RESPONSE')
        if '```' in text:
            if text.count('```')!=2:reject('MULTIPLE_OR_INCOMPLETE_MARKDOWN_FENCES')
            fence=re.fullmatch(r'```(?:json|JSON)?[ \t]*\r?\n(.*?)\r?\n```',text,re.S)
            if not fence:reject('UNSUPPORTED_MARKDOWN_ENVELOPE')
            text=fence[1].strip(WS);path.append('MARKDOWN_FENCE_REMOVAL')
        spans=flat_objects(text)
        if len(spans)>1:reject('MULTIPLE_CANDIDATE_ANSWERS')
        if spans:
            start,end=spans[0]
            if not harmless(text[:start]) or not harmless(text[end:]):reject('UNSAFE_SURROUNDING_PROSE')
            if text[:start].strip(WS) or text[end:].strip(WS):path.append('SINGLE_OBJECT_EXTRACTION')
            pairs,single,trailing=object_pairs(text[start:end])
        else:
            pairs,single=plain_pairs(text);trailing=False;path.append('PLAIN_TEXT_ASSIGNMENT_GRAMMAR')
        if single:path.append('SINGLE_QUOTE_NORMALIZATION')
        if trailing:path.append('TRAILING_COMMA_REMOVAL')
        if len(pairs)!=2:reject('NOT_EXACTLY_TWO_ASSIGNMENTS')
        assignment={};seen=set();key_changed=False;value_changed=False;value_trimmed=False
        for key,value in pairs:
            if key not in RULES['key_aliases']:reject('UNKNOWN_OR_EXTRA_KEY')
            position=RULES['key_aliases'][key]
            if position in seen:reject('DUPLICATE_POSITION_OR_KEY')
            seen.add(position);key_changed|=key!=position
            trimmed=value.strip(WS);value_trimmed|=trimmed!=value
            if trimmed not in RULES['label_aliases']:reject('UNKNOWN_LABEL')
            normalized=RULES['label_aliases'][trimmed];value_changed|=trimmed!=normalized
            assignment[position]=normalized
        if key_changed:path.append('KEY_ALIAS_NORMALIZATION')
        if value_trimmed:path.append('LABEL_WHITESPACE_NORMALIZATION')
        if value_changed:path.append('LABEL_ALIAS_NORMALIZATION')
        if set(assignment)!={'review_A','review_B'}:reject('MISSING_ASSIGNMENT')
        if set(assignment.values())!={'HUMAN','AI GENERATED'}:reject('SAME_LABEL_OR_NO_FORCED_CHOICE')
        normalized=json.dumps(assignment,sort_keys=True,separators=(',',':'),ensure_ascii=False)
        return {'recoverable':True,'assignment':assignment,'rules_applied':path,
                'normalized_representation':normalized,
                'normalized_representation_sha256':hashlib.sha256(normalized.encode()).hexdigest(),
                'rejection_reason':None}
    except (Rejected,ValueError,IndexError,RecursionError) as exc:
        return {'recoverable':False,'assignment':None,'rules_applied':path,
                'normalized_representation':None,'normalized_representation_sha256':None,
                'rejection_reason':str(exc)}
