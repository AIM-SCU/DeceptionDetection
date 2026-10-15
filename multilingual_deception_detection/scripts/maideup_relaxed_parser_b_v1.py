#!/usr/bin/env python3
"""Parser B: regex delimiter scan and Python-token grammar; no Parser A import."""
import hashlib
import io
import json
import re
import tokenize
from pathlib import Path

CONFIG=json.loads((Path(__file__).resolve().parents[1]/'configs/judge/maideup_pairwise_primary_v1/relaxed_parser_sensitivity_contract_v1.json').read_bytes())
JSON_SPACE=' \t\r\n'
DOUBLE=r'"(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*"'
SINGLE=r"'(?:[^'\\\x00-\x1f]|\\['\"\\/bfnrt]|\\u[0-9a-fA-F]{4})*'"
DELIMITERS=re.compile(DOUBLE+'|'+SINGLE+r'|[{}"\']')

class Invalid(ValueError):pass
def fail(msg):raise Invalid(msg)

def decode_string(token):
    if re.fullmatch(DOUBLE,token):return json.loads(token)
    if not re.fullmatch(SINGLE,token):fail('UNSUPPORTED_STRING_TOKEN')
    inside=token[1:-1]
    # Independently convert the enumerated single-quote dialect to JSON quoting.
    chunks=re.findall(r'\\u[0-9a-fA-F]{4}|\\.|[^\\]',inside)
    converted=[]
    for chunk in chunks:
        if chunk=="\\'":converted.append("'")
        elif chunk=='"':converted.append('\\"')
        else:converted.append(chunk)
    return json.loads('"'+''.join(converted)+'"')

def delimit(text):
    level=0;begin=None;found=[]
    for m in DELIMITERS.finditer(text):
        token=m[0]
        if token.startswith(('"',"'")):
            if len(token)==1:fail('MALFORMED_QUOTE')
            continue
        if token=='{':
            level+=1
            if level!=1:fail('NESTED_OBJECT')
            begin=m.start()
        else:
            level-=1
            if level!=0 or begin is None:fail('UNBALANCED_BRACES')
            found.append((begin,m.end()));begin=None
    if level:fail('INCOMPLETE_OBJECT')
    return found

def prose_allowed(s):
    if not s.strip(JSON_SPACE):return True
    if re.search(r'\b(?:review(?:_| )?[a-b]|label_[a-b]|b)\b',s,re.I|re.A):return False
    if re.search(r'[^A-Za-z'+re.escape(CONFIG['surrounding_prose_allowed_punctuation']+JSON_SPACE)+']',s):return False
    return set(re.findall('[A-Za-z]+',s.casefold()))<=set(CONFIG['surrounding_prose_vocabulary'])

def parse_object(s):
    outside_strings=re.sub(DOUBLE+'|'+SINGLE,'',s)
    if any(ch.isspace() and ch not in JSON_SPACE for ch in outside_strings):fail('NON_JSON_WHITESPACE')
    lexical=s.replace('\r\n','\n').replace('\r','\n')
    try:
        tokens=[t for t in tokenize.generate_tokens(io.StringIO(lexical).readline)
                if t.type not in (tokenize.ENDMARKER,tokenize.NEWLINE,tokenize.NL)]
    except (tokenize.TokenError,IndentationError):fail('TOKENIZATION_FAILED')
    if not tokens or tokens[0].string!='{' or tokens[-1].string!='}':fail('NO_FLAT_OBJECT')
    pos=1;result=[];single=False;trailing=False
    if pos==len(tokens)-1:return result,single,trailing
    while pos<len(tokens)-1:
        if pos+2>=len(tokens)-1:fail('INCOMPLETE_PAIR')
        k,colon,v=tokens[pos:pos+3]
        if k.type!=tokenize.STRING or v.type!=tokenize.STRING or colon.string!=':':fail('NOT_STRING_PAIR')
        result.append((decode_string(k.string),decode_string(v.string)))
        single|=k.string.startswith("'") or v.string.startswith("'");pos+=3
        if pos==len(tokens)-1:break
        if tokens[pos].string!=',':fail('UNEXPECTED_TOKEN')
        pos+=1
        if pos==len(tokens)-1:trailing=True;break
    return result,single,trailing

def parse_text(s):
    statements=[piece.strip(JSON_SPACE) for piece in re.split('[,;\n]',s) if piece.strip(JSON_SPACE)]
    if len(statements)!=2:fail('TEXT_REQUIRES_TWO_CLAUSES')
    result=[];single=False
    for stmt in statements:
        pieces=re.split('[:=]',stmt,maxsplit=1)
        if len(pieces)!=2:fail('NO_POSITION_MAPPING')
        k,v=(x.strip(JSON_SPACE) for x in pieces)
        if k not in CONFIG['key_aliases']:fail('UNRECOGNIZED_KEY')
        if v.startswith(('"',"'")):
            single|=v.startswith("'");v=decode_string(v)
        elif any(ch in v for ch in '"\'{}[]:='):fail('UNSUPPORTED_TEXT_VALUE')
        result.append((k,v))
    return result,single

def recover(raw):
    """Independent raw-response-only implementation of the frozen contract."""
    transformations=[]
    try:
        if type(raw) is not str:fail('NOT_A_STRING')
        content=raw.strip(JSON_SPACE)
        if content!=raw:transformations.append('OUTER_WHITESPACE_REMOVAL')
        if not content:fail('EMPTY')
        if '```' in content:
            lines=content.split('\n')
            opening_ok=re.fullmatch(r'```(?:json|JSON)?[ \t]*\r?',lines[0])
            if content.count('```')!=2 or not opening_ok or lines[-1]!='```' or len(lines)<3:fail('UNSUPPORTED_FENCES')
            # The closing delimiter must be preceded by LF or CRLF.
            content='\n'.join(lines[1:-1]).strip(JSON_SPACE)
            transformations.append('MARKDOWN_FENCE_REMOVAL')
        candidates=delimit(content)
        if len(candidates)>1:fail('MULTIPLE_ANSWERS')
        if len(candidates)==1:
            begin,end=candidates[0]
            if not prose_allowed(content[:begin]) or not prose_allowed(content[end:]):fail('NONHARMLESS_PROSE')
            if content[:begin].strip(JSON_SPACE) or content[end:].strip(JSON_SPACE):transformations.append('SINGLE_OBJECT_EXTRACTION')
            pairs,single,trailing=parse_object(content[begin:end])
        else:
            pairs,single=parse_text(content);trailing=False
            transformations.append('PLAIN_TEXT_ASSIGNMENT_GRAMMAR')
        if single:transformations.append('SINGLE_QUOTE_NORMALIZATION')
        if trailing:transformations.append('TRAILING_COMMA_REMOVAL')
        if len(pairs)!=2:fail('PAIR_COUNT')
        mapped={};key_alias=False;label_alias=False;trimmed_label=False
        for k,v in pairs:
            canonical_key=CONFIG['key_aliases'].get(k)
            if canonical_key is None:fail('EXTRA_OR_UNKNOWN_KEY')
            if canonical_key in mapped:fail('REPEATED_POSITION')
            key_alias|=k!=canonical_key
            tidy=v.strip(JSON_SPACE);trimmed_label|=tidy!=v
            canonical_label=CONFIG['label_aliases'].get(tidy)
            if canonical_label is None:fail('UNRECOGNIZED_LABEL')
            label_alias|=tidy!=canonical_label;mapped[canonical_key]=canonical_label
        if key_alias:transformations.append('KEY_ALIAS_NORMALIZATION')
        if trimmed_label:transformations.append('LABEL_WHITESPACE_NORMALIZATION')
        if label_alias:transformations.append('LABEL_ALIAS_NORMALIZATION')
        if set(mapped)!={'review_A','review_B'}:fail('NO_COMPLETE_MAPPING')
        if mapped['review_A']==mapped['review_B']:fail('SAME_LABELS')
        normalized=json.dumps(mapped,ensure_ascii=False,separators=(',',':'),sort_keys=True)
        return {'recoverable':True,'assignment':mapped,'rules_applied':transformations,
                'normalized_representation':normalized,'normalized_representation_sha256':hashlib.sha256(normalized.encode()).hexdigest(),
                'rejection_reason':None}
    except (Invalid,ValueError,IndexError,RecursionError) as exc:
        return {'recoverable':False,'assignment':None,'rules_applied':transformations,
                'normalized_representation':None,'normalized_representation_sha256':None,
                'rejection_reason':str(exc)}
