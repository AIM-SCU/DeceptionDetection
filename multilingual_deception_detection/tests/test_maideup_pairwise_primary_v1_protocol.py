"""Focused tests of the exact prompt, strict parser and blinding boundary."""

import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import maideup_pairwise_primary_v1_protocol as p

VALID = '{"review_A":"HUMAN","review_B":"AI GENERATED"}'
INVALID = (
    '```json\n' + VALID + '\n```', 'Here is my answer: ' + VALID,
    VALID + '\nExplanation.', VALID + VALID,
    '{"review_A":"HUMAN","review_A":"AI GENERATED","review_B":"HUMAN"}',
    '{"review_A":"HUMAN","review_B":"AI GENERATED","extra":0}',
    '{"review_A":"HUMAN"}', '[' + VALID + ']', 'null',
    '{"review_A":1,"review_B":"AI GENERATED"}',
    '{"review_A":true,"review_B":"AI GENERATED"}',
    '{"review_A":null,"review_B":"AI GENERATED"}',
    '{"review_A":[],"review_B":"AI GENERATED"}',
    '{"review_A":"TIE","review_B":"HUMAN"}',
    '{"review_A":"HUMAN","review_B":"HUMAN"}',
    '{"review_A":"AI GENERATED","review_B":"AI GENERATED"}',
    '{"review_A":"human","review_B":"AI GENERATED"}',
    '{"review_A":"HUMAN","review_B":"ai generated"}',
    '{"review_A":"HUMAN.","review_B":"AI GENERATED"}',
    '{"review_A":"HUMAN","review_B":"AI_GENERATED"}',
    '{"review_A":"HUMAN","review_B":"AI-GENERATED"}',
    '{"review_A":" HUMAN ","review_B":"AI GENERATED"}',
    '{"review_A":"HUMAN","review_B":"AI GENERATED"',
    '\ufeff' + VALID, '\u00a0' + VALID, VALID + '\u00a0',
    '{"review_A":NaN,"review_B":"HUMAN"}',
    '{"review_A":Infinity,"review_B":"HUMAN"}',
    '{"review_A":"HUMAN","review_B":"AI GENERATED",}',
    "{'review_A':'HUMAN','review_B':'AI GENERATED'}",
    '{"choice":"A"}', '{"choice":"TIE"}', '',
    '{"review_A":{"x":0,"x":1},"review_B":"HUMAN"}',
)


class PromptTests(unittest.TestCase):
    def test_exact_template_sha_and_length(self):
        raw = (p.CONFIG / "primary_prompt_v1.txt").read_bytes()
        self.assertEqual(len(raw), 830)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), p.PROMPT_SHA)

    def test_no_bom_cr_or_trailing_newline(self):
        raw = p.template_text().encode("utf-8")
        self.assertFalse(raw.startswith(b'\xef\xbb\xbf'))
        self.assertNotIn(b'\r', raw)
        self.assertTrue(raw.endswith(b'{REVIEW_B}'))

    def test_one_user_no_system(self):
        messages = p.render_messages("German", "A", "B")
        self.assertEqual(len(messages), 1)
        self.assertEqual(list(messages[0]), ["role", "content"])
        self.assertEqual(messages[0]["role"], "user")

    def test_exact_static_text_only_no_demonstrations(self):
        rendered = p.render_messages("English", "A", "B")[0]["content"]
        expected = p.template_text().format(LANGUAGE="English", REVIEW_A="A", REVIEW_B="B")
        self.assertEqual(rendered, expected)
        self.assertNotIn('{"review_A"', p.template_text())
        self.assertNotIn("position bias", p.template_text())

    def test_deterministic_rendering(self):
        self.assertEqual(p.render_messages("French", "a", "b"), p.render_messages("French", "a", "b"))

    def test_exact_raw_unicode_braces_newlines_and_spaces(self):
        a = "  Ω酒店\n{REVIEW_B}\n{LANGUAGE}\r\nHUMAN\t "
        b = "\n한국어 {nested} AI GENERATED\n"
        content = p.render_messages("Korean", a, b)[0]["content"]
        before, after = p.template_text().split("{REVIEW_A}")
        self.assertEqual(content.encode("utf-8"),
                         (before.format(LANGUAGE="Korean") + a + after.replace("{REVIEW_B}", b)).encode("utf-8"))

    def test_renderer_api_has_only_allowed_inputs(self):
        sig = inspect.signature(p.render_messages)
        self.assertEqual(list(sig.parameters), ["language", "review_A_text", "review_B_text"])
        self.assertTrue(all(v.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD for v in sig.parameters.values()))
        for forbidden in ("source", "assigned_generator", "target_id", "record_id", "correct_answer",
                          "sentiment", "city", "hotel"):
            with self.subTest(forbidden=forbidden), self.assertRaises(TypeError):
                p.render_messages("English", "a", "b", **{forbidden: "secret"})

    def test_noncanonical_language_rejected(self):
        with self.assertRaises(p.ProtocolError):
            p.render_messages("en", "a", "b")

    def test_nonstring_reviews_rejected(self):
        with self.assertRaises(p.ProtocolError):
            p.render_messages("English", {"source": "HUMAN"}, "b")

    def test_hashes_use_exact_prechat_serialization(self):
        messages = p.render_messages("Chinese", "酒店\n", "B{}")
        content_sha, messages_sha = p.prompt_hashes(messages)
        self.assertEqual(content_sha, hashlib.sha256(messages[0]["content"].encode("utf-8")).hexdigest())
        raw = json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertEqual(messages_sha, hashlib.sha256(raw).hexdigest())
        self.assertNotIn(b'\\u9152', raw)

    def test_wrong_template_bytes_fail(self):
        with patch.object(Path, "read_bytes", return_value=b"modified"), self.assertRaises(p.ProtocolError):
            p.template_text()


class ParserTests(unittest.TestCase):
    def test_human_a(self):
        self.assertEqual(p.parse_response(VALID), {"review_A": "HUMAN", "review_B": "AI GENERATED"})

    def test_ai_a(self):
        self.assertEqual(p.parse_response('{"review_A":"AI GENERATED","review_B":"HUMAN"}')["review_A"], "AI GENERATED")

    def test_either_key_order(self):
        self.assertEqual(p.parse_response('{"review_B":"AI GENERATED","review_A":"HUMAN"}'), p.parse_response(VALID))

    def test_json_whitespace(self):
        self.assertEqual(p.parse_response(' \t\r\n{ "review_A" : "HUMAN",\n "review_B" : "AI GENERATED" } \n'), p.parse_response(VALID))

    def test_all_invalid_synthetic_cases(self):
        for raw in INVALID:
            with self.subTest(raw=raw), self.assertRaises(p.ProtocolError):
                p.parse_response(raw)

    def test_duplicate_json_keys_explicit(self):
        with self.assertRaisesRegex(p.ProtocolError, "duplicate JSON key"):
            p.parse_response('{"review_A":"HUMAN","review_A":"AI GENERATED","review_B":"HUMAN"}')

    def test_raw_invalid_output_preserved_terminal(self):
        for raw in INVALID:
            with self.subTest(raw=raw):
                result = p.response_record(raw)
                self.assertEqual(result["raw_output"], raw)
                self.assertEqual(result["status"], "model_invalid")
                self.assertIsNone(result["parsed_output"])

    def test_raw_valid_output_preserved(self):
        raw = "\n\t" + VALID + " \r\n"
        result = p.response_record(raw)
        self.assertEqual(result["raw_output"], raw)
        self.assertEqual(result["status"], "model_valid")

    def test_bytes_not_silently_decoded(self):
        with self.assertRaises(p.ProtocolError):
            p.parse_response(VALID.encode("utf-8"))


class RuntimePrimitiveTests(unittest.TestCase):
    def test_blind_key_full_frozen_digest(self):
        payload = "MAIDEUP_PAIRWISE_PRIMARY_V1|9043916140201550164|BLIND_REVIEW_KEY|pair|record"
        expected = "blind_review_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
        self.assertEqual(p.blind_review_key("pair", "record"), expected)

    def test_blind_keys_distinct_per_pair_and_record(self):
        self.assertEqual(len({p.blind_review_key(pair, record) for pair in ("p1", "p2")
                              for record in ("human::x", "generated::backend::x")}), 4)

    def test_exact_frozen_sampling_values(self):
        expected = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                        num_beams=1, max_new_tokens=64, num_return_sequences=1)
        self.assertEqual(p.GENERATION_KWARGS, expected)
        kwargs = p.generation_kwargs([1, 106], 0)
        self.assertEqual(kwargs, dict(expected, eos_token_id=[1, 106], pad_token_id=0))

    def test_absent_native_pad_is_preserved(self):
        self.assertNotIn("pad_token_id", p.generation_kwargs([2], None))

    def test_invalid_eos_and_pad_rejected(self):
        for eos, pad in (([], 0), ([True], 0), ([-1], 0), ([1], True), ([1], -1)):
            with self.subTest(eos=eos, pad=pad), self.assertRaises(p.ProtocolError):
                p.generation_kwargs(eos, pad)

    def test_no_historical_or_model_dependency(self):
        tree = ast.parse(Path(p.__file__).read_text())
        names = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        names += [alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names]
        self.assertEqual(set(names), {"hashlib", "json", "re", "pathlib"})
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                             and n.func.attr in {"generate", "from_pretrained"} for n in ast.walk(tree)))


if __name__ == "__main__":
    unittest.main()
