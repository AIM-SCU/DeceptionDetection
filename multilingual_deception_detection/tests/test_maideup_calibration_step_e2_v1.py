"""Independent small normalization examples for E2 extraction."""

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_maideup_calibration_step_e2_v1.py"
spec = importlib.util.spec_from_file_location("calibration_e2", SCRIPT)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ConfidenceTransformationTest(unittest.TestCase):
    def test_exact_selected_label_values(self):
        # Expectations here are independently stated from the frozen prompt,
        # not calculated from the production extraction function.
        cases = [
            ('{"label":"HUMAN","confidence":0.50}', "HUMAN", "0.5", "0.50"),
            ('{"label":"AI GENERATED","confidence":0.95}', "AI GENERATED", "0.95", "0.95"),
            ('{"label":"HUMAN","confidence":1.00}', "HUMAN", "1.0", "1.00"),
            ('{"label":"AI GENERATED","confidence":0.875}', "AI GENERATED", "0.875", "0.875"),
        ]
        for raw, label, expected_normalized, expected_token in cases:
            with self.subTest(raw=raw):
                from maideup_llm_judge_protocol_v1 import parse_judge_response
                parsed = parse_judge_response(raw, "ZS_CONFIDENCE")
                self.assertEqual(parsed["label"], label)
                self.assertEqual(module.normalize_top_label_confidence(parsed, "ZS_CONFIDENCE"), expected_normalized)
                self.assertEqual(module.normalize_top_label_confidence(parsed, "FS_CONFIDENCE"), expected_normalized)
                self.assertEqual(module.raw_fields(raw, valid=True)[2], expected_token)

    def test_invalid_numeric_evidence_is_not_normalized(self):
        raw = '{"label":"HUMAN","confidence":0.00}'
        self.assertEqual(module.raw_fields(raw, valid=False), ("HUMAN", "0.00", "0.00"))
        with self.assertRaises(ValueError):
            module.normalize_top_label_confidence({"label": "HUMAN", "confidence": 0.0}, "ZS_CONFIDENCE")


if __name__ == "__main__":
    unittest.main()
