"""Small independent fixtures for protocol-native F1 and hash identities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_maideup_heatmap_step3c_v1 import direct_f1, independent_metric, metric_id, serialized_obs
from maideup_llm_judge_protocol_v1 import hard_label_metrics


def test_confusion_and_project_metric_agree() -> None:
    # Codes are TN, FP, FN, TP. The two functions read different representations.
    counts, harmonic = independent_metric(bytearray([0, 1, 2, 3, 3]))
    assert counts == (2, 1, 1, 1)
    direct = direct_f1(2, 1, 1)
    project = hard_label_metrics(
        [
            {"truth_label": "HUMAN", "label": "HUMAN"},
            {"truth_label": "HUMAN", "label": "AI GENERATED"},
            {"truth_label": "AI GENERATED", "label": "HUMAN"},
            {"truth_label": "AI GENERATED", "label": "AI GENERATED"},
            {"truth_label": "AI GENERATED", "label": "AI GENERATED"},
        ],
        expected_count=6,
    )
    assert abs(direct - harmonic) <= 1e-15
    assert abs(direct - project["f1_ai_generated"]) <= 1e-15
    assert project["n_expected"] == 6 and project["n_valid"] == 5


def test_zero_denominator_policy() -> None:
    assert direct_f1(0, 0, 0) == 0.0
    assert independent_metric(bytearray())[1] == 0.0
    assert hard_label_metrics([], expected_count=1)["f1_ai_generated"] == 0.0


def test_identity_serialization_excludes_provenance_and_metric_id_is_stable() -> None:
    assert serialized_obs("English", "t", "human::t", "HUMAN") == '["English","t","human::t","HUMAN"]'
    key = ("ZS_BINARY", "SEEN", "English", "qwen35_9b", "qwen35_9b")
    assert metric_id(key) == metric_id(tuple(key))
    assert metric_id(key) != metric_id(("ZS_CONFIDENCE", *key[1:]))
