"""Deterministic top-label calibration arithmetic for frozen E3 bin memberships.

Confidence sums use exact base-10 Decimal addition of the persisted decimal
strings. Derived ratios use Python binary64 division; cell ECE uses math.fsum
over bins in ascending bin-id order. No confidence or ECE is rounded.
"""

from decimal import Decimal
from math import fsum, isclose

TOLERANCE = 1e-12


def validate_frozen_bin_assignment(bin_id, confidence, edges):
    """Check an E3 bin ID against E1B edges without assigning or changing it."""
    if bin_id not in range(len(edges) - 1):
        raise ValueError("frozen bin ID outside contract")
    value = Decimal(str(confidence))
    if not value.is_finite() or not (edges[bin_id] <= value < edges[bin_id + 1]
                                    or bin_id == len(edges) - 2 and value == edges[-1]):
        raise ValueError("confidence outside frozen bin")


def compute_bin_primitives(rows):
    """Reduce already-binned valid E3 rows; invalid rows contribute nothing."""
    bins = {}
    for row in rows:
        if row["valid_prediction"] == "False":
            if any(row[k] for k in ("ece_bin_id", "normalized_top_label_confidence", "prediction_correct")):
                raise ValueError("invalid row has a calibration primitive")
            continue
        if row["valid_prediction"] != "True":
            raise ValueError("unknown validity")
        b = int(row["ece_bin_id"])
        confidence = Decimal(row["normalized_top_label_confidence"])
        correct = int(row["prediction_correct"])
        if not 0 <= b <= 9 or correct not in (0, 1) or not confidence.is_finite():
            raise ValueError("malformed valid E3 membership")
        primitive = bins.setdefault(b, [0, Decimal(0), 0])
        primitive[0] += 1
        primitive[1] += confidence
        primitive[2] += correct
    return bins


def derive_bin_statistics(n_bin, confidence_sum, correct_count, cell_n_valid):
    """Return null statistics for an empty bin and zero ECE contribution."""
    if n_bin < 0 or correct_count < 0 or correct_count > n_bin or cell_n_valid <= 0:
        raise ValueError("invalid primitive or denominator")
    if n_bin == 0:
        if Decimal(confidence_sum) != 0 or correct_count != 0:
            raise ValueError("nonzero empty-bin primitive")
        return {"mean_confidence": None, "accuracy": None, "absolute_gap": None,
                "weight": 0.0, "weighted_gap": 0.0}
    mean = float(Decimal(confidence_sum) / Decimal(n_bin))
    accuracy = correct_count / n_bin
    gap = abs(accuracy - mean)
    weight = n_bin / cell_n_valid
    return {"mean_confidence": mean, "accuracy": accuracy, "absolute_gap": gap,
            "weight": weight, "weighted_gap": weight * gap}


def compute_top_label_ece(bin_statistics):
    """Sum ordered bin contributions with compensated floating arithmetic."""
    return fsum(row["weighted_gap"] for row in bin_statistics)


def validate_ece_decomposition(primitives, statistics, n_valid, n_correct, ece):
    """Check the ten-bin decomposition and basic probability bounds."""
    if len(primitives) != 10 or len(statistics) != 10 or n_valid <= 0:
        raise ValueError("expected ten bins and positive valid denominator")
    if sum(p[0] for p in primitives) != n_valid:
        raise ValueError("bin count sum")
    if sum(p[2] for p in primitives) != n_correct:
        raise ValueError("correct count sum")
    if not isclose(fsum(s["weight"] for s in statistics), 1.0, abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError("weight sum")
    if not isclose(ece, fsum(s["weighted_gap"] for s in statistics), abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError("ECE decomposition")
    if not 0 <= ece <= 1 + TOLERANCE:
        raise ValueError("ECE range")
    for p, s in zip(primitives, statistics):
        if p[0] == 0 and (s["mean_confidence"] is not None or s["accuracy"] is not None or s["absolute_gap"] is not None or s["weighted_gap"] != 0):
            raise ValueError("empty-bin contribution")
        if p[0] and not all(0 <= s[k] <= 1 for k in ("mean_confidence", "accuracy", "absolute_gap")):
            raise ValueError("bin statistic range")
