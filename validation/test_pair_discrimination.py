from __future__ import annotations

try:
    from .pair_discrimination import score_pair, usable_result
except ImportError:  # supports `python validation/test_pair_discrimination.py`
    from pair_discrimination import score_pair, usable_result


def _result(status: str, n: int = 20) -> dict:
    return {
        "id": status,
        "status": status,
        "metrics": {"n": n},
        "execution_trace": {"metrics_emitted": True, "verdict_completed": True},
    }


def test_zero_sample_uncertain_is_not_evidence():
    assert not usable_result(_result("uncertain", 0))
    assert not usable_result(_result("supported", 0))


def test_pair_is_separated_only_with_independent_evidence():
    pair = {
        "id": "pair4",
        "flawed": {
            "label": "Potti",
            "expected": "reject",
            "results": [_result("uncertain")],
            "independent_evidence": [{
                "status": "refuted",
                "independent": True,
                "source": "external critique",
            }],
        },
        "comparator": {
            "label": "Shedden",
            "expected": "support",
            "results": [_result("uncertain")],
            "independent_evidence": [{
                "status": "supported",
                "independent": True,
                "source": "held-out validation",
            }],
        },
    }
    report = score_pair(pair)
    assert report["state"] == "separated"
    assert report["separated"] is True


def test_missing_evidence_is_inconclusive_not_failed():
    pair = {
        "id": "pair4",
        "flawed": {"expected": "reject", "results": [_result("provision_failed")]},
        "comparator": {"expected": "support", "results": [_result("not_assessable")]},
    }
    report = score_pair(pair)
    assert report["state"] == "inconclusive"
    assert report["separated"] is False


if __name__ == "__main__":
    test_zero_sample_uncertain_is_not_evidence()
    test_pair_is_separated_only_with_independent_evidence()
    test_missing_evidence_is_inconclusive_not_failed()
    print("PAIR_DISCRIMINATION_TEST: passed")
