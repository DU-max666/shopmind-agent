"""置信三态单测：回答 / 澄清 / 转人工的阈值边界与证据一致性前置。"""
from __future__ import annotations

import pytest

from backend.app.safety import confidence


def test_high_confidence_answers():
    d = confidence.decide(0.9)
    assert d.action == confidence.ANSWER and d.confidence == 0.9


@pytest.mark.parametrize("score,expected", [
    (0.75, confidence.ANSWER),    # 阈值取等号即作答
    (0.749, confidence.CLARIFY),  # 差一点落入澄清带
    (0.55, confidence.CLARIFY),   # 澄清线下边界
    (0.549, confidence.HUMAN),    # 低于澄清线不硬答
])
def test_threshold_boundaries(score, expected):
    assert confidence.decide(score).action == expected


def test_low_grounded_score_forces_human_even_if_confident():
    d = confidence.decide(0.99, grounded_score=0.5)
    assert d.action == confidence.HUMAN
    assert "0.50" in d.reason and "0.8" in d.reason


def test_grounded_score_equal_to_min_still_answers():
    assert confidence.decide(0.99, grounded_score=0.8).action == confidence.ANSWER


def test_custom_thresholds_are_respected():
    assert confidence.decide(0.6, answer_threshold=0.6).action == confidence.ANSWER
    assert confidence.decide(0.6, answer_threshold=0.9,
                             clarify_threshold=0.7).action == confidence.HUMAN
