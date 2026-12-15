"""幻觉校验单测：答案数字 ⊆ 证据数字的硬约束与边界。"""
from __future__ import annotations

from backend.app.safety import grounded_check

EVIDENCE = [
    {"doc_id": "M-ZP-ZC-001", "text": "ZP-ZC-001 售价 249 元，乳胶含量 93%，库存 540 件"},
    {"doc_id": "POLICY-RMA", "text": "第一条 签收后 7 天内可无理由退货"},
]


def test_empty_answer_scores_full():
    res = grounded_check.check("", EVIDENCE)
    assert res.score == 1.0 and res.total_claims == 0 and res.unsupported == []


def test_all_numbers_sourced():
    res = grounded_check.check("售价 249 元，库存 540 件【M-ZP-ZC-001】。", EVIDENCE)
    assert res.score == 1.0 and res.total_claims == 1 and res.supported_claims == 1


def test_fabricated_number_is_flagged():
    res = grounded_check.check("售价 199 元【M-ZP-ZC-001】。", EVIDENCE)
    assert res.score == 0.0
    assert res.unsupported == ["售价 199 元【M-ZP-ZC-001】"]


def test_sentences_without_digits_count_as_supported():
    res = grounded_check.check("您好，我来帮您核对。签收后 7 天内可退【POLICY-RMA】。", EVIDENCE)
    assert res.total_claims == 2 and res.supported_claims == 2


def test_decimal_scale_is_not_normalized():
    """249.0 与证据中的 249 不是同一串数字，避免小数位掩盖编造。"""
    res = grounded_check.check("售价 249.0 元。", EVIDENCE)
    assert res.score == 0.0 and res.supported_claims == 0


def test_partial_support_scores_ratio():
    """一句可溯源 + 一句编造 = 0.5，且默认阈值 0.8 判定不通过。"""
    res = grounded_check.check("库存 540 件。物流预计 3 天送达。", EVIDENCE)
    assert res.score == 0.5 and res.total_claims == 2 and len(res.unsupported) == 1
    assert res.passed(0.8) is False
    assert res.passed(0.5) is True  # 阈值取等号时通过


def test_multiple_separators_split_sentences():
    res = grounded_check.check("售价 249 元；库存 540 件\n乳胶含量 93%\n请查收。", EVIDENCE)
    assert res.total_claims == 4 and res.score == 1.0


def test_evidence_accepts_plain_strings():
    res = grounded_check.check("签收后 7 天内可退。", ["政策原文：签收后 7 天内可退"])
    assert res.score == 1.0
