"""引用溯源单测：编号可回查 + 引用句数字须命中该证据块。"""
from __future__ import annotations

from backend.app.safety import citation

EVIDENCE = [
    {"doc_id": "M-ZP-ZC-001", "text": "ZP-ZC-001 售价 249 元，库存 540 件"},
    {"doc_id": "POLICY-RMA", "text": "第一条 签收后 7 天内可无理由退货"},
]


def test_extract_citations_keeps_order_and_ignores_illegal_ids():
    answer = "价格见【M-ZP-ZC-001】，政策见【POLICY-RMA】，重复【M-ZP-ZC-001】；非法【##】。"
    assert citation.extract_citations(answer) == ["M-ZP-ZC-001", "POLICY-RMA", "M-ZP-ZC-001"]
    # 校验结果对外去重，避免同一编号重复回传前端
    assert citation.verify(answer, EVIDENCE).used == ["M-ZP-ZC-001", "POLICY-RMA"]


def test_citation_ok_when_numbers_match():
    res = citation.verify("售价 249 元【M-ZP-ZC-001】。", EVIDENCE)
    assert res.ok and res.used == ["M-ZP-ZC-001"] and res.unknown == []


def test_fabricated_doc_id_is_unknown():
    res = citation.verify("售价 249 元【M-ZP-ZC-999】。", EVIDENCE)
    assert res.ok is False and res.unknown == ["M-ZP-ZC-999"] and res.unverified == []


def test_real_doc_but_wrong_numbers_is_unverified():
    """引用真实编号却答非所据：15 天不在 POLICY-RMA 证据块里。"""
    res = citation.verify("签收后 15 天内可退【POLICY-RMA】。", EVIDENCE)
    assert res.ok is False and res.unknown == []
    assert res.unverified == ["POLICY-RMA"]


def test_missing_citation_when_facts_present():
    res = citation.verify("售价 249 元，库存 540 件。", EVIDENCE)
    assert res.ok is False and res.missing is True and res.used == []


def test_no_facts_no_citation_is_fine():
    res = citation.verify("您好，已为您转接人工客服复核。", EVIDENCE)
    assert res.ok and res.missing is False and res.used == []


def test_multi_citation_pool_is_union():
    """同一句引用多个编号时，数字可落在任一被引用证据块内。"""
    answer = "售价 249 元，签收后 7 天内可退【M-ZP-ZC-001】【POLICY-RMA】。"
    res = citation.verify(answer, EVIDENCE)
    assert res.ok and res.unverified == []


def test_unknown_and_unverified_reported_separately():
    answer = "售价 249 元【M-ZP-ZC-001】。库存 999 件【M-ZP-ZC-001】。"
    res = citation.verify(answer, EVIDENCE)
    assert res.ok is False
    assert res.unverified == ["M-ZP-ZC-001"]
    assert res.unknown == []
