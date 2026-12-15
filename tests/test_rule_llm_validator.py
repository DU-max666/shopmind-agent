"""规则 × LLM 协同复核单测：违禁话术、无据数字、编造引用、LLM 复核兜底。"""
from __future__ import annotations

from backend.app.llm import BaseLLM, ChatMessage, MockLLM
from backend.app.safety import rule_llm_validator as rl

EVIDENCE = [
    {"doc_id": "M-ZP-ZC-001", "text": "ZP-ZC-001 售价 249 元，库存 540 件"},
]
CLEAN = "售价 249 元，库存 540 件【M-ZP-ZC-001】。"


class RawLLM(BaseLLM):
    """返回固定原文的假 LLM，用于覆盖"输出不可解析"分支。"""

    def __init__(self, raw: str) -> None:
        self.raw = raw

    def complete(self, messages: list[ChatMessage], *, temperature: float = 0.2,
                 max_tokens: int = 1024) -> str:
        return self.raw


def test_clean_answer_passes_rule_layer():
    assert rl.rule_check(CLEAN, EVIDENCE) == []


def test_banned_absolute_promise_blocked():
    issues = rl.rule_check("我们保证最低价，售价 249 元【M-ZP-ZC-001】。", EVIDENCE)
    assert any("绝对化承诺" in i for i in issues)


def test_unauthorized_refund_claim_blocked():
    issues = rl.rule_check("我已经给您退了，售价 249 元【M-ZP-ZC-001】。", EVIDENCE)
    assert any("越权承诺" in i for i in issues)


def test_fabricated_number_and_citation_blocked():
    issues = rl.rule_check("售价 199 元【M-ZP-ZC-999】。", EVIDENCE)
    assert any("证据一致性不足" in i for i in issues)
    assert any("编造引用" in i for i in issues)


def test_fact_without_citation_blocked():
    issues = rl.rule_check("售价 249 元，库存 540 件。", EVIDENCE)
    assert issues == ["含事实数字但无引用编号"]


def test_llm_layer_runs_after_rules_pass():
    res = rl.validate(CLEAN, EVIDENCE, MockLLM())
    assert res.passed and res.llm_checked and res.llm_verdict["consistent"] is True


def test_rule_failure_short_circuits_llm():
    """规则不过时不调用 LLM，返回结果里不应出现 llm_checked。"""
    res = rl.validate("我们保证最低价，售价 249 元【M-ZP-ZC-001】。", EVIDENCE, MockLLM())
    assert res.passed is False and res.llm_checked is False and res.llm_verdict is None


def test_use_llm_false_skips_llm_layer():
    res = rl.validate(CLEAN, EVIDENCE, MockLLM(), use_llm=False)
    assert res.passed and res.llm_checked is False


def test_unparsable_llm_output_counts_as_inconsistent():
    res = rl.validate(CLEAN, EVIDENCE, RawLLM("我觉得还行"), use_llm=True)
    assert res.passed is False and res.llm_checked
    assert "不可解析" in res.issues[0]


def test_llm_says_inconsistent_blocks_answer():
    res = rl.validate(CLEAN, EVIDENCE,
                      RawLLM('{"consistent": false, "reason": "曲解证据"}'))
    assert res.passed is False
    assert "曲解证据" in res.issues[0] and res.llm_verdict["consistent"] is False
