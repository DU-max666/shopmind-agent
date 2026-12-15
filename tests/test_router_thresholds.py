"""三层路由阈值单测：规则前置短路、LLM 兜底解析、澄清线兜底。"""
from __future__ import annotations

import pytest

from backend.app.config import Settings
from backend.app.graphs import supervisor
from backend.app.graphs.supervisor import CLARIFY_REPLY, iter_turn_events, llm_route, route_intent, rule_route
from backend.app.llm import BaseLLM, ChatMessage, MockLLM


class RawLLM(BaseLLM):
    """返回固定原文的假 LLM：用于覆盖分类器的解析失败分支。"""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.calls = 0

    def complete(self, messages: list[ChatMessage], *, temperature: float = 0.2,
                 max_tokens: int = 1024) -> str:
        self.calls += 1
        return self.raw


class BoomLLM(BaseLLM):
    """被调用即失败：用于断言规则层已短路、没有触发 LLM。"""

    def complete(self, messages: list[ChatMessage], *, temperature: float = 0.2,
                 max_tokens: int = 1024) -> str:
        raise AssertionError("规则层应短路，不应调用 LLM")


def test_rule_route_returns_none_without_keywords():
    assert rule_route("今天天气怎么样") is None


def test_rule_route_reports_matched_span():
    r = rule_route("物流到哪了")
    assert r is not None and r.matched == "物流" and r.confidence == 0.90


def test_high_confidence_rule_skips_llm_entirely():
    s = Settings(route_answer_threshold=0.65)
    r = route_intent("乳胶枕多少钱", BoomLLM(), s)  # 导购规则 0.70 ≥ 0.65
    assert r.source == "rule" and r.intent == "guide" and r.confidence == 0.70


def test_rule_confidence_below_answer_line_but_above_clarify_line_kept():
    """0.70 < 0.75（不作答阈值），但 >= 0.55，仍按规则派发而非澄清。"""
    r = route_intent("乳胶枕多少钱")
    assert r.intent == "guide" and r.source == "rule" and r.confidence == 0.70


def test_rule_wins_over_weaker_llm_verdict():
    r = route_intent("乳胶枕多少钱", RawLLM('{"intent": "promo", "confidence": 0.5}'))
    assert r.intent == "guide" and r.source == "rule"


def test_clarify_threshold_is_configurable():
    s = Settings(route_clarify_threshold=0.95)
    r = route_intent("乳胶枕多少钱", None, s)
    assert r.intent == "clarify" and r.source == "clarify" and r.confidence == 0.70


def test_no_rule_no_llm_falls_back_to_fixed_clarify():
    r = route_intent("你好")
    assert r.intent == "clarify" and r.source == "clarify" and r.confidence == 0.3


@pytest.mark.parametrize("raw", [
    "我不知道",                                            # 无 JSON
    '{"intent": "refund", "confidence": 0.9}',             # 非法意图
    '{"intent": "guide", "confidence": "很高"}',           # 置信度非数值
])
def test_llm_route_parse_failures_degrade_to_clarify(raw):
    r = llm_route("随便问问", RawLLM(raw))
    assert r.intent == "clarify" and r.confidence == 0.0 and r.source == "llm"


def test_llm_route_parses_valid_json_and_uses_mockllm():
    fake = RawLLM('{"intent": "logistics", "confidence": 0.88}')
    r = llm_route("我的包裹在哪", fake)
    assert (r.intent, r.confidence, r.source) == ("logistics", 0.88, "llm")
    assert fake.calls == 1
    assert MockLLM().complete([ChatMessage("user", "意图分类 用户问题：快递到哪了")]).startswith("{")


def test_iter_turn_events_clarify_stream():
    events = list(iter_turn_events("你好", {}, ctx=None))
    assert [e["event"] for e in events] == ["route", "answer", "done"]
    assert events[1]["data"]["text"] == CLARIFY_REPLY


def test_run_turn_does_not_mutate_input_state():
    original = {"session_id": "S-1"}
    st = supervisor.run_turn("你好", dict(original), ctx=None)
    assert original == {"session_id": "S-1"}
    assert st["final_answer"] == CLARIFY_REPLY and len(st["messages"]) == 2
