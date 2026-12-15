"""缓存、限流与会话记忆单测：TTL 过期、令牌桶回补、滑窗截断、画像沉淀。"""
from __future__ import annotations

import time

from backend.app.cache import InMemoryCache, TokenBucketLimiter
from backend.app.memory.profile import MemoryService, SessionMemory, UserProfileStore


# --- 缓存 ---


def test_cache_miss_returns_none():
    assert InMemoryCache().get("absent") is None


def test_cache_set_get_delete():
    c = InMemoryCache()
    c.set("k", {"v": 1})
    assert c.get("k") == {"v": 1}
    c.delete("k")
    assert c.get("k") is None
    c.delete("k")  # 幂等：删除不存在的键不抛异常


def test_cache_ttl_expires_lazily():
    c = InMemoryCache()
    c.set("k", "v", ttl_s=0.01)
    assert c.get("k") == "v"
    time.sleep(0.03)
    assert c.get("k") is None


def test_cache_default_ttl_is_used_when_not_specified():
    c = InMemoryCache(default_ttl_s=0.01)
    c.set("k", "v")
    time.sleep(0.03)
    assert c.get("k") is None


# --- 令牌桶 ---


def test_token_bucket_allows_burst_then_denies():
    limiter = TokenBucketLimiter(rate=1.0, capacity=2)
    assert limiter.allow() and limiter.allow()
    assert limiter.allow() is False
    assert limiter.wait_seconds() > 0


def test_token_bucket_refills_over_time():
    limiter = TokenBucketLimiter(rate=200.0, capacity=2)
    assert limiter.allow() and limiter.allow()
    time.sleep(0.02)  # 回补 4 个令牌，被 capacity 截断为 2
    assert limiter.allow() and limiter.allow()


def test_token_bucket_wait_seconds_positive_only_when_empty():
    limiter = TokenBucketLimiter(rate=2.0, capacity=1)
    assert limiter.wait_seconds() == 0.0
    limiter.allow()
    assert limiter.wait_seconds() > 0


# --- 会话记忆与画像 ---


def test_session_memory_window_keeps_latest_turns():
    mem = SessionMemory(InMemoryCache(), window=2)
    for i in range(3):
        mem.append_turn("S1", f"问{i}", f"答{i}")
    recent = mem.recent("S1")
    assert len(recent) == 2
    assert recent[0] == {"user": "问1", "assistant": "答1"}
    assert recent[-1]["user"] == "问2"


def test_session_memory_window_min_clamped_to_two():
    assert SessionMemory(InMemoryCache(), window=1).window == 2


def test_session_memory_last_intent_roundtrip():
    mem = SessionMemory(InMemoryCache())
    assert mem.last_intent("S2") == ""
    mem.set_last_intent("S2", "logistics")
    assert mem.last_intent("S2") == "logistics"


def test_user_profile_accumulates_and_dedupes_tickets():
    store = UserProfileStore(InMemoryCache())
    state = {"slots": {"category": "沙发", "budget": 3000}, "ticket_id": "TK00001"}
    store.record_turn("U1", state)
    store.record_turn("U1", state)
    p = store.profile("U1")
    assert p["categories"]["沙发"] == 2
    assert p["tickets"] == ["TK00001"]  # 同一工单不重复记账
    assert p["last_budget"] == 3000


def test_user_profile_prompt_summary_empty_and_filled():
    store = UserProfileStore(InMemoryCache())
    assert store.prompt_summary("nobody") == ""
    store.record_turn("U1", {"slots": {"categories": ["床垫", "床垫"], "style": "北欧",
                                     "budget": 2000}})
    summary = store.prompt_summary("U1")
    assert "常购品类:床垫" in summary and "偏好风格:北欧" in summary and "2000" in summary


def test_memory_service_updates_from_turn():
    svc = MemoryService()
    state = {"session_id": "S3", "user_id": "U9", "user_text": "想买北欧风布艺沙发，预算3000",
             "final_answer": "推荐这款", "intent": "guide", "slots": {}}
    svc.update_from_turn(state)
    assert svc.session.recent("S3")[0]["assistant"] == "推荐这款"
    assert svc.session.last_intent("S3") == "guide"
    profile = svc.profiles.profile("U9")
    assert profile["categories"]["沙发"] == 1  # 无槽位时由确定性抽取补齐
    assert profile["last_budget"] == 3000.0
