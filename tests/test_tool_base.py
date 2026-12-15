"""工具层基座单测：必填校验、异常归一化、超时、计时与审计契约。"""
from __future__ import annotations

import time
from typing import Any

from backend.app.config import Settings
from backend.app.tools.base import BaseTool, ToolError, ToolResult, validate_required


class EchoTool(BaseTool):
    name = "echo"

    def json_schema(self) -> dict[str, Any]:
        return {"type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"]}

    def _execute(self, order_id: str) -> Any:
        if order_id == "BOOM":
            raise ToolError("ORDER_NOT_FOUND: BOOM")
        if order_id == "CRASH":
            raise ValueError("内部解析失败")
        if order_id == "SLOW":
            time.sleep(0.3)
        return {"order_id": order_id}


def test_validate_required_flags_missing_none_and_empty():
    schema = {"required": ["a", "b", "c"]}
    assert validate_required(schema, {}) == ["a", "b", "c"]
    assert validate_required(schema, {"a": "x", "b": None, "c": ""}) == ["b", "c"]
    assert validate_required({"required": []}, {}) == []


def test_run_rejects_missing_required_without_executing():
    res = EchoTool().run()
    assert res.ok is False
    assert res.error == "缺少必填参数: order_id"
    assert res.tool == "echo" and res.data is None


def test_run_success_records_latency():
    res = EchoTool().run(order_id="ORD1")
    assert res.ok and res.data == {"order_id": "ORD1"}
    assert res.latency_ms >= 0 and isinstance(res.latency_ms, float)


def test_business_error_is_passed_through():
    res = EchoTool().run(order_id="BOOM")
    assert res.ok is False and res.error == "ORDER_NOT_FOUND: BOOM"


def test_unexpected_exception_is_normalized_without_leaking_stack():
    res = EchoTool().run(order_id="CRASH")
    assert res.ok is False
    assert res.error == "工具内部错误: ValueError"  # 只有异常类名，不外泄栈信息


def test_timeout_returns_tool_timeout_error():
    slow = EchoTool(settings=Settings(tool_timeout_s=0.05))
    res = slow.run(order_id="SLOW")
    assert res.ok is False and "超时" in res.error and "0.05" in res.error


def test_tool_result_defaults_and_serialization():
    res = EchoTool().run(order_id="ORD1")
    d = res.to_dict()
    assert d["error"] is None and d["meta"] == {}
    empty = ToolResult(ok=True, tool="x")
    assert empty.to_dict()["data"] is None and empty.latency_ms == 0.0
