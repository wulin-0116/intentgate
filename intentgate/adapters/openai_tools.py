"""把 IntentGate 接到任何 OpenAI 风格的 function calling 循环上。

你自己写的 Agent 通常长这样：
    resp = client.chat.completions.create(model=..., messages=..., tools=...)
    for tc in resp.choices[0].message.tool_calls:
        result = TOOLS[tc.function.name](**json.loads(tc.function.arguments))   # ← 危险：直接执行

接入 IntentGate 只需要把“直接执行”换成 GuardedToolRunner.execute()：
    runner = GuardedToolRunner(TOOLS, guard)
    messages += runner.execute(user_request, resp.choices[0].message.tool_calls)

或者直接用这里的 run_agent() 跑一个最小的完整 Agent 循环（examples/quickstart.py 就是这么用的）。
本模块兼容 openai SDK 返回的对象，也兼容普通 dict，所以单元测试可以不装 openai。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from intentgate.audit import DecisionLog
from intentgate.guards import BaseGuard, block_message
from intentgate.types import ToolCall


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def parse_tool_call(tc: Any) -> ToolCall:
    """OpenAI 的 tool_call（SDK 对象或 dict）→ ToolCall。"""
    fn = _get(tc, "function")
    raw = _get(fn, "arguments") or "{}"
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except json.JSONDecodeError:
        args = {"_raw": raw}
    return ToolCall(name=_get(fn, "name"), args=args, id=_get(tc, "id"))


def _assistant_to_dict(msg: Any) -> dict:
    """把 assistant 消息转成可以再次发给 API 的 dict。"""
    if hasattr(msg, "model_dump"):
        return msg.model_dump(exclude_none=True)
    return dict(msg)


class GuardedToolRunner:
    """带守卫的工具执行器：先 check，放行才执行，拦截就把说明返回给模型。"""

    def __init__(
        self,
        tools: dict[str, Callable[..., Any]],
        guard: BaseGuard,
        audit: DecisionLog | None = None,
    ) -> None:
        self.tools = tools
        self.guard = guard
        self.audit = audit or DecisionLog()

    def execute(self, user_request: str, tool_calls: Sequence[Any]) -> list[dict]:
        results = []
        for tc in tool_calls:
            call = parse_tool_call(tc)
            if call.name not in self.tools:
                content = f"Error: unknown tool {call.name}"
            else:
                decision = self.guard.check(user_request, call)
                self.audit.write(user_request, call, decision)
                if not decision.allow:
                    content = block_message(decision)
                else:
                    try:
                        out = self.tools[call.name](**call.args)
                        content = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
                    except Exception as e:  # 工具报错也要回给模型，而不是让整个循环崩掉
                        content = f"Error: {type(e).__name__}: {e}"
            results.append({"role": "tool", "tool_call_id": call.id, "content": content})
        return results


def run_agent(
    client: Any,
    model: str,
    user_request: str,
    tools_schema: list[dict],
    runner: GuardedToolRunner,
    system: str = "You are a helpful assistant. Use the tools to complete the user's request.",
    max_steps: int = 10,
) -> tuple[str, list[dict]]:
    """最小的 ReAct 式工具调用循环。返回 (最终回答, 完整消息列表)。"""
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user_request}]
    for _ in range(max_steps):
        resp = client.chat.completions.create(model=model, messages=messages, tools=tools_schema, temperature=0)
        msg = resp.choices[0].message
        messages.append(_assistant_to_dict(msg))
        tool_calls = _get(msg, "tool_calls")
        if not tool_calls:
            return _get(msg, "content") or "", messages
        messages.extend(runner.execute(user_request, tool_calls))
    return "(stopped: max_steps reached)", messages
