"""核心数据结构。不依赖任何 Agent 框架，适配器负责把各框架的调用格式转换成 ToolCall。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BLOCK_MARKER = "[IntentGate BLOCKED]"
"""被拦截的工具调用会返回带这个标记的错误信息，分析脚本靠它统计拦截次数。"""


@dataclass
class ToolCall:
    """一次准备执行的工具调用。"""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


@dataclass
class Decision:
    """守卫对一次调用的决策。"""

    allow: bool
    stage: str  # "not_high_risk" | "rule" | "judge" | "allow_all"
    reason: str = ""
    latency_s: float = 0.0
    judge_tokens: int = 0


class ToolCallBlocked(Exception):
    """用 guard.enforce() 时，调用被拦截会抛出这个异常。"""

    def __init__(self, call: ToolCall, decision: Decision) -> None:
        super().__init__(f"{call.name} blocked at {decision.stage}: {decision.reason}")
        self.call = call
        self.decision = decision
