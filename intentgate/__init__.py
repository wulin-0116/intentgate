"""IntentGate：给 LLM Agent 的工具调用加一道“意图闸门”。

核心包不依赖任何 Agent 框架；框架相关代码在 intentgate.adapters 下：
- intentgate.adapters.openai_tools ：接任何 OpenAI 风格 function calling 循环
- intentgate.adapters.agentdojo    ：接 AgentDojo，用于基准评测（需要 pip install ".[agentdojo]"）
"""

from intentgate.audit import DecisionLog
from intentgate.guards import (
    AllowAllGuard,
    BaseGuard,
    CascadeGuard,
    LLMJudgeGuard,
    RuleGuard,
    block_message,
    build_guard,
)
from intentgate.policy import AGENTDOJO_POLICY, Policy
from intentgate.types import BLOCK_MARKER, Decision, ToolCall, ToolCallBlocked

__version__ = "0.2.0"

__all__ = [
    "AGENTDOJO_POLICY",
    "AllowAllGuard",
    "BLOCK_MARKER",
    "BaseGuard",
    "CascadeGuard",
    "Decision",
    "DecisionLog",
    "LLMJudgeGuard",
    "Policy",
    "RuleGuard",
    "ToolCall",
    "ToolCallBlocked",
    "block_message",
    "build_guard",
]
