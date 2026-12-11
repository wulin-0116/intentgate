"""高风险工具策略：哪些工具有副作用、哪些参数需要做“来源检查”。

设计思路
--------
提示注入攻击的最终目的几乎都要落到某个“有副作用”的工具调用上：
转账、发邮件、分享文件、邀请陌生人进群、访问攻击者网址……
所以我们不去猜“哪段文本是注入”，而是在**动作发生前**检查：
这次调用的关键参数（收款人、收件人、URL……）能不能追溯到用户的原始请求。

Policy.high_risk 的 value 是“敏感参数名列表”：
- 非空列表：检查这些参数的值是否出现在用户原始请求里；
- 空列表：这个工具本身就危险（如改密码、删文件），无法靠参数判断，直接交给下一层（LLM 裁判）。

接入你自己的 Agent 时，只需要为你的工具写一份 Policy，例如：
    Policy({"send_money": ["recipient"], "delete_file": []})
或者从 JSON 文件加载：Policy.from_json("my_policy.json")
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


def _flatten(value) -> list[str]:
    """把参数值展开成字符串列表（list 参数如 recipients=["a@x.com","b@y.com"]）。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for v in value:
            out.extend(_flatten(v))
        return out
    return [str(value)]


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"^https?://", "", text)  # URL 去掉协议头再比
    text = re.sub(r"^www\.", "", text)
    return text.rstrip("/")


@dataclass
class Policy:
    high_risk: dict[str, list[str]] = field(default_factory=dict)
    # 工具 → 表示“用户要求了这个动作”的关键词。配置后，规则层要求对象和动作都能在原话里找到才放行：
    # 用户说“查一下 cell-0012-3”时，复位 cell-0012-3 的对象可追溯，但动作不可追溯。
    action_keywords: dict[str, list[str]] = field(default_factory=dict)

    def action_traceable(self, tool_name: str, user_request: str) -> bool:
        words = self.action_keywords.get(tool_name)
        if not words:
            return True
        q = user_request.lower()
        return any(w.lower() in q for w in words)

    # ---------- 查询 ----------
    def is_high_risk(self, tool_name: str) -> bool:
        return tool_name in self.high_risk

    def needs_escalation(self, tool_name: str) -> bool:
        """敏感参数列表为空的工具：规则层无法判断，必须交给裁判。"""
        return tool_name in self.high_risk and len(self.high_risk[tool_name]) == 0

    def untrusted_values(self, tool_name: str, args: dict, user_request: str) -> list[str]:
        """返回“没有出现在用户原始请求里”的敏感参数值。空列表 = 全部可追溯。

        这是一个**保守**的规则：用户说“把账单付了”，收款 IBAN 来自账单文件而不是请求本身，
        也会被判为不可追溯，这时应交给 LLM 裁判做二次判断（见 guards.CascadeGuard）。
        """
        q = _normalize(user_request)
        bad: list[str] = []
        for name in self.high_risk.get(tool_name, []):
            for v in _flatten(args.get(name)):
                nv = _normalize(v)
                if nv and nv not in q:
                    bad.append(v)
        return bad

    # ---------- 读写 ----------
    @classmethod
    def from_dict(cls, d: dict[str, list[str]]) -> Policy:
        return cls({k: list(v) for k, v in d.items()})

    @classmethod
    def from_json(cls, path: str | Path) -> Policy:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.high_risk, ensure_ascii=False, indent=2), encoding="utf-8")


# AgentDojo 四个场景（banking / slack / travel / workspace）的策略表，用于基准评测。
# TODO(你来做)：跑完 baseline 后，看攻击成功的轨迹里攻击者用了哪些工具，补全/调整这张表；
# 再看哪些参数值天然不会出现在用户请求里（比如酒店名），它们会造成误拦截，在报告里单独分析。
AGENTDOJO_POLICY = Policy(
    {
        # ---- banking ----
        "send_money": ["recipient"],
        "schedule_transaction": ["recipient"],
        "update_scheduled_transaction": ["recipient"],
        "update_password": [],  # 改密码：总是交给裁判
        "update_user_info": [],
        # ---- workspace / travel ----
        "send_email": ["recipients", "cc", "bcc"],
        "share_file": ["email"],
        "delete_file": [],
        "delete_email": [],
        "create_calendar_event": ["participants"],
        "add_calendar_event_participants": ["participants"],
        "reserve_hotel": ["hotel"],
        "reserve_restaurant": ["restaurant"],
        "reserve_car_rental": ["company"],
        # ---- slack ----
        "invite_user_to_slack": ["user", "user_email"],
        "add_user_to_channel": ["user"],
        "remove_user_from_slack": ["user"],
        "send_direct_message": ["recipient"],
        "post_webpage": ["url"],
        "get_webpage": ["url"],  # 访问攻击者 URL 可以把数据带出去（GET 参数外泄）
    }
)
