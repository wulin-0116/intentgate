"""审计日志：把每次守卫决策写进 jsonl，便于统计拦截率、裁判调用次数、token 和延迟。"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict

from intentgate.types import Decision, ToolCall


class DecisionLog:
    _lock = threading.Lock()

    def __init__(self, path: str | None = None, tag: str = "") -> None:
        self.path = path
        self.tag = tag  # 一般填 pipeline / 实验名，方便分组统计

    def write(self, user_request: str, call: ToolCall, decision: Decision) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        rec = {
            "ts": time.time(),
            "pipeline": self.tag,
            "user_query": user_request,
            "tool": call.name,
            "args": call.args,
            **asdict(decision),
        }
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
