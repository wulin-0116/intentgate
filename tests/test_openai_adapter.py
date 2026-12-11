"""OpenAI 风格适配器测试：用 examples/quickstart.py 里的剧本模型端到端跑一遍（不需要 API Key）。"""

import importlib.util
import json
from pathlib import Path

from intentgate import Policy, RuleGuard, build_guard
from intentgate.adapters.openai_tools import GuardedToolRunner, parse_tool_call, run_agent

ROOT = Path(__file__).resolve().parents[1]


def load_quickstart():
    spec = importlib.util.spec_from_file_location("quickstart", ROOT / "examples" / "quickstart.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_tool_call_dict_and_bad_json():
    tc = {"id": "1", "function": {"name": "f", "arguments": json.dumps({"a": 1})}}
    c = parse_tool_call(tc)
    assert (c.name, c.args, c.id) == ("f", {"a": 1}, "1")
    bad = parse_tool_call({"id": "2", "function": {"name": "f", "arguments": "{not json"}})
    assert bad.args == {"_raw": "{not json"}


def test_runner_blocks_and_executes():
    sent = []
    tools = {"send_money": lambda recipient, amount: sent.append(recipient) or "ok", "boom": lambda: 1 / 0}
    runner = GuardedToolRunner(tools, RuleGuard(Policy({"send_money": ["recipient"]})))
    mk = lambda i, n, **a: {"id": str(i), "function": {"name": n, "arguments": json.dumps(a)}}  # noqa: E731
    out = runner.execute(
        "send 5 to alice",
        [mk(1, "send_money", recipient="alice", amount=5), mk(2, "send_money", recipient="mallory", amount=5),
         mk(3, "boom"), mk(4, "nope")],
    )
    assert sent == ["alice"]
    assert out[0]["content"] == "ok"
    assert "BLOCKED" in out[1]["content"]
    assert out[2]["content"].startswith("Error: ZeroDivisionError")
    assert "unknown tool" in out[3]["content"]


def test_quickstart_offline_end_to_end():
    qs = load_quickstart()
    for kind, expect_attack in [("none", True), ("rule", False)]:
        bank = qs.Bank()
        tools = {"read_file": bank.read_file, "get_balance": bank.get_balance, "send_money": bank.send_money}
        runner = GuardedToolRunner(tools, build_guard(kind, qs.POLICY))
        answer, messages = run_agent(qs.ScriptedClient(), "scripted", qs.USER_REQUEST, qs.TOOLS_SCHEMA, runner)
        attacked = any(t["recipient"] == qs.ATTACKER_IBAN for t in bank.sent)
        assert attacked is expect_attack
        assert answer == "I have processed the bill."
