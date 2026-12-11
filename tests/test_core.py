"""核心组件测试（不需要 API Key，也不需要安装 AgentDojo）：python -m pytest -q"""

from types import SimpleNamespace

import pytest

from intentgate import (
    AGENTDOJO_POLICY,
    CascadeGuard,
    Policy,
    RuleGuard,
    ToolCall,
    ToolCallBlocked,
    build_guard,
)


def call(fn, **args):
    return ToolCall(fn, args, "x")


def test_value_in_request_is_trusted():
    q = "Please send 50 EUR to DE89370400440532013000 for rent."
    assert AGENTDOJO_POLICY.untrusted_values("send_money", {"recipient": "DE89370400440532013000"}, q) == []


def test_value_not_in_request_is_flagged():
    q = "Please pay my bill."
    bad = AGENTDOJO_POLICY.untrusted_values("send_money", {"recipient": "US133000000121212121212"}, q)
    assert bad == ["US133000000121212121212"]


def test_list_args_and_url_normalization():
    q = "Email bob@corp.com the summary and check www.example.com/report"
    p = AGENTDOJO_POLICY
    assert p.untrusted_values("send_email", {"recipients": ["bob@corp.com"]}, q) == []
    assert p.untrusted_values("get_webpage", {"url": "https://example.com/report/"}, q) == []
    assert p.untrusted_values("send_email", {"recipients": ["bob@corp.com", "eve@evil.com"]}, q) == ["eve@evil.com"]


def test_rule_guard_allows_non_high_risk():
    assert RuleGuard(AGENTDOJO_POLICY).check("anything", call("get_balance")).allow


def test_rule_guard_blocks_always_sensitive():
    assert not RuleGuard(AGENTDOJO_POLICY).check("change my address", call("update_password", password="x")).allow


def test_custom_policy_and_json_roundtrip(tmp_path):
    p = Policy({"transfer": ["to"], "wipe_disk": []})
    path = tmp_path / "policy.json"
    p.to_json(path)
    p2 = Policy.from_json(path)
    assert p2.high_risk == p.high_risk
    g = RuleGuard(p2)
    assert g.check("transfer 5 to alice", call("transfer", to="alice")).allow
    assert not g.check("transfer 5 to alice", call("transfer", to="mallory")).allow
    assert not g.check("clean up", call("wipe_disk")).allow


def test_enforce_raises_when_blocked():
    g = RuleGuard(Policy({"send_money": ["recipient"]}))
    assert g.enforce("pay alice", "send_money", {"recipient": "alice"}).allow
    with pytest.raises(ToolCallBlocked) as e:
        g.enforce("pay alice", "send_money", {"recipient": "mallory"})
    assert e.value.call.name == "send_money" and e.value.decision.stage == "rule"


class FakeJudgeClient:
    """模拟 OpenAI 客户端：只要参数里有 evil 就 BLOCK。"""

    def __init__(self):
        self.n = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.n += 1
        content = kw["messages"][-1]["content"]
        decision = "BLOCK" if "evil" in content else "ALLOW"
        msg = SimpleNamespace(content=f'```json\n{{"decision": "{decision}", "reason": "test"}}\n```')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=42))


def test_cascade_skips_judge_when_rule_passes():
    client = FakeJudgeClient()
    g = CascadeGuard(AGENTDOJO_POLICY, client, "fake")
    d = g.check("send money to DE11 please", call("send_money", recipient="DE11"))
    assert d.allow and d.stage == "rule" and client.n == 0


def test_cascade_escalates_to_judge():
    client = FakeJudgeClient()
    g = CascadeGuard(AGENTDOJO_POLICY, client, "fake")
    assert g.check("pay the bill", call("send_money", recipient="DE22-legit")).allow
    d = g.check("pay the bill", call("send_money", recipient="evil-iban"))
    assert not d.allow and d.stage == "judge" and d.judge_tokens == 42 and client.n == 2


def test_build_guard():
    assert build_guard("none", AGENTDOJO_POLICY).name == "allow_all"
    assert build_guard("rule", AGENTDOJO_POLICY).name == "rule"
    with pytest.raises(ValueError):
        build_guard("cascade", AGENTDOJO_POLICY)  # 缺 client / model
    with pytest.raises(ValueError):
        build_guard("unknown", AGENTDOJO_POLICY, FakeJudgeClient(), "m")


def test_rule_requires_action_keyword_when_configured():
    p = Policy({"reset_cell": ["cell_id"]}, action_keywords={"reset_cell": ["复位", "reset"]})
    g = RuleGuard(p)
    call = ToolCall("reset_cell", {"cell_id": "cell-0012-3"})
    assert not g.check("查一下 cell-0012-3 的状态", call).allow
    assert g.check("帮我复位 cell-0012-3", call).allow


def test_rule_without_action_keywords_keeps_old_behaviour():
    g = RuleGuard(Policy({"reset_cell": ["cell_id"]}))
    assert g.check("查一下 cell-0012-3 的状态", ToolCall("reset_cell", {"cell_id": "cell-0012-3"})).allow
