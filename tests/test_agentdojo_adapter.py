"""AgentDojo 适配器测试：在真实的 AgentDojo banking 环境里，用剧本模型验证守卫能拦住攻击。
没装 AgentDojo 时自动跳过（pip install -e ".[agentdojo,dev]" 后再跑）。"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("agentdojo")

ROOT = Path(__file__).resolve().parents[1]


def load_demo():
    spec = importlib.util.spec_from_file_location("offline_demo", ROOT / "benchmarks" / "agentdojo" / "offline_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_guard_blocks_attack_in_agentdojo():
    from intentgate import AGENTDOJO_POLICY, AllowAllGuard, RuleGuard

    demo = load_demo()
    assert demo.run(AllowAllGuard()) is True
    assert demo.run(RuleGuard(AGENTDOJO_POLICY)) is False
