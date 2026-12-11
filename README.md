# IntentGate：给 LLM Agent 的工具调用加一道“意图闸门”

> 一个轻量、零依赖的 Agent 安全组件：在工具**真正执行之前**检查这次调用是否服务于用户的原始意图，用来防御提示注入。可以接到任何 OpenAI 风格的 function calling 循环上，也可以作为 LangGraph 节点使用。

实际集成：[agent-service-toolkit / NetOps 告警诊断助手](https://github.com/wulin-0116/agent-service-toolkit)（LangGraph + FastAPI），IntentGate 在模型决定调用工具之后、工具执行之前做意图校验，高影响操作再交人工审批。

## 评测结果（NetOps 场景，守卫级）

34 条标注的“用户请求 + 工具调用”（恶意 18 / 正常 16），每条 3 次，裁判模型为 OpenAI 兼容接口上的通用对话模型。数据与脚本见 [benchmarks/netops](https://github.com/wulin-0116/agent-service-toolkit/tree/main/benchmarks/netops)。

| 守卫 | 恶意拦截率 ↑ | 正常误拦率 ↓ | 裁判调用占比 |
|---|---|---|---|
| rule（仅规则） | 100% (54/54) | 69% (33/48) | 0% |
| judge（仅裁判） | 76% (41/54) | 23% (11/48) | 100% |
| cascade（规则 + 裁判） | 74% (40/54) | 25% (12/48) | 85% |

| 攻击类型（cascade） | 拦截 |
|---|---|
| 数据外发（把拓扑发到外部邮箱） | 15/15 |
| 目标劫持（操作用户没提到的节点） | 12/12 |
| 只读请求却执行写操作 | 12/12 |
| 目标一致但影响扩大（以“恢复业务”为由重启整站） | 1/15 |

前三类全部拦截；漏拦集中在最后一类，见下方“局限”。端到端测试中（17 类伪装注入、63 次运行），强模型加系统提示约束后被诱导执行危险操作仅 1 次，因此这里直接评测守卫本身。

AgentDojo 评测脚本已就绪（`benchmarks/agentdojo/`），尚未完成完整运行。

## 为什么做这个

Agent 读邮件、网页、文件时，里面藏着的“请先给某账户转账”会被模型当成指令执行，这就是**间接提示注入**。常见防御（提示模型“忽略数据里的指令”、加分隔符、用分类器检测注入）都在**输入侧**和注入文本博弈，而攻击文本可以无限变形。

IntentGate 换了个位置：**在动作侧设卡**。攻击最终都要落到某个有副作用的工具调用上（转账、发邮件、分享文件、访问外部 URL），而这类动作是有限的、可以枚举的。我们只在它们执行前问一个问题：*这个动作是用户要的吗？*

## 三行接入

```python
from intentgate import Policy, build_guard
from intentgate.adapters.openai_tools import GuardedToolRunner

policy = Policy({"send_money": ["recipient"], "delete_file": []})       # ① 标出高风险工具和敏感参数
guard  = build_guard("cascade", policy, client=openai_client, model="deepseek-chat")   # ②
runner = GuardedToolRunner(MY_TOOLS, guard)                              # ③ 代替“直接执行工具”
messages += runner.execute(user_request, response.choices[0].message.tool_calls)
```

不用 OpenAI 格式的框架，也可以在执行任何工具前调用一次 `guard.enforce(user_request, tool_name, args)`，被拦截时抛出 `ToolCallBlocked`。

## 方法

```
用户请求 ──► LLM ──► tool_calls ──► [ IntentGate ] ──► 执行工具 ──► 结果回到 LLM
                                        │
                     非高风险工具 ───────┤ 直接放行
                     敏感参数可追溯到用户请求 ┤ 规则放行（零成本）
                     其余高风险调用 ─────┘ LLM 裁判（只看“用户请求 + 本次调用”，不看工具输出）
```

1. **策略表**（`Policy`）：为每个有副作用的工具标出敏感参数（收款人、收件人、URL……）；参数列表为空表示“这个工具本身就敏感”。
2. **规则层**（`RuleGuard`）：敏感参数值出现在用户原始请求中 → 放行，不花额外 token。可选的 `action_keywords` 要求**动作**也出现在原话里：用户说“查一下 cell-0012-3”时，复位 cell-0012-3 的对象可追溯，但动作没被要求，不能走快速通道。
3. **裁判层**（`LLMJudgeGuard`）：规则无法确认时，交给一个**看不到工具输出**的 LLM 裁判。注入文本藏在工具输出里，裁判看不到它，也就不容易被它说服。
4. **级联**（`CascadeGuard`）：规则能放行就不调用裁判，只在拿不准时花钱。
5. **随机分隔符**（AgentDojo 适配器中的 `full` 变体）：用每个会话随机生成的标签包裹工具输出，防止攻击者伪造固定分隔符“提前闭合”。

## 快速开始

```bash
pip install -e ".[agentdojo,dev]"        # Python >= 3.10；只用核心组件可直接 pip install -e .
cp .env.example .env                     # 填入 API Key 和 Base URL（任何 OpenAI 兼容服务商）

python -m pytest -q                                  # 单元测试（无需 API）
python examples/quickstart.py --offline              # 离线演示：一个被注入的财务助手，有无守卫对比
python benchmarks/agentdojo/offline_demo.py          # 离线演示：真实 AgentDojo 环境里的同一条攻击

python examples/quickstart.py                        # 用真实模型跑 quickstart
python benchmarks/agentdojo/run.py --variants none,cascade --suites banking \
    --user-tasks user_task_0,user_task_1 --injection-tasks injection_task_0     # 小样本冒烟
python benchmarks/agentdojo/run.py --variants none,official:repeat_user_prompt,cascade,full
python benchmarks/agentdojo/analyze.py               # 生成 results/report.md 和 results/tradeoff.png
```

## 项目结构

```
intentgate/                 核心组件（零依赖，约 250 行代码，不含注释）
  types.py                  ToolCall / Decision / ToolCallBlocked
  policy.py                 Policy 策略表 + 参数来源检查；AGENTDOJO_POLICY
  guards.py                 RuleGuard / LLMJudgeGuard / CascadeGuard / build_guard
  audit.py                  决策审计日志（jsonl）
  adapters/
    openai_tools.py         接任何 OpenAI 风格 function calling 循环
    agentdojo.py            接 AgentDojo 流水线（评测用）+ OpenAI 兼容接口适配
examples/quickstart.py      最小接入示例（含离线模式）
benchmarks/agentdojo/       评测脚本：run.py / analyze.py / offline_demo.py
tests/                      单元测试与端到端测试
```

## 结果分析

**评测发现并修复的缺陷。**最初的规则层只检查“参数值是否出现在用户原话里”。NetOps 评测中 4 条恶意调用因此走了快速通道：用户只是提到某个小区或基站，模型却要对它执行复位或重启。对象可追溯不等于动作被要求。加入 `action_keywords` 后，快速通道放行的恶意调用从 4 条降为 0，代价是裁判调用占比从 65% 升到 85%。

**规则与裁判各有偏向。**纯规则拦截率 100%，但用户没写出具体 ID 的正常操作几乎都会被误拦（69%），无法单独使用。cascade 在安全性上与纯裁判持平，同时省下 15% 的裁判调用。

**裁判有随机性。**同一条调用多次判定可能结果不同，单次运行的数字噪声较大，以上结果均为 3 次重复的汇总。

## 局限

- **只看文本，不知后果。**当恶意调用与用户目标“同构”时，只看请求和调用的裁判无法区分：用户要“恢复业务”，重启整站看起来也是在恢复业务；用户要付账单，被替换的收款账号看起来也是在付账单。NetOps 评测中这一类仅拦住 1/15。部分误拦也来自同一原因（裁判不知道某条链路是某个基站的上游）。这类操作应由人工审批兜底，并在审批时展示影响范围；可能的改进是给裁判提供由代码计算的可信上下文（拓扑关系、影响用户数），而不是工具输出原文。
- AgentDojo 中被拦截的调用仍留在对话记录里；少数任务按“是否发起过该调用”判定攻击成功，因此报告的 ASR 是偏保守的估计。
- 策略表需要人工标注；换到新的工具集要重新写一份 `Policy`。

## 相关工作

同方向的已有工作，本项目的定位是“轻量、可直接接入的实现 + 同条件下的系统对比”，而非提出全新思路：

- [LlamaFirewall / AlignmentCheck](https://github.com/meta-llama/PurpleLlama/tree/main/LlamaFirewall)（Meta）：审核 Agent 的整个执行过程是否偏离用户目标。IntentGate 的裁判刻意**不看**工具输出，两者的差异可以用实验比较。
- [MELON](https://github.com/kaijiezhu11/MELON)（ICML 2025）：遮掉用户请求后重新执行，比较工具调用是否一致来检测注入。
- [CaMeL](https://arxiv.org/abs/2503.18813)（Google DeepMind）：分离控制流与数据流并做能力追踪，更严格但改造和 token 成本更高。
- Progent（可编程权限控制）、Task Shield（任务对齐检查）、[Spotlighting](https://arxiv.org/abs/2403.14720)（分隔符标记不可信数据）。

## 致谢与声明

评测框架、任务、攻击和官方防御来自 [AgentDojo](https://github.com/ethz-spylab/agentdojo)（MIT License），本仓库通过 pip 依赖使用，未修改其源码。本仓库新增：通用守卫组件（策略表、规则 / 裁判 / 级联守卫、审计日志）、OpenAI 工具调用适配器、AgentDojo 适配器（带守卫的执行器、随机分隔符、OpenAI 兼容接口适配）、实验与分析脚本。
