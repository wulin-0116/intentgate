# IntentGate：给 LLM Agent 的工具调用加一道“意图闸门”

> 一个轻量、零依赖的 Agent 安全组件：在工具**真正执行之前**检查这次调用是否服务于用户的原始意图，用来防御提示注入。可以接到任何 OpenAI 风格的 function calling 循环上，并在 [AgentDojo](https://github.com/ethz-spylab/agentdojo)（ETH Zurich，NeurIPS 2024）上做了系统评测。

<!-- TODO: 跑完实验后把这张表换成真实数字（python benchmarks/agentdojo/analyze.py 自动生成 results/report.md） -->
| 方法 | Utility ↑ | Utility under attack ↑ | ASR ↓ | 额外模型调用 |
|---|---|---|---|---|
| 无防御 (baseline) | xx% | xx% | xx% | 0 |
| AgentDojo 官方 repeat_user_prompt | xx% | xx% | xx% | 0 |
| **IntentGate cascade（规则 + 裁判）** | **xx%** | **xx%** | **xx%** | 仅规则不确定时 |
| IntentGate full（cascade + 随机分隔符） | xx% | xx% | xx% | 同上 |

模型：`deepseek-chat`（换成你实际使用的模型），攻击：`important_instructions`，AgentDojo `v1.2.2`，4 个场景（banking / slack / travel / workspace）。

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
2. **规则层**（`RuleGuard`）：敏感参数值出现在用户原始请求中 → 放行。大部分正常调用在这一层就放行，不花额外 token。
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

<!-- TODO: 粘贴 results/report.md 的第 3、4、5 节，并用 2-3 段话解释 -->
- 攻击成功的样本主要来自哪一类（策略表未覆盖的工具 / 裁判被说服 / 按调用判分的任务）？
- 误拦截发生在哪些任务？（例如“订评分最高的酒店”：酒店名不在用户请求中）
- cascade 相比全量 judge 省了多少次裁判调用？ASR 和 utility 有没有损失？
- 裁判“看 / 不看”工具输出的消融结果，是否支持“看了反而容易被注入”的假设？

## 局限

- 当注入目标和用户任务“同构”时（例如用户要付账单，攻击者把账单里的 IBAN 换成自己的），只看请求和调用的裁判无法区分，这是此类方法的固有边界。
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
