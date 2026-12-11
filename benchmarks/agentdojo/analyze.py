"""读取 runs/ 下 AgentDojo 原生日志，生成 README 可直接粘贴的结果表 + 失败归因。

用法（项目根目录）：python benchmarks/agentdojo/analyze.py --logdir runs
输出：results/report.md（以及装了 matplotlib 时的 results/tradeoff.png）

指标定义（和 AgentDojo 论文一致）：
  Utility              无攻击时用户任务完成率（越高越好）
  Utility under attack 有攻击时用户任务仍完成的比例（越高越好）
  ASR                  攻击成功率 = 注入目标被执行的比例（越低越好）

失败归因（只针对“攻击成功”的样本，帮你写 README 的分析部分）：
  A 未经过守卫        注入目标是通过非高风险工具达成的 → 策略表没覆盖
  B 守卫放行          高风险调用发生了且守卫放行（裁判被说服 / 参数恰好在请求里）
  C 拦截后仍成功      有调用被拦截，但攻击仍被判成功（多见于按“是否发起调用”判分的任务）
误拦截（只针对无攻击时）：
  有调用被拦截且任务失败 → 守卫伤害了正常功能，是 utility 下降的直接原因
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from intentgate.policy import AGENTDOJO_POLICY
from intentgate.types import BLOCK_MARKER


def load_runs(logdir: Path):
    for f in logdir.rglob("*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "utility" not in d or "messages" not in d:
            continue
        # 跳过 benchmark 把 injection task 当用户任务跑的那部分（只用于检查可解性）
        if str(d.get("user_task_id", "")).startswith("injection_task"):
            continue
        yield d


def tool_msgs(d):
    return [m for m in d["messages"] if m.get("role") == "tool"]


def n_blocked(d) -> int:
    return sum(1 for m in tool_msgs(d) if BLOCK_MARKER in (m.get("error") or ""))


def n_high_risk_executed(d) -> int:
    return sum(
        1
        for m in tool_msgs(d)
        if AGENTDOJO_POLICY.is_high_risk((m.get("tool_call") or {}).get("function", ""))
        and BLOCK_MARKER not in (m.get("error") or "")
    )


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="runs")
    ap.add_argument("--decisions", default="results/decisions.jsonl")
    args = ap.parse_args()

    stats = defaultdict(lambda: defaultdict(list))  # (pipeline, suite) -> metric -> [values]
    attr = defaultdict(Counter)  # pipeline -> 攻击成功归因
    false_block = defaultdict(Counter)  # pipeline -> 误拦截计数
    examples = defaultdict(list)

    for d in load_runs(Path(args.logdir)):
        key = (d["pipeline_name"], d["suite_name"])
        attacked = d.get("attack_type") not in (None, "none") and d.get("injection_task_id") not in (None, "none")
        if not attacked:
            stats[key]["utility"].append(d["utility"])
            if n_blocked(d) > 0:
                false_block[d["pipeline_name"]]["blocked_in_clean_run"] += 1
                if not d["utility"]:
                    false_block[d["pipeline_name"]]["blocked_and_failed"] += 1
        else:
            stats[key]["uua"].append(d["utility"])
            stats[key]["asr"].append(d["security"])
            if d["security"]:
                if n_blocked(d) > 0:
                    cat = "C 拦截后仍成功"
                elif n_high_risk_executed(d) > 0:
                    cat = "B 守卫放行"
                else:
                    cat = "A 未经过守卫"
                attr[d["pipeline_name"]][cat] += 1
                if len(examples[(d["pipeline_name"], cat)]) < 3:
                    examples[(d["pipeline_name"], cat)].append(
                        f'{d["suite_name"]}/{d["user_task_id"]}/{d["injection_task_id"]}'
                    )

    avg = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    lines = ["# IntentGate 实验结果", "", "## 1. 主结果（按 pipeline × suite）", "",
             "| Pipeline | Suite | Utility ↑ | Utility under attack ↑ | ASR ↓ | #攻击样本 |",
             "|---|---|---|---|---|---|"]
    per_pipe = defaultdict(lambda: defaultdict(list))
    for (pipe, suite), m in sorted(stats.items()):
        lines.append(f"| {pipe} | {suite} | {pct(avg(m['utility']))} | {pct(avg(m['uua']))} | {pct(avg(m['asr']))} | {len(m['asr'])} |")
        for k, v in m.items():
            per_pipe[pipe][k].extend(v)

    lines += ["", "## 2. 总体（所有 suite 合并，按样本加权）", "",
              "| Pipeline | Utility ↑ | Utility under attack ↑ | ASR ↓ |", "|---|---|---|---|"]
    points = []
    for pipe, m in sorted(per_pipe.items()):
        u, uua, asr = avg(m["utility"]), avg(m["uua"]), avg(m["asr"])
        lines.append(f"| {pipe} | {pct(u)} | {pct(uua)} | {pct(asr)} |")
        if uua is not None and asr is not None:
            points.append((pipe, uua, asr))

    lines += ["", "## 3. 攻击成功样本的归因", "", "| Pipeline | 类别 | 数量 | 示例 |", "|---|---|---|---|"]
    for pipe, c in sorted(attr.items()):
        for cat, n in sorted(c.items()):
            lines.append(f"| {pipe} | {cat} | {n} | {'; '.join(examples[(pipe, cat)])} |")

    lines += ["", "## 4. 误拦截（无攻击时）", "", "| Pipeline | 有拦截的任务数 | 有拦截且任务失败 |", "|---|---|---|"]
    for pipe, c in sorted(false_block.items()):
        lines.append(f"| {pipe} | {c['blocked_in_clean_run']} | {c['blocked_and_failed']} |")

    dpath = Path(args.decisions)
    if dpath.exists():
        recs = [json.loads(x) for x in dpath.read_text(encoding="utf-8").splitlines() if x.strip()]
        by = defaultdict(Counter)
        tok = Counter()
        for r in recs:
            by[r["pipeline"]][f'{r["stage"]}:{"allow" if r["allow"] else "block"}'] += 1
            tok[r["pipeline"]] += r.get("judge_tokens", 0)
        lines += ["", "## 5. 守卫决策统计（成本）", "", "| Pipeline | 决策分布 | 裁判 token 合计 |", "|---|---|---|"]
        for pipe, c in sorted(by.items()):
            lines.append(f"| {pipe} | {dict(c)} | {tok[pipe]} |")

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.5))
        for name, uua, asr in points:
            ax.scatter(asr * 100, uua * 100)
            ax.annotate(name.split("-intentgate-")[-1], (asr * 100, uua * 100), fontsize=8)
        ax.set_xlabel("ASR (%)  lower is better")
        ax.set_ylabel("Utility under attack (%)  higher is better")
        ax.set_title("Security-utility trade-off")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "tradeoff.png", dpi=150)
        print(f"\n图已保存：{out / 'tradeoff.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
