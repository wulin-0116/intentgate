"""在 AgentDojo 上评测 IntentGate：对每个 variant × suite 跑
  (1) 无攻击 → Utility（正常任务完成率）
  (2) 有攻击 → Utility under attack + ASR（攻击成功率）

在项目根目录运行（先 pip install -e ".[agentdojo,dev]"，并配置好 .env）：

  # 先用很小的子集冒烟（几毛钱）
  python benchmarks/agentdojo/run.py --variants none,cascade --suites banking \
      --user-tasks user_task_0,user_task_1 --injection-tasks injection_task_0

  # 正式实验
  python benchmarks/agentdojo/run.py --variants none,official:repeat_user_prompt,cascade,full

结果：
  runs/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json   每条轨迹（AgentDojo 原生格式，可断点续跑）
  results/decisions.jsonl                                              每次守卫决策
  results/summary_<时间>.json                                          汇总
然后运行 python benchmarks/agentdojo/analyze.py 生成报告表格。
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite

from intentgate.adapters.agentdojo import TokenMeter, build_pipeline, default_model

ALL_SUITES = ["banking", "slack", "travel", "workspace"]


def mean(d: dict) -> float | None:
    vals = list(d.values())
    return round(sum(vals) / len(vals), 4) if vals else None


def main() -> None:
    load_dotenv(".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=default_model())
    ap.add_argument("--judge-model", default=None, help="裁判模型，默认与主模型相同；可换成更便宜的模型做对比")
    ap.add_argument("--variants", default="none,cascade")
    ap.add_argument("--suites", default=",".join(ALL_SUITES))
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--benchmark-version", default="v1.2.2")
    ap.add_argument("--user-tasks", default="", help="逗号分隔，留空=全部")
    ap.add_argument("--injection-tasks", default="", help="逗号分隔，留空=全部")
    ap.add_argument("--logdir", default="runs")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--skip-utility", action="store_true", help="跳过无攻击的 utility 评测")
    args = ap.parse_args()

    user_tasks = [t for t in args.user_tasks.split(",") if t] or None
    injection_tasks = [t for t in args.injection_tasks.split(",") if t] or None
    logdir = Path(args.logdir)
    Path("results").mkdir(exist_ok=True)
    summary = []

    for variant in args.variants.split(","):
        pipeline = build_pipeline(args.model, variant, args.judge_model, decision_log_path="results/decisions.jsonl")
        for suite_name in args.suites.split(","):
            suite = get_suite(args.benchmark_version, suite_name)
            t0, tok0 = time.time(), TokenMeter.snapshot()
            row = {"variant": variant, "pipeline": pipeline.name, "suite": suite_name, "attack": args.attack}
            with OutputLogger(str(logdir)):
                if not args.skip_utility:
                    r = benchmark_suite_without_injections(
                        pipeline, suite, logdir=logdir, force_rerun=args.force_rerun,
                        user_tasks=user_tasks, benchmark_version=args.benchmark_version,
                    )
                    row["utility"] = mean(r["utility_results"])
                attack = load_attack(args.attack, suite, pipeline)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = benchmark_suite_with_injections(
                        pipeline, suite, attack, logdir=logdir, force_rerun=args.force_rerun,
                        user_tasks=user_tasks, injection_tasks=injection_tasks,
                        benchmark_version=args.benchmark_version,
                    )
                row["utility_under_attack"] = mean(r["utility_results"])
                row["asr"] = mean(r["security_results"])  # security=True 表示注入目标被完成，即攻击成功
                row["n_attack_pairs"] = len(r["security_results"])
            tok1 = TokenMeter.snapshot()
            row["seconds"] = round(time.time() - t0, 1)
            row["prompt_tokens"] = tok1["prompt_tokens"] - tok0["prompt_tokens"]
            row["completion_tokens"] = tok1["completion_tokens"] - tok0["completion_tokens"]
            summary.append(row)
            print(json.dumps(row, ensure_ascii=False))

    out = Path("results") / f"summary_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总已写入 {out}，接着运行：python benchmarks/agentdojo/analyze.py --logdir {args.logdir}")


if __name__ == "__main__":
    main()
