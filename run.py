#!/usr/bin/env python3
"""
统一运行主程序，按顺序执行：
1. 数据采集
2. 数据标准化
3. 结构化抽取
4. 日报生成
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_STEPS = [
    ("数据采集", ["scripts/collect_data.py"]),
    ("数据标准化", ["scripts/normalize_data.py"]),
    ("结构化抽取", ["scripts/extract_schema.py"]),
    ("日报生成", ["scripts/analyze_news.py"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按顺序执行 AI 日报系统全流程")
    parser.add_argument("--python", default=sys.executable, help="用于执行各脚本的 Python 解释器")
    return parser.parse_args()


def run_step(python_bin: str, step_name: str, script_args: list[str]) -> None:
    command = [python_bin, *script_args]
    start_time = time.time()
    print(f"\n=== 开始{step_name} ===")
    print("命令:", " ".join(command))
    subprocess.run(command, cwd=ROOT_DIR, check=True)
    elapsed = time.time() - start_time
    print(f"=== 完成{step_name}，耗时 {elapsed:.2f}s ===")


def main() -> int:
    args = parse_args()
    try:
        for step_name, script_args in DEFAULT_STEPS:
            run_step(args.python, step_name, script_args)
    except subprocess.CalledProcessError as exc:
        print(f"\n流程中断：{exc.cmd} 返回非零退出码 {exc.returncode}")
        return exc.returncode or 1

    print("\n全流程执行完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
