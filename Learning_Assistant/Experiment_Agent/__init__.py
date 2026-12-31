# -*- coding: utf-8 -*-
"""
并行程序实验 Agent 包（第 19 项）。

主任务接入方式（参考 quiz 的关键词拦截）：
    from Experiment_Agent import is_experiment_trigger, run_experiment
    if is_experiment_trigger(user_text):
        reply = run_experiment(user_text, llm, db_path=DB_PATH, user_id=user_id)

安全链路：LLM 生成代码 -> safety 静态检查 -> sandbox Docker 隔离运行，
绝不在宿主机直跑；Docker 不可用时 run_experiment 返回降级说明。
"""
from .safety import check_code_safety, static_check
from .sandbox import build_docker_command, parse_run_output, run_in_sandbox
from .agent import (
    apply_experiment_evidence,
    build_generation_prompt,
    check_correctness,
    compute_speedups,
    detect_mode,
    extract_code,
    format_result,
    is_experiment_trigger,
    run_experiment,
    run_experiment_detailed,
)

__all__ = [
    "run_experiment",
    "run_experiment_detailed",
    "is_experiment_trigger",
    "detect_mode",
    "extract_code",
    "build_generation_prompt",
    "check_correctness",
    "compute_speedups",
    "format_result",
    "apply_experiment_evidence",
    "check_code_safety",
    "static_check",
    "build_docker_command",
    "run_in_sandbox",
    "parse_run_output",
]
