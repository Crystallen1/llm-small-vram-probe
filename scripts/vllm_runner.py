#!/usr/bin/env python3
from __future__ import annotations

import argparse
import atexit
import os
import re
import signal
import subprocess
import time
from pathlib import Path

from benchmark_runner import (
    PromptCalibrationError,
    VramMonitor,
    build_prompt,
    classify_failure,
    execute_load,
    failure_stops_branch,
    gpu_used_mib,
    health,
    port_is_free,
    stream_ttft,
    summarize_measurements,
    terminate_owned,
    validate_capacity,
    validation_satisfies,
)
from lab_common import SCHEMA_VERSION, dump_json, shell_join, utc_now


def csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def csv_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def csv_strings(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


ACTIVE_PROCESS: subprocess.Popen | None = None


def child_env(vllm: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = str(Path(vllm).resolve().parent) + os.pathsep + env.get("PATH", "")
    return env


def cleanup_active() -> None:
    global ACTIVE_PROCESS
    if ACTIVE_PROCESS is not None:
        terminate_owned(ACTIVE_PROCESS)
        ACTIVE_PROCESS = None


atexit.register(cleanup_active)


def _handle_signal(signum, _frame) -> None:
    cleanup_active()
    raise SystemExit(128 + signum)


for _signal in tuple(
    item for item in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if item is not None
):
    signal.signal(_signal, _handle_signal)


def supported_flags(vllm: str) -> set[str]:
    combined = ""
    for help_arg in ("--help=all", "--help"):
        result = subprocess.run(
            [vllm, "serve", help_arg],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
            check=False,
            env=child_env(vllm),
        )
        combined += "\n" + result.stdout
        if result.returncode == 0 and "--max-model-len" in result.stdout:
            break
    return set(re.findall(r"(?<!\w)(--[a-z0-9][a-z0-9-]+)", combined.lower()))


def add_flag(command: list[str], supported: set[str], flag: str, value: str | None = None) -> None:
    if flag not in supported:
        return
    command.append(flag)
    if value is not None:
        command.append(value)


def parse_native_memory(log_text: str) -> dict:
    patterns = {
        "model_load_gib": r"(?:model weights|model loading took|loading model weights took).*?([0-9.]+)\s*GiB",
        "weights_and_non_torch_gib": r"Actual usage is\s*([0-9.]+)\s*GiB\s*for consumed memory\s*\(weights \+ non-torch\)",
        "activation_peak_gib": r"([0-9.]+)\s*GiB\s*for peak activation",
        "cuda_graph_gib": r"CUDA graph pool memory:\s*([0-9.]+)\s*GiB\s*\(actual\)",
        "kv_cache_gib": r"Available KV cache memory:\s*([0-9.]+)\s*GiB",
        "kv_cache_tokens": r"GPU KV cache size:\s*([0-9,]+)\s*tokens",
        "max_concurrency": r"Maximum concurrency for [^:]+:\s*([0-9.]+)x",
    }
    parsed: dict[str, float | int] = {}
    for key, pattern in patterns.items():
        matches = re.findall(pattern, log_text, re.IGNORECASE)
        if not matches:
            continue
        value = matches[-1].replace(",", "")
        parsed[key] = int(value) if key == "kv_cache_tokens" else float(value)
    requested = re.findall(
        r"--kv-cache-memory(?:-bytes)?[= ](\d+)`?\s*\([^)]*\)\s*to fit into requested memory",
        log_text,
        re.IGNORECASE,
    )
    full = re.findall(
        r"--kv-cache-memory(?:-bytes)?[= ](\d+)`?\s*\([^)]*\)\s*to fully utilize gpu memory",
        log_text,
        re.IGNORECASE,
    )
    if requested:
        parsed["kv_cache_fit_requested_bytes"] = int(requested[-1])
    if full:
        parsed["kv_cache_full_utilization_bytes"] = int(full[-1])
        parsed["suggested_kv_cache_memory"] = str(int(full[-1]))
    return parsed


def wait_for_gpu_release(max_used_mib: int, timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        used = gpu_used_mib()
        if used is not None and used <= max_used_mib:
            return True
        time.sleep(1.0)
    return False


def make_fallback_candidate(configuration: dict, configured_contexts: list[int]) -> dict:
    context = int(configuration["context_per_slot"])
    lower_contexts = [value for value in sorted(set(configured_contexts)) if value < context]
    fallback_context = max(lower_contexts, default=max(512, context // 2))
    fallback_slots = max(1, int(configuration["parallel_slots"]) // 2)
    return {
        "context_per_slot": fallback_context,
        "parallel_slots": fallback_slots,
        "kv_type": configuration["kv_type"],
        "gpu_memory_utilization": round(
            max(0.5, float(configuration["gpu_memory_utilization"]) - 0.02), 2
        ),
        "cpu_offload_gb": float(configuration["cpu_offload_gb"]),
        "max_num_batched_tokens": max(2048, min(8192, fallback_context * fallback_slots)),
    }


def run_trial(
    vllm: str,
    model: str,
    alias: str,
    flags: set[str],
    candidate: dict,
    output_dir: Path,
    number: int,
    port: int,
    startup_timeout: float,
    request_timeout: float,
    requests: int,
    prompt_tokens: int,
    generated_tokens: int,
    validation_level: str,
    capacity_fill_ratio: float,
) -> dict:
    global ACTIVE_PROCESS
    trial_id = f"vllm-{number:03d}-c{candidate['context_per_slot']}-s{candidate['parallel_slots']}-kv{candidate['kv_type']}-off{candidate['cpu_offload_gb']}"
    log_path = output_dir / "logs" / f"{trial_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [vllm, "serve", model]
    add_flag(command, flags, "--host", "127.0.0.1")
    add_flag(command, flags, "--port", str(port))
    add_flag(command, flags, "--served-model-name", alias)
    add_flag(command, flags, "--max-model-len", str(candidate["context_per_slot"]))
    add_flag(command, flags, "--max-num-seqs", str(candidate["parallel_slots"]))
    add_flag(command, flags, "--max-num-batched-tokens", str(candidate["max_num_batched_tokens"]))
    add_flag(command, flags, "--gpu-memory-utilization", str(candidate["gpu_memory_utilization"]))
    if candidate["kv_type"] != "auto":
        add_flag(command, flags, "--kv-cache-dtype", candidate["kv_type"])
    if candidate["cpu_offload_gb"] > 0:
        add_flag(command, flags, "--cpu-offload-gb", str(candidate["cpu_offload_gb"]))

    monitor = VramMonitor()
    process = None
    status = "failed"
    failure_class = None
    timed_out = False
    measured = []
    stream = None
    load_window_s = None
    prompt_count = None
    capacity_target = prompt_tokens
    explicit_failure = None
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        executable_dir = str(Path(vllm).resolve().parent)
        command_shell = f"PATH={executable_dir}:$PATH {shell_join(command)}"
        log.write("COMMAND: " + command_shell + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=child_env(vllm),
        )
        ACTIVE_PROCESS = process
        monitor.attach(process.pid)
        monitor.start()
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            if health(base_url):
                status = "ready"
                break
            time.sleep(1)
        else:
            timed_out = True

        if status == "ready":
            try:
                warmup = {
                    "model": alias,
                    "messages": [{"role": "user", "content": "用一句话说明什么是GPU显存。"}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                    "stream": False,
                }
                warmup_rows, warmup_window = execute_load(base_url, warmup, request_timeout, 1, 1)
                if any(row.get("error") for row in warmup_rows):
                    measured = warmup_rows
                    load_window_s = warmup_window
                    status = "failed"
                if status != "failed" and validation_level in ("capacity", "performance"):
                    capacity_target = min(
                        max(64, int(candidate["context_per_slot"] * capacity_fill_ratio)),
                        max(64, candidate["context_per_slot"] - generated_tokens - 16),
                    )
                if status == "failed":
                    raise RuntimeError("warmup request failed")
                messages, prompt_count = build_prompt(base_url, alias, capacity_target)
                payload = {
                    "model": alias,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": generated_tokens,
                    "stream": False,
                }
                slots = max(1, int(candidate["parallel_slots"]))
                if validation_level == "performance":
                    stream = stream_ttft(base_url, payload, request_timeout)
                    total_requests = max(requests, slots)
                elif validation_level == "capacity":
                    total_requests = slots
                else:
                    total_requests = 1
                measured, load_window_s = execute_load(
                    base_url, payload, request_timeout, total_requests, slots
                )
                status = "success" if not any(row.get("error") for row in measured) else "failed"
            except PromptCalibrationError as exc:
                explicit_failure = "workload_invalid"
                log.write(f"\nBENCHMARK_ERROR: {type(exc).__name__}: {exc}\n")
                log.flush()
                status = "failed"
            except Exception as exc:
                log.write(f"\nBENCHMARK_ERROR: {type(exc).__name__}: {exc}\n")
                log.flush()
                status = "failed"
        terminate_owned(process)
        ACTIVE_PROCESS = None
    monitor.stop()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if status != "success":
        failure_class = classify_failure(
            log_text,
            timed_out,
            process.returncode if process else None,
            explicit=explicit_failure,
            measurements=measured,
        )
    validation = validate_capacity(
        measured,
        level=validation_level,
        configured_context=int(candidate["context_per_slot"]),
        configured_slots=int(candidate["parallel_slots"]),
        target_prompt_tokens=capacity_target,
        required_fill_ratio=capacity_fill_ratio,
    )
    native_memory = parse_native_memory(log_text)
    return {
        "trial_id": trial_id,
        "candidate_id": trial_id,
        "started_at": utc_now(),
        "duration_s": round(time.monotonic() - started, 3),
        "status": status,
        "failure_class": failure_class,
        "ngl": None,
        "configuration": {
            "backend": "vllm",
            "model_path": model,
            "model_alias": alias,
            "quant_label": "HF-config",
            "quality_proxy": 10.0,
            "kv_type": candidate["kv_type"],
            "context_per_slot": candidate["context_per_slot"],
            "total_context": candidate["context_per_slot"] * candidate["parallel_slots"],
            "parallel_slots": candidate["parallel_slots"],
            "batch": candidate["max_num_batched_tokens"],
            "micro_batch": None,
            "gpu_memory_utilization": candidate["gpu_memory_utilization"],
            "cpu_offload_gb": candidate["cpu_offload_gb"],
        },
        "command": command,
        "command_shell": command_shell,
        "environment": {"path_prepend": str(Path(vllm).resolve().parent)},
        "log_path": str(log_path),
        "log_tail": "\n".join(log_text.splitlines()[-60:]),
        "peak_vram_mib": monitor.peak,
        "telemetry_summary": monitor.summary,
        "vram_samples": monitor.samples,
        "prompt_tokens_target": capacity_target,
        "prompt_tokens_measured": prompt_count,
        "validation": validation,
        "native_memory": native_memory,
        "stream": stream,
        "measurements": measured,
        "summary": summarize_measurements(measured, stream, load_window_s),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="执行有界 vLLM 适配与服务试验")
    parser.add_argument("--vllm", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contexts", default="2048,4096,8192")
    parser.add_argument("--parallel", default="1,2")
    parser.add_argument("--kv-types", default="auto")
    parser.add_argument("--gpu-memory-utilization", default="0.92", help="显式显存利用率候选，例如 0.85,0.92")
    parser.add_argument("--cpu-offload-gb", default="0", help="必须显式指定，例如 0,4,8")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--busy-threshold-mib", type=int, default=512)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--max-trials", type=int, default=8)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--generated-tokens", type=int, default=64)
    parser.add_argument("--validation-level", choices=["load", "capacity", "performance"], default="capacity")
    parser.add_argument("--capacity-fill-ratio", type=float, default=0.85)
    parser.add_argument("--no-cold-retest", action="store_true", help="跳过推荐点独立冷启动复验")
    parser.add_argument("--no-fallback-verification", action="store_true", help="跳过保守回退点验证")
    args = parser.parse_args()
    if not args.execute or not args.yes:
        raise SystemExit("真实试跑必须同时传入 --execute 和 --yes")
    if not os.access(args.vllm, os.X_OK):
        raise SystemExit(f"未找到 vLLM 可执行文件：{args.vllm}")
    if not 0.1 <= args.capacity_fill_ratio <= 0.95:
        raise SystemExit("--capacity-fill-ratio 必须在 0.10 到 0.95 之间")
    if args.validation_level == "performance" and args.requests < 20:
        raise SystemExit("performance 验证至少需要 --requests 20；p95 不能由少量样本外推")
    if not port_is_free(args.port):
        raise SystemExit(f"port_busy：127.0.0.1:{args.port}")
    baseline = gpu_used_mib()
    if baseline is None:
        raise SystemExit("nvidia-smi 显存查询失败")
    if baseline > args.busy_threshold_mib and not args.allow_busy_gpu:
        raise SystemExit(f"busy_gpu：基线占用 {baseline} MiB 超过阈值")
    flags = supported_flags(args.vllm)
    required = {"--host", "--port", "--max-model-len", "--max-num-seqs"}
    missing = sorted(required - flags)
    if missing:
        raise SystemExit(f"vLLM CLI 不兼容，缺少参数：{missing}")

    alias = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(args.model).name or "model")[:80]
    candidates = []
    for context in csv_ints(args.contexts):
        for slots in csv_ints(args.parallel):
            for kv in csv_strings(args.kv_types):
                for util in csv_floats(args.gpu_memory_utilization):
                    for offload in csv_floats(args.cpu_offload_gb):
                        candidates.append(
                            {
                                "context_per_slot": context,
                                "parallel_slots": slots,
                                "kv_type": kv,
                                "gpu_memory_utilization": util,
                                "cpu_offload_gb": offload,
                                "max_num_batched_tokens": max(2048, min(8192, context * slots)),
                            }
                        )
    candidates.sort(
        key=lambda row: (
            row["context_per_slot"] * row["parallel_slots"],
            row["parallel_slots"],
            row["context_per_slot"],
            -row["cpu_offload_gb"],
        ),
        reverse=True,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    trials = []
    deadline = time.monotonic() + args.max_seconds
    wants_retest = args.validation_level != "load" and not args.no_cold_retest
    wants_fallback = args.validation_level != "load" and not args.no_fallback_verification
    reserved_verification_trials = int(wants_retest) + int(wants_fallback)
    search_trial_limit = max(1, args.max_trials - reserved_verification_trials)
    stopped_after_success = False
    for candidate in candidates:
        if len(trials) >= search_trial_limit or time.monotonic() >= deadline:
            break
        trial = run_trial(
            args.vllm, args.model, alias, flags, candidate, output, len(trials) + 1,
            args.port, args.startup_timeout, args.request_timeout, args.requests,
            args.prompt_tokens, args.generated_tokens,
            args.validation_level, args.capacity_fill_ratio,
        )
        trial["role"] = "search"
        trials.append(trial)
        if failure_stops_branch(trial.get("failure_class")):
            break
        if args.validation_level != "performance" and validation_satisfies(
            trial.get("validation", {}), args.validation_level
        ):
            stopped_after_success = True
            break

    successful_search = [
        row for row in trials
        if row.get("role") == "search" and row.get("status") == "success"
        and validation_satisfies(row.get("validation", {}), args.validation_level)
    ]
    primary = max(
        successful_search,
        key=lambda row: (
            int(row.get("validation", {}).get("observed_prompt_tokens_min") or 0)
            * int(row.get("configuration", {}).get("parallel_slots") or 1),
            float(row.get("summary", {}).get("output_token_throughput") or 0),
        ),
        default=None,
    )

    verification_budget_exhausted = False
    verification_blockers: list[str] = []

    def can_verify() -> bool:
        return len(trials) < args.max_trials and time.monotonic() < deadline

    cold_retest = None
    fallback = None
    if primary and wants_retest:
        if can_verify() and wait_for_gpu_release(max(args.busy_threshold_mib, baseline + 512)):
            cfg = primary["configuration"]
            retest_candidate = {
                "context_per_slot": int(cfg["context_per_slot"]),
                "parallel_slots": int(cfg["parallel_slots"]),
                "kv_type": cfg["kv_type"],
                "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
                "cpu_offload_gb": float(cfg["cpu_offload_gb"]),
                "max_num_batched_tokens": int(cfg["batch"]),
            }
            cold_retest = run_trial(
                args.vllm, args.model, alias, flags, retest_candidate, output, len(trials) + 1,
                args.port, args.startup_timeout, args.request_timeout, args.requests,
                args.prompt_tokens, args.generated_tokens, args.validation_level,
                args.capacity_fill_ratio,
            )
            cold_retest["role"] = "cold_retest"
            trials.append(cold_retest)
        else:
            if not can_verify():
                verification_budget_exhausted = True
            else:
                verification_blockers.append("cold_retest_gpu_not_released")

    if primary and wants_fallback:
        if can_verify() and wait_for_gpu_release(max(args.busy_threshold_mib, baseline + 512)):
            cfg = primary["configuration"]
            configured_contexts = sorted(set(csv_ints(args.contexts)))
            fallback_candidate = make_fallback_candidate(cfg, configured_contexts)
            fallback = run_trial(
                args.vllm, args.model, alias, flags, fallback_candidate, output, len(trials) + 1,
                args.port, args.startup_timeout, args.request_timeout, args.requests,
                args.prompt_tokens, args.generated_tokens, args.validation_level,
                args.capacity_fill_ratio,
            )
            fallback["role"] = "fallback"
            trials.append(fallback)
        else:
            if not can_verify():
                verification_budget_exhausted = True
            else:
                verification_blockers.append("fallback_gpu_not_released")

    cold_retest_verified = bool(
        cold_retest and cold_retest.get("status") == "success"
        and validation_satisfies(cold_retest.get("validation", {}), args.validation_level)
    )
    fallback_verified = bool(
        fallback and fallback.get("status") == "success"
        and validation_satisfies(fallback.get("validation", {}), args.validation_level)
    )
    search_budget_exhausted = not primary and (
        len(trials) >= search_trial_limit or time.monotonic() >= deadline
    )
    budget_exhausted = search_budget_exhausted or verification_budget_exhausted
    final_gpu_released = wait_for_gpu_release(max(args.busy_threshold_mib, baseline + 512))
    final_gpu_used_mib = gpu_used_mib()
    if not final_gpu_released:
        verification_blockers.append("final_gpu_not_released")
    recommendation_verified = bool(primary) and (cold_retest_verified or not wants_retest) and final_gpu_released
    fallback_complete = (fallback_verified or not wants_fallback) and final_gpu_released

    result = {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "backend": "vllm",
        "model": args.model,
        "vllm": os.path.realpath(args.vllm),
        "baseline_gpu_used_mib": baseline,
        "limits": {"max_trials": args.max_trials, "max_seconds": args.max_seconds},
        "validation_level": args.validation_level,
        "capacity_fill_ratio": args.capacity_fill_ratio,
        "search_strategy": "largest_capacity_then_monotonic_fallback",
        "recommended_trial_id": primary.get("trial_id") if primary else None,
        "cold_retest_trial_id": cold_retest.get("trial_id") if cold_retest else None,
        "fallback_trial_id": fallback.get("trial_id") if fallback else None,
        "recommendation_verified": recommendation_verified,
        "fallback_verified": fallback_complete,
        "verification_blockers": verification_blockers,
        "final_gpu_released": final_gpu_released,
        "final_gpu_used_mib": final_gpu_used_mib,
        "trials": trials,
        "successful_trial_ids": [
            row["trial_id"] for row in trials
            if row["status"] == "success" and validation_satisfies(row.get("validation", {}), args.validation_level)
        ],
        "stopped_after_success": stopped_after_success,
        "budget_exhausted": budget_exhausted,
        "stopped_by_budget": budget_exhausted,
    }
    dump_json(output / "results.json", result)
    print(output / "results.json")
    if not result["successful_trial_ids"]:
        return 2
    if args.validation_level != "load" and not (
        result["recommendation_verified"] and result["fallback_verified"]
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
