#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median
from typing import Any

from lab_common import SCHEMA_VERSION, dump_json, load_json, shell_join, utc_now


OOM_PATTERNS = re.compile(
    r"out of memory|cuda.*alloc|failed to allocate|ggml_cuda.*failed|cuda error.*memory",
    re.IGNORECASE,
)
UNSUPPORTED_PATTERNS = re.compile(
    r"unknown argument|invalid argument|unsupported|unknown model architecture|not supported",
    re.IGNORECASE,
)
DEPENDENCY_PATTERNS = re.compile(
    r"\bninja\b.*(?:required|not found|no such file)|module not found|modulenotfounderror|"
    r"cannot import name|failed to load.*(?:\.so|extension)|shared object file.*not found",
    re.IGNORECASE,
)


def gpu_used_mib() -> int | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return int(proc.stdout.strip().splitlines()[0]) if proc.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError):
        return None


def port_is_free(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def post_json(base_url: str, path: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base_url + path,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def health(base_url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def build_prompt(base_url: str, alias: str, target_tokens: int) -> tuple[list[dict], int | None]:
    unit = (
        "本地部署大语言模型需要综合考虑模型权重、显存容量、系统内存、"
        "KV缓存、上下文长度、并发数量、PCIe与推理速度。"
    )

    def messages(repeats: int) -> list[dict]:
        material = "\n".join(f"{i + 1}. {unit}" for i in range(repeats))
        return [{"role": "user", "content": "阅读材料后总结三个资源约束。\n" + material}]

    def count(repeats: int) -> int | None:
        current_messages = messages(repeats)
        attempts = (
            ("/tokenize", {"model": alias, "prompt": current_messages[0]["content"]}),
            ("/tokenize", {"content": current_messages[0]["content"], "add_special": True}),
            ("/v1/chat/completions/input_tokens", {"model": alias, "messages": current_messages}),
        )
        for path, payload in attempts:
            try:
                result = post_json(base_url, path, payload, 30)
                if result.get("count") is not None:
                    return int(result["count"])
                if isinstance(result.get("tokens"), list):
                    return len(result["tokens"])
                if result.get("input_tokens") is not None:
                    return int(result["input_tokens"])
            except Exception:
                continue
        return None

    first = count(1)
    if first is None:
        repeats = max(1, target_tokens // 40)
        return messages(repeats), None
    low, high = 1, max(2, target_tokens // max(1, first) * 2 + 4)
    while (value := count(high)) is not None and value < target_tokens:
        high *= 2
        if high > 4096:
            break
    best, best_tokens = 1, first
    while low <= high:
        middle = (low + high) // 2
        value = count(middle)
        if value is None:
            break
        if value <= target_tokens:
            best, best_tokens = middle, value
            low = middle + 1
        else:
            high = middle - 1
    return messages(best), best_tokens


def stream_ttft(base_url: str, payload: dict, timeout: float) -> dict:
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    stream_payload["max_tokens"] = min(32, int(payload.get("max_tokens", 32)))
    body = json.dumps(stream_payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    started = time.perf_counter()
    first_token = None
    events = 0
    content_events = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            events += 1
            try:
                event = json.loads(data)
                delta = event.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content") or delta.get("reasoning_content")
                if content:
                    content_events += 1
                    if first_token is None:
                        first_token = time.perf_counter() - started
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass
    total = time.perf_counter() - started
    approximate_decode = None
    if first_token is not None and content_events > 1 and total > first_token:
        approximate_decode = (content_events - 1) / (total - first_token)
    return {
        "ttft_s": first_token,
        "stream_events": events,
        "content_events": content_events,
        "total_s": total,
        "approx_decode_tps": approximate_decode,
    }


class VramMonitor:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples: list[dict] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            value = gpu_used_mib()
            if value is not None:
                self.samples.append({"time": time.time(), "used_mib": value})
            self.stop_event.wait(self.interval)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=3)

    @property
    def peak(self) -> int | None:
        return max((row["used_mib"] for row in self.samples), default=None)


def replace_flag(args: list[str], flag: str, value: str) -> list[str]:
    result = list(args)
    if flag in result:
        index = result.index(flag)
        result[index + 1] = value
    else:
        result.extend([flag, value])
    return result


def classify_failure(log_text: str, timed_out: bool, returncode: int | None) -> str:
    if timed_out:
        return "timeout"
    if OOM_PATTERNS.search(log_text):
        return "oom"
    if DEPENDENCY_PATTERNS.search(log_text):
        return "dependency_missing"
    if UNSUPPORTED_PATTERNS.search(log_text):
        return "unsupported"
    return "runtime_error" if returncode is not None else "unknown"


def terminate_owned(process: subprocess.Popen, grace: float = 10.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=grace)
        return
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def execute_load(
    base_url: str,
    payload: dict,
    timeout: float,
    total_requests: int,
    concurrency: int,
) -> tuple[list[dict], float]:
    load_started = time.perf_counter()

    def one_request() -> dict:
        started = time.perf_counter()
        try:
            response = post_json(base_url, "/v1/chat/completions", payload, timeout)
            ended = time.perf_counter()
            return {
                "wall_s": ended - started,
                "start_offset_s": started - load_started,
                "end_offset_s": ended - load_started,
                "finish_reason": response.get("choices", [{}])[0].get("finish_reason"),
                "usage": response.get("usage"),
                "timings": response.get("timings"),
                "error": None,
            }
        except Exception as exc:
            ended = time.perf_counter()
            return {
                "wall_s": ended - started,
                "start_offset_s": started - load_started,
                "end_offset_s": ended - load_started,
                "finish_reason": None,
                "usage": None,
                "timings": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(one_request) for _ in range(max(1, total_requests))]
        for future in as_completed(futures):
            rows.append(future.result())
    return rows, time.perf_counter() - load_started


def maximum_successful_overlap(rows: list[dict]) -> int:
    events: list[tuple[float, int]] = []
    for row in rows:
        if row.get("error"):
            continue
        start = row.get("start_offset_s")
        end = row.get("end_offset_s")
        if start is None or end is None or float(end) < float(start):
            continue
        events.append((float(start), 1))
        events.append((float(end), -1))
    active = 0
    maximum = 0
    for _, delta in sorted(events, key=lambda item: (item[0], -item[1])):
        active += delta
        maximum = max(maximum, active)
    return maximum


def summarize_measurements(rows: list[dict], stream: dict | None, load_window_s: float | None = None) -> dict:
    successful = [row for row in rows if not row.get("error")]
    failed = [row for row in rows if row.get("error")]
    prompt_tps = [row["timings"].get("prompt_per_second") for row in successful if row.get("timings")]
    decode_tps = [row["timings"].get("predicted_per_second") for row in successful if row.get("timings")]
    total_s = [float(row["wall_s"]) for row in successful]
    prompt_tps = [float(x) for x in prompt_tps if x is not None]
    decode_tps = [float(x) for x in decode_tps if x is not None]
    if not decode_tps and stream and stream.get("approx_decode_tps") is not None:
        decode_tps = [float(stream["approx_decode_tps"])]
    completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in successful)
    prompt_tokens = sum(int((row.get("usage") or {}).get("prompt_tokens") or 0) for row in successful)
    request_throughput = len(successful) / load_window_s if load_window_s and load_window_s > 0 else None
    sample_count = len(total_s)
    percentile_eligibility = {
        "p50": sample_count >= 2,
        "p95": sample_count >= 20,
        "p99": sample_count >= 100,
    }
    return {
        "requests": len(rows),
        "successful_requests": len(successful),
        "failed_requests": len(failed),
        "failure_rate": len(failed) / len(rows) if rows else None,
        "prompt_tps_mean": mean(prompt_tps) if prompt_tps else None,
        "prompt_tps_median": median(prompt_tps) if prompt_tps else None,
        "decode_tps_mean": mean(decode_tps) if decode_tps else None,
        "decode_tps_median": median(decode_tps) if decode_tps else None,
        "wall_s_mean": mean(total_s) if total_s else None,
        "latency_sample_count": sample_count,
        "percentile_eligibility": percentile_eligibility,
        "e2e_s_p50": percentile(total_s, 0.50) if percentile_eligibility["p50"] else None,
        "e2e_s_p95": percentile(total_s, 0.95) if percentile_eligibility["p95"] else None,
        "e2e_s_p99": percentile(total_s, 0.99) if percentile_eligibility["p99"] else None,
        "load_window_s": load_window_s,
        "request_throughput_rps": request_throughput,
        "prompt_token_throughput": prompt_tokens / load_window_s if load_window_s and load_window_s > 0 else None,
        "output_token_throughput": completion_tokens / load_window_s if load_window_s and load_window_s > 0 else None,
        "total_token_throughput": (prompt_tokens + completion_tokens) / load_window_s if load_window_s and load_window_s > 0 else None,
        "ttft_s": stream.get("ttft_s") if stream else None,
        "ttft_scope": "single_stream_probe" if stream else None,
        "decode_tps_method": "backend_timings" if any(row.get("timings") for row in successful) else (
            "stream_content_event_approximation" if decode_tps else None
        ),
    }


def validate_capacity(
    rows: list[dict],
    *,
    level: str,
    configured_context: int,
    configured_slots: int,
    target_prompt_tokens: int,
    required_fill_ratio: float,
) -> dict:
    actual = [
        int((row.get("usage") or {}).get("prompt_tokens") or 0)
        for row in rows if not row.get("error")
    ]
    successful = len(actual)
    observed_min = min(actual, default=0)
    observed_fill = observed_min / configured_context if configured_context else 0.0
    maximum_overlap = maximum_successful_overlap(rows)
    concurrent_verified = maximum_overlap >= configured_slots
    if level == "load":
        grade = "load_verified" if successful else "failed"
    elif observed_fill >= required_fill_ratio * 0.95 and concurrent_verified:
        grade = "capacity_verified" if level == "capacity" else "performance_sampled"
    else:
        grade = "load_verified" if successful else "failed"
    return {
        "requested_level": level,
        "grade": grade,
        "configured_context_per_slot": configured_context,
        "configured_slots": configured_slots,
        "target_prompt_tokens_per_request": target_prompt_tokens,
        "observed_prompt_tokens_min": observed_min or None,
        "observed_prompt_tokens_all": actual,
        "observed_context_fill_ratio_min": observed_fill if actual else None,
        "required_fill_ratio": required_fill_ratio,
        "concurrent_requests_succeeded": successful,
        "maximum_observed_request_overlap": maximum_overlap,
        "concurrent_slots_verified": concurrent_verified,
    }


def validation_satisfies(validation: dict, requested_level: str) -> bool:
    grade = validation.get("grade")
    if requested_level == "load":
        return grade in ("load_verified", "capacity_verified", "performance_sampled")
    if requested_level == "capacity":
        return grade in ("capacity_verified", "performance_sampled")
    return grade == "performance_sampled"


def run_trial(
    server: str,
    candidate: dict,
    ngl: int,
    trial_number: int,
    output_dir: Path,
    port: int,
    threads: int,
    startup_timeout: float,
    request_timeout: float,
    measured_requests: int,
    generated_tokens: int,
    prompt_tokens: int,
    benchmark: bool,
    validation_level: str = "load",
    capacity_fill_ratio: float = 0.85,
) -> dict:
    trial_id = f"trial-{trial_number:03d}-{candidate['id']}-ngl{ngl}"
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "-", trial_id)
    log_path = output_dir / "logs" / f"{safe_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    args = replace_flag(candidate["server_args"], "-ngl", str(ngl))
    args = replace_flag(args, "--port", str(port))
    args = replace_flag(args, "-t", str(threads))
    args = replace_flag(args, "-tb", str(threads))
    command = [server] + args
    started_at = utc_now()
    monitor = VramMonitor()
    timed_out = False
    process = None
    status = "failed"
    failure_class = None
    measurements: list[dict] = []
    stream_result = None
    load_window_s = None
    prompt_count = None
    capacity_target = prompt_tokens
    start_monotonic = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND: " + shell_join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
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
                if benchmark and validation_level in ("capacity", "performance"):
                    capacity_target = min(
                        max(64, int(candidate["context_per_slot"] * capacity_fill_ratio)),
                        max(64, candidate["context_per_slot"] - generated_tokens - 16),
                    )
                messages, prompt_count = build_prompt(base_url, candidate["model_alias"], capacity_target)
                warmup = {
                    "model": candidate["model_alias"],
                    "messages": [{"role": "user", "content": "用一句话说明什么是GPU显存。"}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                    "stream": False,
                }
                post_json(base_url, "/v1/chat/completions", warmup, request_timeout)
                if benchmark:
                    payload = {
                        "model": candidate["model_alias"],
                        "messages": messages,
                        "temperature": 0.0,
                        "max_tokens": generated_tokens,
                        "stream": False,
                    }
                    slots = max(1, int(candidate.get("parallel_slots") or 1))
                    if validation_level == "performance":
                        stream_result = stream_ttft(base_url, payload, request_timeout)
                        total_requests = max(measured_requests, slots)
                    elif validation_level == "capacity":
                        total_requests = slots
                    else:
                        total_requests = max(1, measured_requests)
                    measurements, load_window_s = execute_load(
                        base_url, payload, request_timeout, total_requests, slots
                    )
                status = "success" if not any(row.get("error") for row in measurements) else "failed"
            except Exception as exc:
                log.write(f"\nBENCHMARK_ERROR: {type(exc).__name__}: {exc}\n")
                log.flush()
                status = "failed"
        terminate_owned(process)
    monitor.stop()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if status != "success":
        failure_class = classify_failure(log_text, timed_out, process.returncode if process else None)
    validation = validate_capacity(
        measurements,
        level=validation_level,
        configured_context=int(candidate["context_per_slot"]),
        configured_slots=int(candidate["parallel_slots"]),
        target_prompt_tokens=capacity_target,
        required_fill_ratio=capacity_fill_ratio,
    )
    return {
        "trial_id": trial_id,
        "candidate_id": candidate["id"],
        "started_at": started_at,
        "duration_s": round(time.monotonic() - start_monotonic, 3),
        "status": status,
        "failure_class": failure_class,
        "ngl": ngl,
        "block_count": candidate.get("block_count"),
        "configuration": {
            "model_path": candidate["model_path"],
            "model_alias": candidate["model_alias"],
            "quant_label": candidate.get("quant_label"),
            "quality_proxy": candidate.get("quality_proxy"),
            "kv_type": candidate["kv_type"],
            "context_per_slot": candidate["context_per_slot"],
            "total_context": candidate["total_context"],
            "parallel_slots": candidate["parallel_slots"],
            "batch": candidate["batch"],
            "micro_batch": candidate["micro_batch"],
        },
        "command": command,
        "command_shell": shell_join(command),
        "log_path": str(log_path),
        "log_tail": "\n".join(log_text.splitlines()[-60:]),
        "peak_vram_mib": monitor.peak,
        "vram_samples": monitor.samples,
        "prompt_tokens_target": capacity_target,
        "prompt_tokens_measured": prompt_count,
        "validation": validation,
        "stream": stream_result,
        "measurements": measurements,
        "summary": summarize_measurements(measurements, stream_result, load_window_s),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="执行有界 llama-server 配置搜索")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--yes", action="store_true", help="确认执行有界真实 GPU 试跑")
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--busy-threshold-mib", type=int, default=512)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--max-trials", type=int)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--generated-tokens", type=int, default=64)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--validation-level", choices=["load", "capacity", "performance"], default="capacity")
    parser.add_argument("--capacity-fill-ratio", type=float, default=0.85)
    parser.add_argument("--threads", type=int, default=max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)))
    args = parser.parse_args()

    if not args.execute or not args.yes:
        raise SystemExit("真实试跑必须同时传入 --execute 和 --yes")
    if not 0.1 <= args.capacity_fill_ratio <= 0.95:
        raise SystemExit("--capacity-fill-ratio 必须在 0.10 到 0.95 之间")
    if args.validation_level == "performance" and args.requests < 20:
        raise SystemExit("performance 验证至少需要 --requests 20")
    if not os.access(args.server, os.X_OK):
        raise SystemExit(f"llama-server 不可执行：{args.server}")
    if not port_is_free(args.port):
        raise SystemExit(f"port_busy：127.0.0.1:{args.port}")
    baseline = gpu_used_mib()
    if baseline is None:
        raise SystemExit("nvidia-smi 显存查询失败")
    if baseline > args.busy_threshold_mib and not args.allow_busy_gpu:
        raise SystemExit(
            f"busy_gpu: baseline {baseline} MiB exceeds {args.busy_threshold_mib} MiB; "
            "stop the existing workload or explicitly pass --allow-busy-gpu"
        )

    plan = load_json(args.plan)
    candidates = plan.get("candidates") or []
    if not candidates:
        raise SystemExit("plan.json 中没有候选配置")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    max_trials = args.max_trials or int(plan.get("search_budget", {}).get("max_trials", 12))
    trials: list[dict] = []
    deadline = time.monotonic() + args.max_seconds

    def can_run() -> bool:
        return len(trials) < max_trials and time.monotonic() < deadline

    baseline_candidate = candidates[0]
    blocks = int(baseline_candidate.get("block_count") or 0)
    low, high = 0, blocks + 1
    first = min(high, max(0, int(baseline_candidate.get("estimated_ngl", 0))))
    queue = [first]
    tested: set[int] = set()
    best_ngl = None
    successful_ngls: set[int] = set()

    while queue and can_run():
        ngl = queue.pop(0)
        if ngl in tested:
            continue
        tested.add(ngl)
        trial = run_trial(
            args.server, baseline_candidate, ngl, len(trials) + 1, output_dir, args.port,
            args.threads, args.startup_timeout, args.request_timeout, 0,
            min(args.generated_tokens, 8), min(args.prompt_tokens, 64), False, "load", args.capacity_fill_ratio,
        )
        trials.append(trial)
        if trial["status"] == "success":
            successful_ngls.add(ngl)
            best_ngl = ngl if best_ngl is None else max(best_ngl, ngl)
            low = max(low, ngl + 1)
        else:
            high = min(high, ngl - 1)
        if low <= high:
            queue.append((low + high) // 2)

    verified: list[dict] = []
    for final_ngl in sorted(successful_ngls, reverse=True):
        if not can_run():
            break
        final_baseline = run_trial(
            args.server, baseline_candidate, final_ngl, len(trials) + 1, output_dir, args.port,
            args.threads, args.startup_timeout, args.request_timeout, args.requests,
            args.generated_tokens, args.prompt_tokens, True, args.validation_level, args.capacity_fill_ratio,
        )
        trials.append(final_baseline)
        if final_baseline["status"] == "success" and validation_satisfies(final_baseline["validation"], args.validation_level):
            verified.append(final_baseline)
            best_ngl = final_ngl
            break

    for candidate in candidates[1:]:
        if not can_run():
            break
        predicted = min(int(candidate.get("estimated_ngl", 0)), best_ngl if best_ngl is not None else blocks + 1)
        attempt = predicted
        while attempt >= 0 and can_run():
            trial = run_trial(
                args.server, candidate, attempt, len(trials) + 1, output_dir, args.port,
                args.threads, args.startup_timeout, args.request_timeout, args.requests,
                args.generated_tokens, args.prompt_tokens, True, args.validation_level, args.capacity_fill_ratio,
            )
            trials.append(trial)
            if trial["status"] == "success" and validation_satisfies(trial["validation"], args.validation_level):
                verified.append(trial)
                break
            if trial["failure_class"] == "unsupported":
                break
            attempt -= max(1, math.ceil(max(1, blocks) / 32))

    result = {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "plan_source": os.path.realpath(args.plan),
        "server": os.path.realpath(args.server),
        "baseline_gpu_used_mib": baseline,
        "limits": {
            "max_trials": max_trials,
            "max_seconds": args.max_seconds,
            "startup_timeout": args.startup_timeout,
            "generated_tokens": args.generated_tokens,
            "prompt_tokens": args.prompt_tokens,
            "validation_level": args.validation_level,
            "capacity_fill_ratio": args.capacity_fill_ratio,
        },
        "binary_search": {
            "candidate_id": baseline_candidate["id"],
            "best_ngl": best_ngl,
            "tested_ngl": sorted(tested),
            "startup_success_ngl": sorted(successful_ngls),
        },
        "trials": trials,
        "successful_trial_ids": [row["trial_id"] for row in verified],
        "stopped_by_budget": not can_run(),
    }
    dump_json(output_dir / "results.json", result)
    print(output_dir / "results.json")
    return 0 if verified else 2


if __name__ == "__main__":
    raise SystemExit(main())
