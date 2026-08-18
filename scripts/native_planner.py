#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from lab_common import SCHEMA_VERSION, dump_json, load_json, shell_join, utc_now


def llama_fit_command(fit_path: str, candidate: dict, target_mib: int) -> list[str]:
    return [
        fit_path,
        "--model", candidate["model_path"],
        "-c", str(candidate["total_context"]),
        "--parallel", str(candidate["parallel_slots"]),
        "-b", str(candidate["batch"]),
        "-ub", str(candidate["micro_batch"]),
        "--cache-type-k", str(candidate["kv_type"]),
        "--cache-type-v", str(candidate["kv_type"]),
        "--fit-target", str(target_mib),
        "--fit-ctx", str(candidate["context_per_slot"]),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="生成后端原生规划建议，不启动推理服务")
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--backend-decision", required=True)
    parser.add_argument("--plan")
    parser.add_argument("--fit-target-mib", type=int, default=1024)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    hardware = load_json(args.hardware)
    decision = load_json(args.backend_decision)
    plan = load_json(args.plan) if args.plan and Path(args.plan).exists() else None
    backends = hardware.get("backends", {})
    server = backends.get("llama_server", {})
    fit = backends.get("llama_fit_params", {})
    vllm = backends.get("vllm", {})
    candidates = (plan or {}).get("candidates") or []
    first_candidate = candidates[0] if candidates else None

    llama_data = {
        "server_available": bool(server.get("available")),
        "server_path": server.get("path"),
        "native_fit_supported": bool(server.get("capabilities", {}).get("native_fit")),
        "fit_utility_available": bool(fit.get("available")),
        "fit_utility_path": fit.get("path"),
        "fit_target_mib": args.fit_target_mib,
        "first_candidate_id": first_candidate.get("id") if first_candidate else None,
        "independent_estimated_total_mib": (
            first_candidate.get("estimated", {}).get("total_mib") if first_candidate else None
        ),
        "proposed_fit_command": None,
        "proposed_fit_command_shell": None,
        "next_action": "independent_search",
    }
    if first_candidate and fit.get("available") and fit.get("path"):
        command = llama_fit_command(fit["path"], first_candidate, args.fit_target_mib)
        llama_data["proposed_fit_command"] = command
        llama_data["proposed_fit_command_shell"] = shell_join(command)
        llama_data["next_action"] = "run_native_fit_then_verify"
    elif first_candidate and server.get("capabilities", {}).get("native_fit"):
        llama_data["next_action"] = "start_with_ngl_auto_and_fit_then_verify"

    runtime = backends.get("python_runtime", {})
    vllm_data = {
        "available": bool(vllm.get("available")),
        "path": vllm.get("path"),
        "version": vllm.get("version"),
        "capabilities": vllm.get("capabilities", {}),
        "collect_env_captured": bool(vllm.get("collect_env")),
        "torch_architectures": (runtime.get("torch") or {}).get("architectures", []),
        "next_action": (
            "record_explicit_kv_budget_and_parse_runtime_capacity"
            if vllm.get("capabilities", {}).get("kv_cache_memory_bytes")
            else "record_explicit_gpu_utilization_and_parse_runtime_capacity"
        ),
    }

    output = {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "mode": "plan_only_no_model_load",
        "backend_decisions": decision.get("decisions", []),
        "llama_cpp": llama_data,
        "vllm": vllm_data,
        "cross_check": {
            "status": "pending_runtime_calibration",
            "rule": "原生建议与独立估算都不是验收结论；首次加载后以实测峰值和驻留证据校准。",
        },
    }
    dump_json(args.output, output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
