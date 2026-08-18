#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from lab_common import SCHEMA_VERSION, dump_json, load_json, mib, utc_now


def inspect_hf_source(path_or_id: str) -> dict:
    path = Path(path_or_id).expanduser()
    if not path.exists():
        return {
            "source": path_or_id,
            "format": "huggingface_repo",
            "local": False,
            "size_bytes": None,
            "config": None,
            "quantization": None,
        }
    if not path.is_dir():
        raise ValueError(f"HF 来源必须是目录或仓库 ID：{path_or_id}")
    config = None
    config_path = path / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    weight_files = []
    size = 0
    for pattern in ("*.safetensors", "*.bin", "*.pt"):
        for item in path.glob(pattern):
            lowered = item.name.lower()
            if any(word in lowered for word in ("optimizer", "training_args", "rng_state")):
                continue
            weight_files.append(str(item.resolve()))
            size += item.stat().st_size
    quant = (config or {}).get("quantization_config")
    return {
        "source": str(path.resolve()),
        "format": "huggingface_local",
        "local": True,
        "size_bytes": size or None,
        "weight_files": weight_files,
        "config": config,
        "quantization": quant,
    }


def gguf_source(model_json: str) -> dict:
    model = load_json(model_json)
    return {
        "source": model["path"],
        "format": "gguf",
        "local": True,
        "size_bytes": model.get("size_bytes"),
        "quantization": model.get("quant_label"),
        "model": model,
    }


def required_vram_mib(source: dict, context: int, slots: int, safety_mib: float) -> dict:
    size = source.get("size_bytes")
    if size is None:
        return {"known": False, "minimum_mib": None}
    weights = mib(size) * (1.10 if source["format"].startswith("huggingface") else 1.04)
    # A planning fallback. Exact model-aware KV is computed for GGUF when metadata exists.
    kv = 256.0 * (context * slots / 2048.0)
    model = source.get("model") or {}
    if all(model.get(key) for key in ("block_count", "kv_head_count", "head_dimension")):
        raw = (
            int(model["block_count"])
            * int(model["kv_head_count"])
            * int(model["head_dimension"])
            * 2
            * context
            * slots
            * 2
        )
        kv = mib(raw) * 1.10
    runtime = 1024.0 if source["format"].startswith("huggingface") else 512.0
    return {
        "known": True,
        "weights_mib": round(weights, 2),
        "kv_mib": round(kv, 2),
        "runtime_mib": runtime,
        "safety_mib": safety_mib,
        "minimum_mib": round(weights + kv + runtime + safety_mib, 2),
    }


def torch_vllm_runtime(hardware: dict) -> dict:
    backends = hardware.get("backends", {})
    runtime = backends.get("python_runtime") or {}
    torch = runtime.get("torch") or {}
    vllm_import = runtime.get("vllm") or {}
    gpu = (hardware.get("gpus") or [{}])[0]
    capability = torch.get("device_capability")
    if not capability and gpu.get("compute_capability"):
        try:
            capability = [int(part) for part in str(gpu["compute_capability"]).split(".")[:2]]
        except ValueError:
            capability = None
    expected_arch = f"sm_{capability[0]}{capability[1]}" if capability and len(capability) >= 2 else None
    architectures = torch.get("architectures") or []
    arch_supported = expected_arch in architectures if expected_arch and architectures else False
    vllm_available = "error" not in vllm_import and bool(vllm_import.get("version"))
    return {
        "vllm_importable": vllm_available,
        "torch_cuda_available": bool(torch.get("cuda_available")),
        "expected_arch": expected_arch,
        "torch_architectures": architectures,
        "torch_arch_supported": arch_supported,
        "torch": torch,
        "vllm": vllm_import,
        "packages": runtime.get("packages") or {},
    }


def quant_method(source: dict) -> str | None:
    quant = source.get("quantization")
    if isinstance(quant, str):
        return quant.lower()
    if isinstance(quant, dict):
        primary = str(quant.get("quant_method") or quant.get("method") or quant.get("bits") or "").lower()
        serialized = json.dumps(quant, ensure_ascii=False).lower()
        return "nvfp4" if "nvfp4" in serialized else (primary or serialized)
    return None


def is_moe_source(source: dict) -> bool:
    config = source.get("config") or {}
    for key in ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"):
        try:
            if int(config.get(key) or 0) > 1:
                return True
        except (TypeError, ValueError):
            pass
    metadata = (source.get("model") or {}).get("metadata") or {}
    for key, value in metadata.items():
        if "expert_count" in key or "expert_used_count" in key:
            try:
                if int(value) > 1:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def decide(source: dict, hardware: dict, runtime: dict, context: int, slots: int, safety_mib: float) -> dict:
    gpu = (hardware.get("gpus") or [{}])[0]
    total = float(gpu.get("vram_total_mib") or 0)
    used = float(gpu.get("vram_used_mib") or 0)
    free_budget = max(0.0, total - used)
    fit = required_vram_mib(source, context, slots, safety_mib)
    llama = bool(hardware.get("backends", {}).get("llama_server", {}).get("available"))
    vllm = runtime["vllm_importable"] and runtime["torch_cuda_available"] and runtime["torch_arch_supported"]
    reasons: list[str] = []
    blockers: list[str] = []
    alternatives: list[dict] = []
    method = quant_method(source)
    is_moe = is_moe_source(source)

    if not runtime["vllm_importable"]:
        blockers.append("探测到的 Python 环境无法导入 vLLM")
    if not runtime["torch_cuda_available"]:
        blockers.append("PyTorch 报告 CUDA 不可用")
    if runtime["expected_arch"] and not runtime["torch_arch_supported"]:
        blockers.append(
            f"PyTorch Wheel 不包含 {runtime['expected_arch']}（已编译：{runtime['torch_architectures']}）"
        )

    if source["format"] == "gguf":
        recommended = "llama_cpp" if llama else "blocked"
        confidence = "high" if llama else "high"
        reasons.append("来源为 GGUF；llama.cpp 原生支持张量解析和分层卸载")
        if fit["known"] and fit["minimum_mib"] > free_budget:
            reasons.append("无法完整驻留 GPU，需要部分 CPU/GPU 分层卸载")
        else:
            reasons.append("可能可以完整驻留，但 GGUF 仍是 llama.cpp 的原生路径")
        if vllm:
            alternatives.append({"backend": "vllm", "status": "experimental_for_gguf", "reason": "仅在明确验证格式与模型兼容性后使用"})
    else:
        fits = fit["known"] and fit["minimum_mib"] <= free_budget
        if vllm and fits:
            recommended = "vllm"
            confidence = "high"
            reasons.extend([
                "Hugging Face 模型格式与当前 vLLM/PyTorch 运行时可行",
                "计算得到的权重 + KV + 运行时 + 安全余量能够放入可用 VRAM",
                "目标为连续批处理和多用户吞吐时优先 vLLM",
            ])
            if llama:
                alternatives.append({"backend": "llama_cpp", "status": "requires_gguf_conversion_or_file", "reason": "用于更激进的量化和分层卸载"})
        elif vllm and not fit["known"]:
            recommended = "conditional_vllm"
            confidence = "low"
            reasons.append("运行时可行，但本地权重大小未知；执行前必须下载或检查")
        elif vllm and not fits:
            recommended = "conditional"
            confidence = "medium"
            reasons.append("模型超过计算出的完整驻留预算")
            alternatives.append({"backend": "vllm", "status": "cpu_offload_or_more_quantization_required"})
            if llama:
                alternatives.append({"backend": "llama_cpp", "status": "recommended_after_gguf_quantization", "reason": "支持细粒度分层卸载"})
        elif llama:
            recommended = "llama_cpp_after_gguf"
            confidence = "medium"
            reasons.append("vLLM 运行时受阻；llama.cpp 可用，但需要 GGUF 来源")
        else:
            recommended = "blocked"
            confidence = "high"

    if method and "nvfp4" in method:
        capability = runtime.get("expected_arch") or "unknown"
        if capability not in ("sm_100", "sm_120"):
            blockers.append(f"NVFP4 路径需要已验证的 Blackwell 级内核；当前探测为 {capability}")
            if recommended == "vllm":
                recommended = "blocked"
    if is_moe:
        cpu_caps = hardware.get("cpu", {}).get("heterogeneous_cpu_capabilities", {})
        alternatives.append({
            "backend": "ktransformers",
            "status": "experimental_requires_model_support_validation",
            "reason": (
                "探测到 MoE；CPU 支持 AVX2，可进一步核对 KTransformers 的模型支持、NUMA 和 RAM"
                if cpu_caps.get("avx2")
                else "探测到 MoE，但未探测到 AVX2，CPU 异构专用内核路径受限"
            ),
        })
    return {
        "source": source["source"],
        "format": source["format"],
        "recommended_backend": recommended,
        "confidence": confidence,
        "fit_budget": fit,
        "available_vram_mib": free_budget,
        "reasons": reasons,
        "blockers": blockers,
        "alternatives": alternatives,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="根据探测证据选择 llama.cpp、vLLM 或实验性异构候选")
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--gguf-model", action="append", default=[], help="模型解析 JSON；可重复")
    parser.add_argument("--hf-model", action="append", default=[], help="本地 HF 目录或仓库 ID；可重复")
    parser.add_argument("--context", type=int, default=2048, help="每槽上下文")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--safety-mib", type=float, default=768.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not args.gguf_model and not args.hf_model:
        raise SystemExit("至少提供一个 --gguf-model 或 --hf-model")
    hardware = load_json(args.hardware)
    runtime = torch_vllm_runtime(hardware)
    sources = [gguf_source(path) for path in args.gguf_model]
    sources.extend(inspect_hf_source(path) for path in args.hf_model)
    result = {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "hardware_source": os.path.realpath(args.hardware),
        "workload": {"context_per_slot": args.context, "parallel_slots": args.parallel},
        "runtime": runtime,
        "sources": sources,
        "decisions": [decide(source, hardware, runtime, args.context, args.parallel, args.safety_mib) for source in sources],
        "policy": "按模型资源门槛与运行时能力决策，不使用统一 VRAM 阈值",
    }
    dump_json(args.output, result)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
