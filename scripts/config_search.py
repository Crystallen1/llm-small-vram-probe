#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import math
import os
import re
from typing import Any

from lab_common import SCHEMA_VERSION, dump_json, load_json, mib, utc_now


KV_BYTES_PER_ELEMENT = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}


def csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def csv_strings(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def batch_pairs(value: str) -> list[tuple[int, int]]:
    pairs = []
    for item in value.split(","):
        batch, micro = item.strip().split(":", 1)
        pairs.append((int(batch), int(micro)))
    return pairs


def quality_proxy(label: str) -> float:
    upper = label.upper()
    match = re.search(r"(?:IQ|Q)(\d)", upper)
    score = float(match.group(1)) if match else 0.0
    if "XL" in upper:
        score += 0.35
    elif "_L" in upper:
        score += 0.25
    elif "_M" in upper:
        score += 0.15
    elif "_S" in upper:
        score += 0.05
    return score


def kv_mib(model: dict, total_context: int, kv_type: str) -> float | None:
    blocks = model.get("block_count")
    kv_heads = model.get("kv_head_count")
    head_dim = model.get("head_dimension")
    element = KV_BYTES_PER_ELEMENT.get(kv_type)
    if not all([blocks, kv_heads, head_dim, element]):
        return None
    raw = (
        int(blocks)
        * int(kv_heads)
        * int(head_dim)
        * 2
        * int(total_context)
        * float(element)
    )
    return mib(raw) * 1.10


def layer_sizes_mib(model: dict) -> list[float]:
    rows = model.get("layer_bytes") or []
    if rows and any(row.get("stored_bytes", 0) for row in rows):
        return [mib(row.get("stored_bytes", 0)) for row in rows]
    blocks = int(model.get("block_count") or 0)
    if blocks <= 0:
        return []
    approximate_layer_total = model["size_bytes"] * 0.93
    return [mib(approximate_layer_total / blocks)] * blocks


def estimate_weight_mib(model: dict, ngl: int) -> float:
    layers = layer_sizes_mib(model)
    blocks = len(layers)
    if not layers:
        return 0.0
    if ngl > blocks:
        return mib(model["size_bytes"])
    selected = sum(layers[max(0, blocks - ngl):])
    # llama.cpp keeps small non-block tensors and allocator bookkeeping on GPU.
    return selected + min(192.0, mib(model.get("non_layer_tensor_bytes", 0)) * 0.20)


def candidate_for(
    model: dict,
    gpu: dict,
    baseline_used: float,
    safety_mib: float,
    runtime_mib: float,
    ctx_per_slot: int,
    slots: int,
    kv_type: str,
    batch: int,
    micro_batch: int,
) -> dict:
    total_context = ctx_per_slot * slots
    kv = kv_mib(model, total_context, kv_type)
    kv_estimate = kv if kv is not None else max(128.0, total_context / 2048.0 * 256.0)
    batch_buffer = 160.0 + 0.22 * micro_batch + 0.04 * batch
    total_vram = float(gpu["vram_total_mib"])
    budget = total_vram - baseline_used - safety_mib
    blocks = int(model.get("block_count") or 0)
    best_ngl = 0
    best_total = baseline_used + runtime_mib + kv_estimate + batch_buffer
    for ngl in range(0, blocks + 2):
        estimate = baseline_used + estimate_weight_mib(model, ngl) + runtime_mib + kv_estimate + batch_buffer
        if estimate <= total_vram - safety_mib:
            best_ngl = ngl
            best_total = estimate
        else:
            break

    alias = re.sub(r"[^A-Za-z0-9_.-]+", "-", os.path.basename(model["path"]).rsplit(".", 1)[0])[:80]
    args = [
        "-m", model["path"],
        "--alias", alias,
        "-ngl", str(best_ngl),
        "-c", str(total_context),
        "-np", str(slots),
        "-b", str(batch),
        "-ub", str(micro_batch),
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "--jinja",
        "--host", "127.0.0.1",
    ]
    return {
        "id": f"{alias}-kv{kv_type}-c{ctx_per_slot}x{slots}-b{batch}u{micro_batch}",
        "model_path": model["path"],
        "model_alias": alias,
        "quant_label": model.get("quant_label"),
        "quality_proxy": quality_proxy(model.get("quant_label") or ""),
        "kv_type": kv_type,
        "context_per_slot": ctx_per_slot,
        "total_context": total_context,
        "parallel_slots": slots,
        "batch": batch,
        "micro_batch": micro_batch,
        "estimated_ngl": best_ngl,
        "block_count": blocks,
        "estimated": {
            "baseline_used_mib": round(baseline_used, 2),
            "gpu_weight_mib": round(estimate_weight_mib(model, best_ngl), 2),
            "kv_cache_mib": round(kv_estimate, 2),
            "runtime_fixed_mib": round(runtime_mib, 2),
            "batch_buffer_mib": round(batch_buffer, 2),
            "total_mib": round(best_total, 2),
            "headroom_before_safety_mib": round(total_vram - best_total, 2),
            "search_budget_mib": round(budget, 2),
        },
        "server_args": args,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="生成小显存 llama.cpp 理论候选")
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--model", action="append", required=True, help="模型解析 JSON；可重复")
    parser.add_argument("--output", required=True)
    parser.add_argument("--contexts", default="2048,4096,8192", help="每槽上下文候选")
    parser.add_argument("--parallel", default="1,2")
    parser.add_argument("--kv-types", default="q4_0,q8_0")
    parser.add_argument("--batch-pairs", default="512:128,1024:256")
    parser.add_argument("--safety-mib", type=float, default=768.0)
    parser.add_argument("--runtime-mib", type=float, default=384.0)
    parser.add_argument("--max-trials", type=int, default=12)
    args = parser.parse_args()

    hardware = load_json(args.hardware)
    models = [load_json(path) for path in args.model]
    if not hardware.get("gpus"):
        raise SystemExit("hardware.json 中没有 NVIDIA GPU")
    gpu = hardware["gpus"][0]
    baseline_used = float(gpu.get("vram_used_mib") or 0)
    contexts = csv_ints(args.contexts)
    slots = csv_ints(args.parallel)
    kv_types = csv_strings(args.kv_types)
    pairs = batch_pairs(args.batch_pairs)

    candidates = []
    for model, ctx, parallel, kv_type, pair in itertools.product(models, contexts, slots, kv_types, pairs):
        candidates.append(
            candidate_for(
                model,
                gpu,
                baseline_used,
                args.safety_mib,
                args.runtime_mib,
                ctx,
                parallel,
                kv_type,
                pair[0],
                pair[1],
            )
        )

    # Put a cheap calibration configuration first, then prefer quality and useful context.
    candidates.sort(
        key=lambda row: (
            row["context_per_slot"] * row["parallel_slots"],
            row["parallel_slots"],
            0 if row["kv_type"] == "q4_0" else 1,
            row["batch"],
            -row["quality_proxy"],
        )
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "hardware_source": os.path.realpath(args.hardware),
        "model_sources": [os.path.realpath(path) for path in args.model],
        "assumptions": {
            "safety_mib": args.safety_mib,
            "runtime_fixed_mib": args.runtime_mib,
            "kv_block_overhead": "10%",
            "quality": "仅使用量化精度代理；未执行语义质量评测",
            "weight_allocation": "基于 GGUF 张量存储跨度；运行时重排可能不同",
        },
        "search_budget": {"max_trials": args.max_trials},
        "models": [
            {
                "path": model["path"],
                "quant_label": model.get("quant_label"),
                "size_bytes": model.get("size_bytes"),
                "block_count": model.get("block_count"),
            }
            for model in models
        ],
        "candidates": candidates,
    }
    dump_json(args.output, result)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
