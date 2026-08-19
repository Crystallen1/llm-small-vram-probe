#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any

from lab_common import dump_json, load_json, utc_now


def fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}{suffix}"
    return str(value)


def successful_trials(results: dict | None) -> list[dict]:
    if not results:
        return []
    return [row for row in results.get("trials", []) if row.get("status") == "success" and row.get("measurements")]


def validation_grade(row: dict) -> str:
    return row.get("validation", {}).get("grade") or "legacy_ungraded"


def verified_capacity(row: dict) -> int:
    validation = row.get("validation", {})
    if validation_grade(row) not in ("capacity_verified", "performance_sampled"):
        return 0
    return int(validation.get("observed_prompt_tokens_min") or 0) * int(
        validation.get("configured_slots") or row.get("configuration", {}).get("parallel_slots") or 1
    )


def measurement_sample_count(row: dict) -> int:
    return sum(1 for item in row.get("measurements", []) if not item.get("error"))


def observed_prompt_min(row: dict) -> int | None:
    explicit = row.get("validation", {}).get("observed_prompt_tokens_min")
    if explicit:
        return int(explicit)
    values = [
        int((item.get("usage") or {}).get("prompt_tokens") or 0)
        for item in row.get("measurements", []) if not item.get("error")
    ]
    return min(values, default=0) or None


def reportable_p95(row: dict) -> float | None:
    eligible = row.get("summary", {}).get("percentile_eligibility", {}).get("p95")
    if eligible is True or (eligible is None and measurement_sample_count(row) >= 20):
        return row.get("summary", {}).get("e2e_s_p95")
    return None


def hf_model_rows(decision: dict | None) -> list[dict]:
    rows: list[dict] = []
    for source in (decision or {}).get("sources", []):
        if not str(source.get("format", "")).startswith("huggingface"):
            continue
        config = source.get("config") or {}
        text = config.get("text_config") or config
        quant = config.get("quantization_config") or text.get("quantization_config") or {}
        quant_label = quant.get("quant_method") or quant.get("format") or config.get("dtype") or text.get("dtype")
        architectures = config.get("architectures") or text.get("architectures") or []
        rows.append({
            "path": source.get("source"),
            "architecture": architectures[0] if architectures else config.get("model_type") or text.get("model_type"),
            "quant_label": quant_label,
            "size_bytes": source.get("size_bytes"),
            "block_count": text.get("num_hidden_layers") or text.get("num_layers"),
            "kv_head_count": text.get("num_key_value_heads"),
            "head_dimension": text.get("head_dim") or (
                int(text["hidden_size"]) // int(text["num_attention_heads"])
                if text.get("hidden_size") and text.get("num_attention_heads") else None
            ),
        })
    return rows


def pareto_trials(rows: list[dict]) -> list[dict]:
    rows = [row for row in rows if verified_capacity(row) > 0]
    pareto = []
    for row in rows:
        cfg = row.get("configuration", {})
        summary = row.get("summary", {})
        capacity = verified_capacity(row)
        speed = float(summary.get("output_token_throughput") or 0)
        vram = float(row.get("peak_vram_mib") or float("inf"))
        dominated = False
        for other in rows:
            if other is row:
                continue
            ocfg = other.get("configuration", {})
            osummary = other.get("summary", {})
            other_capacity = verified_capacity(other)
            osp = float(osummary.get("output_token_throughput") or 0)
            ov = float(other.get("peak_vram_mib") or float("inf"))
            if other_capacity >= capacity and osp >= speed and ov <= vram and (
                other_capacity > capacity or osp > speed or ov < vram
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(row)
    return sorted(
        pareto,
        key=lambda row: (
            -verified_capacity(row),
            -(row.get("summary", {}).get("output_token_throughput") or 0),
            row.get("peak_vram_mib") or 10**9,
        ),
    )


def choose_recommendation(rows: list[dict], total_vram: float | None) -> tuple[dict | None, dict | None]:
    verified = [row for row in rows if verified_capacity(row) > 0]
    if not verified:
        return None, None
    safe = []
    for row in verified:
        peak = row.get("peak_vram_mib")
        if total_vram and peak and peak <= total_vram * 0.92:
            safe.append(row)
    pool = safe or verified
    recommended = max(
        pool,
        key=lambda row: (
            verified_capacity(row),
            row.get("summary", {}).get("output_token_throughput") or 0,
            -(row.get("peak_vram_mib") or 10**9),
        ),
    )
    fallback_candidates = [
        row for row in verified
        if row is not recommended and verified_capacity(row) < verified_capacity(recommended)
    ]
    fallback = max(
        fallback_candidates,
        key=lambda row: (verified_capacity(row), row.get("summary", {}).get("output_token_throughput") or 0),
        default=None,
    )
    return recommended, fallback


def markdown_report(hardware: dict, decision: dict | None, models: list[dict], plan: dict | None, results: dict | None, discovery: dict | None = None, native_planning: dict | None = None) -> tuple[str, dict]:
    gpu = (hardware.get("gpus") or [{}])[0]
    backends = hardware.get("backends", {})
    rows = successful_trials(results)
    pareto = pareto_trials(rows)
    recommended, fallback = choose_recommendation(rows, gpu.get("vram_total_mib"))
    if results and "recommendation_verified" in results:
        by_id = {row.get("trial_id"): row for row in rows}
        recommended = by_id.get(results.get("recommended_trial_id")) if results.get("recommendation_verified") else None
        fallback = by_id.get(results.get("fallback_trial_id")) if results.get("fallback_verified") else None
    lines = [
        "# 大模型小显存探测报告",
        "",
        f"> 生成时间：{utc_now()}  ",
        "> 结论基于远程探测与实际试跑；未执行的配置只标记为理论估算。",
        "",
        "## 结论",
        "",
    ]
    if decision and decision.get("decisions"):
        for item in decision["decisions"]:
            lines.append(
                f"- `{item['source']}`：推荐 **{item['recommended_backend']}**（置信度 {item['confidence']}）。"
            )
            for reason in item.get("reasons", []):
                lines.append(f"  - {reason}")
            for blocker in item.get("blockers", []):
                lines.append(f"  - 阻塞项：{blocker}")
    else:
        lines.append("- 尚无后端决策数据。")

    if recommended:
        lines.extend([
            f"- 推荐实测配置：`{recommended['trial_id']}`，验收等级 **{validation_grade(recommended)}**，实测并发上下文容量 {verified_capacity(recommended)} tokens，峰值显存 {fmt(recommended.get('peak_vram_mib'), 0)} MiB。",
            f"- 推荐启动命令：`{recommended['command_shell']}`",
        ])
        total_vram = gpu.get("vram_total_mib")
        if total_vram and recommended.get("peak_vram_mib"):
            headroom = total_vram - recommended["peak_vram_mib"]
            if headroom / total_vram < 0.1:
                lines.append(f"- 显存余量提醒：推荐点仅剩 {fmt(headroom, 0)} MiB（{fmt(headroom / total_vram * 100)}%），属于偏激进容量配置。")
    elif rows:
        if results and results.get("recommended_trial_id") and not results.get("recommendation_verified", True):
            lines.append("- 主候选已成功，但独立冷启动复验未通过或未完成，因此暂不生成最终推荐命令。")
        else:
            lines.append("- 已有服务启动或短请求成功记录，但没有配置通过长上下文并发容量验收，因此暂不生成生产推荐命令。")
    if fallback:
        lines.append(f"- 回退命令：`{fallback['command_shell']}`")
    if results and results.get("final_gpu_released") is not None:
        lines.append(
            f"- 收尾 GPU：{'已释放' if results.get('final_gpu_released') else '未确认释放'}，"
            f"最终占用 {results.get('final_gpu_used_mib') if results.get('final_gpu_used_mib') is not None else '—'} MiB。"
        )

    lines.extend([
        "",
        "## 硬件与运行时",
        "",
        "| 项目 | 结果 |",
        "|---|---|",
        f"| 主机 | `{hardware.get('hostname', '—')}` |",
        f"| GPU | {gpu.get('name', '—')} |",
        f"| VRAM | {fmt(gpu.get('vram_total_mib'), 0)} MiB（探测时使用 {fmt(gpu.get('vram_used_mib'), 0)} MiB） |",
        f"| Compute Capability | {gpu.get('compute_capability') or '—'} |",
        f"| Driver / CUDA max | {gpu.get('driver_version') or '—'} / {gpu.get('cuda_driver_max') or '—'} |",
        f"| PCIe（空闲探测） | Gen {gpu.get('pcie_gen_current') or '—'} ×{gpu.get('pcie_width_current') or '—'}（最大 Gen {gpu.get('pcie_gen_max') or '—'} ×{gpu.get('pcie_width_max') or '—'}） |",
        f"| CPU quota | {hardware.get('cpu', {}).get('cgroup_quota_cpus') or hardware.get('cpu', {}).get('affinity_count') or '—'} |",
        f"| RAM limit | {fmt((hardware.get('memory', {}).get('effective_limit_bytes') or 0) / 1024**3)} GiB |",
        f"| vLLM / Python | `{backends.get('vllm', {}).get('path') or '—'}` / `{backends.get('python_runtime', {}).get('python') or '—'}` |",
    ])
    llama_caps = backends.get("llama_server", {}).get("capabilities", {})
    vllm_caps = backends.get("vllm", {}).get("capabilities", {})
    cpu_caps = hardware.get("cpu", {}).get("heterogeneous_cpu_capabilities", {})
    lines.extend([
        "",
        "## 原生规划与异构能力",
        "",
        "| 能力 | 探测结果 | 流程影响 |",
        "|---|---|---|",
        f"| llama.cpp 原生 Fit | {'支持' if llama_caps.get('native_fit') else '未探测到'} | {'先用 --fit 产生候选，再实测校准' if llama_caps.get('native_fit') else '使用独立估算与有界二分'} |",
        f"| llama-fit-params | {'可用' if backends.get('llama_fit_params', {}).get('available') else '不可用'} | {'Run 预检可生成拟合参数' if backends.get('llama_fit_params', {}).get('available') else '跳过原生离线拟合'} |",
        f"| vLLM collect-env | {'支持' if vllm_caps.get('collect_env') else '未探测到'} | {'环境指纹已纳入 hardware.json' if vllm_caps.get('collect_env') else '依赖基础运行时探测'} |",
        f"| vLLM 显式 KV 字节预算 | {'支持' if vllm_caps.get('kv_cache_memory_bytes') else '未探测到'} | {'可固定 KV 预算提高复现性' if vllm_caps.get('kv_cache_memory_bytes') else '记录显存利用率和启动后 KV 容量'} |",
        f"| CPU AVX2/AVX512/AMX | {cpu_caps.get('avx2', False)}/{cpu_caps.get('avx512', False)}/{cpu_caps.get('amx_tile', False)} | {'可评估 KTransformers MoE 异构分支' if cpu_caps.get('avx2') else '异构 CPU 专用内核受限'} |",
    ])
    if native_planning:
        llama_native = native_planning.get("llama_cpp", {})
        vllm_native = native_planning.get("vllm", {})
        uses_vllm = any(item.get("recommended_backend") == "vllm" for item in (decision or {}).get("decisions", []))
        lines.append("")
        if uses_vllm:
            lines.append(f"- vLLM 原生规划下一步：`{vllm_native.get('next_action') or '—'}`。")
        else:
            lines.extend([
                f"- llama.cpp 原生规划下一步：`{llama_native.get('next_action') or '—'}`。",
                f"- 独立估算首候选：{fmt(llama_native.get('independent_estimated_total_mib'), 0)} MiB；原生 Fit 目标余量：{fmt(llama_native.get('fit_target_mib'), 0)} MiB。",
            ])
            if llama_native.get("proposed_fit_command_shell"):
                lines.append(f"- Run 阶段建议先执行：`{llama_native['proposed_fit_command_shell']}`")
    if discovery:
        lines.extend([
            "",
            "## 模型发现",
            "",
            f"- 扫描目录：{', '.join(f'`{path}`' for path in discovery.get('scanned_roots', [])) or '无可用目录'}",
            f"- GGUF：{len(discovery.get('gguf', []))} 个；Hugging Face：{len(discovery.get('huggingface', []))} 个。",
        ])
        for row in discovery.get("gguf", []):
            lines.append(f"  - GGUF `{row['path']}`（{fmt(row['size_bytes'] / 1024**3)} GiB）")
        for row in discovery.get("huggingface", []):
            lines.append(f"  - HF `{row['path']}`（{fmt(row['size_bytes'] / 1024**3)} GiB）")
    lines.extend([
        "",
        "## 模型结构",
        "",
        "| 模型 | 架构 | 量化 | 大小 GiB | 层数 | KV Heads | Head Dim |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    display_models = list(models) + hf_model_rows(decision)
    for model in display_models:
        lines.append(
            f"| `{model.get('path')}` | {model.get('architecture') or '—'} | {model.get('quant_label') or '—'} | "
            f"{fmt((model.get('size_bytes') or 0) / 1024**3)} | {model.get('block_count') or '—'} | "
            f"{model.get('kv_head_count') or '—'} | {model.get('head_dimension') or '—'} |"
        )

    lines.extend(["", "## 理论候选", ""])
    if plan:
        lines.extend([
            "| ID | KV | 每槽上下文 × 槽位 | Batch/µBatch | 估算 ngl | 估算显存 MiB |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for item in plan.get("candidates", [])[:40]:
            lines.append(
                f"| `{item['id']}` | {item['kv_type']} | {item['context_per_slot']} × {item['parallel_slots']} | "
                f"{item['batch']}/{item['micro_batch']} | {item['estimated_ngl']} | {fmt(item['estimated'].get('total_mib'), 0)} |"
            )
        lines.extend([
            "",
            "> 理论显存使用 GGUF 存储跨度和 KV 公式估算；运行时重排、CUDA 图和后端缓冲会产生偏差。",
        ])
    else:
        lines.append("尚未生成 llama.cpp 参数计划。")

    lines.extend(["", "## 实测结果", ""])
    if results:
        lines.extend([
            "| Trial | 角色 | 状态 / 验收等级 | Context × Slots | 实测最短 Prompt | 最大重叠 | 样本数 | 峰值 MiB | E2E p95 s | 输出 tok/s |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in results.get("trials", []):
            cfg = row.get("configuration", {})
            summary = row.get("summary", {})
            lines.append(
                f"| `{row['trial_id']}` | {row.get('role') or 'legacy'} | {row['status'] if row['status'] == 'success' else row.get('failure_class')} / {validation_grade(row)} | "
                f"{cfg.get('context_per_slot')} × {cfg.get('parallel_slots')} | "
                f"{observed_prompt_min(row) or '—'} | {row.get('validation', {}).get('maximum_observed_request_overlap') or '—'} | "
                f"{summary.get('latency_sample_count') or measurement_sample_count(row)} | {fmt(row.get('peak_vram_mib'), 0)} | "
                f"{fmt(reportable_p95(row), 3)} | "
                f"{fmt(summary.get('output_token_throughput'))} |"
            )
        lines.extend(["", "> p95 仅在至少 20 个成功样本时显示；TTFT 是单流探针，不冒充并发 TTFT。"])
        telemetry_rows = [row for row in results.get("trials", []) if row.get("telemetry_summary")]
        if telemetry_rows:
            lines.extend([
                "",
                "### 负载期资源证据",
                "",
                "| Trial | GPU 峰值利用率 | PCIe 最高观测 | cgroup RAM 峰值 MiB | 进程 RSS 峰值 MiB | 功耗峰值 W |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for row in telemetry_rows:
                telemetry = row["telemetry_summary"]
                lines.append(
                    f"| `{row['trial_id']}` | {fmt(telemetry.get('peak_gpu_util_percent'), 0)}% | "
                    f"Gen {fmt(telemetry.get('max_observed_pcie_gen'), 0)} ×{fmt(telemetry.get('max_observed_pcie_width'), 0)} | "
                    f"{fmt(telemetry.get('peak_cgroup_memory_mib'), 0)} | {fmt(telemetry.get('peak_process_rss_mib'), 0)} | "
                    f"{fmt(telemetry.get('peak_power_w'))} |"
                )
            lines.extend([
                "",
                "> 空闲状态的 PCIe Gen1 可能由省电降速造成；只有负载期仍未升频并结合传输/利用率证据，才能判断 PCIe 瓶颈。",
            ])
        native_rows = [row for row in results.get("trials", []) if row.get("native_memory")]
        if native_rows:
            lines.extend([
                "",
                "### vLLM 原生显存证据",
                "",
                "| Trial | 模型权重 GiB | 权重+非 Torch GiB | 激活峰值 GiB | CUDA Graph GiB | KV GiB / Tokens | 原生 KV 上限 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            for row in native_rows:
                native = row["native_memory"]
                lines.append(
                    f"| `{row['trial_id']}` | {fmt(native.get('model_load_gib'))} | {fmt(native.get('weights_and_non_torch_gib'))} | "
                    f"{fmt(native.get('activation_peak_gib'))} | {fmt(native.get('cuda_graph_gib'))} | "
                    f"{fmt(native.get('kv_cache_gib'))} / {native.get('kv_cache_tokens') or '—'} | {fmt(native.get('max_concurrency'))}× |"
                )
    else:
        lines.append("当前为 Plan-only 报告，尚未执行 GPU 试跑。")

    lines.extend(["", "## Pareto 配置", ""])
    if pareto:
        lines.append("以下容量已验证配置在实测并发上下文、输出吞吐和峰值显存上不被其他配置同时支配：")
        for row in pareto:
            lines.append(
                f"- `{row['trial_id']}`：实测并发上下文 {verified_capacity(row)} tokens，"
                f"输出吞吐 {fmt(row.get('summary', {}).get('output_token_throughput'))} token/s，"
                f"峰值 {fmt(row.get('peak_vram_mib'), 0)} MiB。"
            )
    else:
        lines.append("没有足够的成功实测点。")
    lines.extend([
        "",
        "> 注意：本报告的容量/性能 Pareto 不代表模型语义质量；未提供评测集时不做质量结论。",
        "",
        "## 失败与回退证据",
        "",
    ])
    failures = [row for row in (results or {}).get("trials", []) if row.get("status") != "success"]
    if failures:
        for row in failures:
            local_log = row.get("local_log_path")
            log_display = f"[本地日志]({local_log})" if local_log else f"`{row.get('log_path')}`"
            lines.append(f"- `{row['trial_id']}`：{row.get('failure_class')}；日志 {log_display}。")
    else:
        lines.append("无已记录失败，或尚未执行试跑。")
    for blocker in (results or {}).get("verification_blockers", []):
        lines.append(f"- 验证阻塞：`{blocker}`。")
    for blocker in (results or {}).get("search_blockers", []):
        lines.append(f"- 搜索停止原因：`{blocker}`。")

    summary_json = {
        "generated_at": utc_now(),
        "recommended_trial_id": recommended.get("trial_id") if recommended else None,
        "recommended_command": recommended.get("command_shell") if recommended else None,
        "fallback_trial_id": fallback.get("trial_id") if fallback else None,
        "fallback_command": fallback.get("command_shell") if fallback else None,
        "pareto_trial_ids": [row["trial_id"] for row in pareto],
        "validation_grades": {row["trial_id"]: validation_grade(row) for row in rows},
        "recommendation_verified": (results or {}).get("recommendation_verified"),
        "fallback_verified": (results or {}).get("fallback_verified"),
    }
    return "\n".join(lines) + "\n", summary_json


def html_report(markdown: str) -> str:
    # Keep the HTML dependency-free and preserve Markdown as a readable preformatted report.
    escaped = html.escape(markdown)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>大模型小显存探测报告</title>
<style>
:root {{ color-scheme: light; --ink:#172033; --muted:#5c667a; --paper:#fbfaf7; --card:#fff; --line:#dde2ea; --accent:#2856d8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:linear-gradient(145deg,#eef3ff,#fbfaf7 38%); color:var(--ink); font:15px/1.68 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
main {{ width:min(1180px,calc(100% - 32px)); margin:32px auto; background:rgba(255,255,255,.94); border:1px solid var(--line); border-radius:18px; box-shadow:0 24px 70px rgba(35,53,88,.12); overflow:hidden; }}
header {{ padding:28px 34px; border-bottom:1px solid var(--line); background:linear-gradient(90deg,#172033,#29406f); color:#fff; }}
header h1 {{ margin:0; font:700 24px/1.2 system-ui,sans-serif; }}
header p {{ margin:8px 0 0; color:#cdd8f4; }}
pre {{ margin:0; padding:32px 34px 48px; white-space:pre-wrap; overflow-wrap:anywhere; tab-size:2; }}
@media(max-width:700px) {{ main {{ width:100%; margin:0; border-radius:0; }} header,pre {{ padding-left:20px; padding-right:20px; }} }}
</style>
</head>
<body><main><header><h1>大模型小显存探测报告</h1><p>硬件 → 模型 → 后端 → 原生规划 → 校准 → 搜索 → 验证</p></header><pre>{escaped}</pre></main></body>
</html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description="渲染小显存实验 Markdown 与 HTML 报告")
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--backend-decision")
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--plan")
    parser.add_argument("--discovery")
    parser.add_argument("--results")
    parser.add_argument("--native-planning")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hardware = load_json(args.hardware)
    decision = load_json(args.backend_decision) if args.backend_decision and Path(args.backend_decision).exists() else None
    models = [load_json(path) for path in args.model]
    plan = load_json(args.plan) if args.plan and Path(args.plan).exists() else None
    results = load_json(args.results) if args.results and Path(args.results).exists() else None
    if results:
        for row in results.get("trials", []):
            name = Path(str(row.get("log_path") or "")).name
            local_log = output / "logs" / name
            if name and local_log.exists():
                row["local_log_path"] = f"logs/{name}"
    discovery = load_json(args.discovery) if args.discovery and Path(args.discovery).exists() else None
    native_planning = load_json(args.native_planning) if args.native_planning and Path(args.native_planning).exists() else None
    markdown, summary = markdown_report(hardware, decision, models, plan, results, discovery, native_planning)
    (output / "report.md").write_text(markdown, encoding="utf-8")
    (output / "report.html").write_text(html_report(markdown), encoding="utf-8")
    dump_json(output / "summary.json", summary)
    print(output / "report.md")
    print(output / "report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
