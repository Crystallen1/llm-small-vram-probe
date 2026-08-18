# 一手实现调研与采纳决策

本文件记录 Skill 工作流的来源。它不是照搬某个项目，而是说明哪些机制值得采纳、哪些风险需要补上。

## llama.cpp：原生 Fit 优先，实测校准兜底

- [`llama-fit-params` 官方说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/fit-params/README.md)：新版 llama.cpp 能按运行时可用显存调整上下文、GPU 层和 Tensor Override，并打印模型、上下文、计算及未归因显存分解。
- [`llama-server` 参数文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)：`--fit` 默认开启，`--fit-target` 默认保留 1024 MiB，`--fit-ctx` 控制可缩小到的最小上下文；`-ngl` 接受精确值、`auto` 或 `all`；MoE 还有 `--cpu-moe`/`--n-cpu-moe`。

采纳：新版运行时先使用原生 Fit 产生第一候选，旧版或 Fit 失准时才直接二分 GPU 层。仍保留独立 GGUF/KV 估算与实际加载校准，因为原生 Fit 是规划器，不是最终性能和稳定性证明。

## GPUStack / GGUF Parser：格式分流与资源声明

- [GPUStack FAQ](https://github.com/gpustack/gpustack/wiki/FAQ)：按模型格式把 GGUF 交给 llama 系后端、Safetensors 交给 vLLM；调度前计算资源声明，并强调上下文与并发共同影响显存。
- [gguf-parser-go](https://github.com/gpustack/gguf-parser-go)：直接解析 GGUF，估算零层、全层、指定层卸载、上下文、多 GPU和理论 TPS。

采纳：先做格式/能力兼容性分流，再做模型专属资源估算；解析真实 Tensor，而不是从文件名猜量化。改进：报告同时保存静态估算、原生规划和实测值，不把调度器的资源声明当成实际驻留证据。

## Ollama：预留余量与运行后复核

- [Ollama 调度器源码](https://github.com/ollama/ollama/blob/main/server/sched.go)：加载前估算 VRAM，根据上下文和 Batch 计算额外开销，并使用保守的可用显存阈值。
- [混合多 GPU/MoE 实际驻留偏差案例](https://github.com/ollama/ollama/issues/14351)：规划日志可能显示张量分到 GPU，但实际溢出到 Pinned Host RAM，导致 PCIe 开销和性能下降。

采纳：保留显存安全余量，已有负载时默认中止。增加 `placement_mismatch` 风险判断：必须用实际 VRAM/RAM、加载日志和运行利用率复核张量驻留。

## vLLM：环境指纹、显式 KV 预算与标准并发压测

- [vLLM CLI 官方文档](https://docs.vllm.ai/en/latest/cli/index.html)：提供 `vllm collect-env`、`vllm bench latency/serve/throughput`，并支持用 `vllm chat --stats` 输出 TTFT/吞吐。
- [vLLM 配置 API](https://docs.vllm.ai/en/latest/api/vllm/config/)：`gpu_memory_utilization` 决定可用于执行器的显存比例；`kv_cache_memory_bytes` 可显式覆盖 KV 预算；运行时会给出 KV 容量和最大并发估计。
- [vLLM Bench Serve 指标](https://docs.vllm.ai/en/latest/api/vllm/benchmarks/serve/)：在线压测覆盖请求/Token 吞吐、TTFT、TPOT、ITL、E2E 与百分位。

采纳：先保存 `collect-env`，显式记录显存/KV 参数，优先使用官方 `bench serve`；报告 p50/p95/p99、吞吐和失败率，而不是只给平均 Decode TPS。CPU 权重卸载与 KV Offload 分开记录，不能混为一谈。

## Hugging Face Accelerate：设备映射候选，不等同于服务引擎

- [`infer_auto_device_map`](https://huggingface.co/docs/accelerate/package_reference/big_modeling)：可根据每个 GPU/CPU/磁盘的 `max_memory` 生成设备映射，并为回载最大 CPU 层预留空间。

采纳：HF 权重需要跨 GPU/CPU/磁盘时，可把 Accelerate 设备映射列为实验方案。限制：它解决“放得下”的布局问题，不自动提供 vLLM 的连续批处理、Paged KV 和高并发服务能力，因此不作为默认服务后端。

## KTransformers：MoE 的专用异构分支

- [KTransformers 官方仓库](https://github.com/kvcache-ai/ktransformers)：针对大规模 MoE 做 CPU/GPU 异构推理，支持把热专家放 GPU、冷专家放 CPU，并利用 NUMA/AMX/AVX 优化。
- [KTransformers AMX 文档](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/AMX.md)：硬件收益强依赖 CPU 代际、AMX/AVX 指令集、内存系统和优化规则。

采纳：对超大 MoE 输出 KTransformers 实验候选，并探测 CPU 指令集、NUMA 与 RAM。限制：不因“显存小”就自动安装或执行；必须先确认模型支持矩阵和当前硬件路径，Dense 模型仍走 llama.cpp/vLLM 主流程。

## 质量验证

- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)：支持 vLLM/OpenAI 兼容 API，也支持 llama.cpp 相关路径，可用固定任务集比较不同量化方案。

采纳：默认只报告量化精度代理；用户要求比较 Q3/Q4 质量时，增加固定评测集或 lm-eval 分支，保存任务、版本、Few-shot 配置和原始结果后，才把质量纳入 Pareto。

## 最终形成的九阶段流程

1. SSH/安全/成本边界；
2. 硬件、驱动、运行时和模型证据；
3. 后端候选集与阻塞项；
4. 原生规划 + 独立静态估算；
5. 单次加载、实际驻留复核与误差校准；
6. 分阶段搜索与单调 OOM 回退；
7. 延迟基线 + 并发/吞吐压测；
8. 冷启动复验 + 稳定性测试；
9. 可选质量评测、Pareto、推荐与回退命令。
