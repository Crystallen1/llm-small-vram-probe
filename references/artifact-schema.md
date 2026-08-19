# 产物结构

所有机器可读产物均为 UTF-8 JSON，使用 `schema_version: 1`。字段名保持英文，便于脚本和其他工具消费；用户可见说明使用中文。

## `hardware.json`

- `captured_at`、`hostname`、`platform`
- `cpu`：可见/逻辑核数、cgroup 配额、型号、CPU 绑定范围、NUMA 信息与指令集证据
- `memory`：主机可见内存和 cgroup 限制/使用量
- `gpus[]`：型号、UUID、VRAM、基线占用、驱动/CUDA、Compute Capability、PCIe 链路、NUMA
- `toolkit`：`nvcc` 和 CUDA 路径
- `backends`：llama.cpp/vLLM 可执行文件、版本及从帮助文本探测出的能力；`vllm_candidates[]` 保存有界发现的虚拟环境、同环境 Python、CUDA 架构和选择分数

## `backend-decision.json`

- `sources[]`：模型格式、本地大小、配置和量化事实
- `runtime`：llama.cpp/vLLM 可行性、PyTorch CUDA 状态与编译架构
- `decisions[]`：推荐后端、置信度、计算出的最低 VRAM、原因、阻塞项和备选

## `model-*.json`

- `path`、`size_bytes`，以及按需计算的 `sha256`
- `architecture`、`name`、`file_type`、`alignment`
- `block_count`、`embedding_length`、`head_count`、`kv_head_count`、`head_dimension`、`context_length`
- `tensor_count`、`tensor_type_counts`、`tensor_type_bytes`
- `layer_bytes[]`：按 Block 索引汇总的存储字节近似
- `non_layer_bytes`、`metadata`

GGUF 张量字节根据 Tensor Offset 推导，包含对齐间隙，适合做预算，但不保证运行时重排后的实际分配。

## `discovery.json`

- `scanned_roots`：只包含受限的已知模型目录
- `gguf[]`：完整 `.gguf` 候选及大小
- `huggingface[]`：同时具有 `config.json` 和本地权重的目录
- `limits`、`errors`

## `plan.json`

- `assumptions`：运行时开销、安全余量、KV 公式和未知事实
- `models[]`：模型专属候选
- `candidates[]`：模型、量化、KV 类型、总/每槽上下文、槽位、Batch、µBatch、估算 `ngl`、显存和启动参数
- `search_budget`

## `native-planning.json`（存在时）

- `llama_cpp`：是否支持 `--fit`、`fit_target_mib`、最小上下文、原生建议参数与内存分解
- `vllm`：`collect-env` 路径/摘要、显式 KV 预算能力、启动后 KV 容量与最大并发
- `cross_check`：原生规划与独立估算差异

## `results.json`

- `trials[]`：不可变试验记录，包括命令、运行时 PATH、时间、状态/失败类型、日志、峰值 VRAM/RAM、请求计时、TTFT、吞吐和稳定性
- `trials[].validation`：请求等级、验收等级、配置上下文/槽位、目标与实测 Prompt Token、填充率及并发成功数
- `trials[].role`：`native_fit`、`search`、`cold_retest` 或 `fallback`
- `trials[].measurements[]`：包含相对负载窗口的请求开始/结束时间；`validation.maximum_observed_request_overlap` 给出最大同时在途成功请求数
- `trials[].telemetry_summary`：负载期 GPU 利用率/功耗/温度/时钟、PCIe 链路、cgroup RAM 与服务进程 RSS 峰值；空闲 PCIe 代际不得单独用作瓶颈结论
- `trials[].native_memory`：从 vLLM 启动日志解析的权重、激活、CUDA Graph、KV 容量与最大并发证据
- `trials[].summary.percentile_eligibility`：p50/p95/p99 的样本量资格；不满足时对应分位数字段为 `null`
- `recommended_trial_id`、`cold_retest_trial_id`、`fallback_trial_id` 及对应验证布尔值
- `final_gpu_released`、`final_gpu_used_mib`、`verification_blockers`：收尾资源释放证据
- `stopped_after_success`、`budget_exhausted`：区分目标达成与预算耗尽；`stopped_by_budget` 仅为兼容字段，值与 `budget_exhausted` 一致
- `successful[]`、`failed[]`
- `calibration`：估算值、实测峰值、绝对/比例偏差和应用到后续候选的修正量
- `recommendation`：选中的试验与回退试验/命令
- `pareto[]`：不被支配的已验证试验

## 报告目录

```text
report-root/
├── raw/
│   ├── hardware.json
│   ├── discovery.json
│   ├── backend-decision.json
│   ├── model-*.json
│   ├── plan.json
│   ├── native-planning.json
│   └── results.json
├── logs/
├── report.md
├── report.html
└── summary.json
```
