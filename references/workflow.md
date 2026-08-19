# 工作流与停止条件

## 两种模式

### Plan：只读规划

除创建明确指定的实验目录和小型 JSON/脚本外，Plan 模式不改变服务器状态：

1. 验证 SSH、远程 Python 和可用磁盘；
2. 探测硬件、GPU 空闲度、PCIe/NUMA 与后端能力；
3. 解析 GGUF 或本地 Hugging Face 模型；
4. 基于运行时证据输出 llama.cpp、vLLM、实验性异构候选或阻塞状态；
5. 计算权重、KV、运行时缓冲、并发增量和安全余量；
6. 生成有序候选矩阵和草稿报告。

Plan 模式不得启动推理服务、安装软件、下载模型或停止进程。`vllm collect-env`、`--help`、`--version` 与读取模型元数据属于只读探测；`llama-fit-params` 可能初始化 GPU，因此默认留到 Run 的原生预检阶段。

### Run：有界真实试跑

显式调用 Skill 并要求“运行/自动完成/执行实验”即构成有界 Run 授权；明确说只读或仅规划时使用 Plan。Run 默认：

- 只绑定回环地址；
- 同时只加载一个模型；
- 最多 12 次试验；
- 单次启动超时 180 秒；
- 短 Warmup；容量验证按目标槽位发送接近目标上下文的并发请求；
- 搜索阶段生成 Token 不超过 64；
- 基线显存占用超过 512 MiB 时中止，除非允许共享。

## 后端决策不是固定显存阈值

按下面顺序形成候选集：

1. **格式与架构**：GGUF 对 llama.cpp 最自然；Safetensors/HF 对 vLLM 最自然。vLLM 虽可能支持部分 GGUF，但不应把实验性格式支持当默认生产路径。
2. **GPU 与运行时兼容性**：确认 Compute Capability、驱动、CUDA Runtime、PyTorch Wheel 架构（例如 `sm_86`、`sm_120`）和量化内核。
3. **模型专属资源门槛**：计算 `权重 + KV(总上下文) + 计算/图缓冲 + 并发增量 + 安全余量`，不能只用参数量或模型文件大小。
4. **执行目标**：分层 CPU/GPU 卸载优先 llama.cpp；GPU 可驻留且目标是高吞吐/连续批处理时优先 vLLM。
5. **模型类型**：Dense 模型按层驻留；MoE 需要单独考虑共享层、路由器、专家权重、激活专家数以及 CPU 的内存带宽/指令集。超大 MoE 可输出 KTransformers 候选，但必须单独验证其模型支持矩阵和硬件要求。

如果两个后端都可行，按用户目标推荐一个，并保留另一个作为备选；证据不足时输出 `conditional` 或 `blocked`。

## 三层规划证据

### 1. 独立静态估算

- GGUF 使用实际张量跨度，而非仅靠文件名中的 Q3/Q4。
- KV Cache 由层数、KV Heads、Head Dimension、K/V 精度、总上下文和槽位计算。
- 添加计算缓冲、CUDA Graph/后端缓冲和安全余量。
- `-c` 是所有槽位共享的总 KV 上下文。若 `P` 个槽位各需 `T` Token，则规划 `-c T*P`，报告 `n_ctx_per_seq=T`。

### 2. 后端原生规划

- 新版 llama.cpp：先用 `llama-fit-params` 或 `-ngl auto --fit on --fit-target 1024` 得到第一候选；记录被调整的上下文、GPU 层、MoE Tensor Override 和内存分解。
- vLLM：保存 `vllm collect-env`；显式记录 `gpu_memory_utilization`，若版本支持则优先用固定 `kv_cache_memory_bytes` 复现实验；从启动日志/metrics 保存 `kv_cache_size_tokens` 与 `kv_cache_max_concurrency`。
- HF Accelerate 的 `infer_auto_device_map` 只作为 HF 权重跨 GPU/CPU/磁盘布局的候选规划，不等价于高吞吐服务后端。

### 3. 实际加载校准

- 记录加载前基线、加载稳定后的常驻显存和运行过程峰值。
- 解析 llama.cpp 的 model/context/compute/unaccounted 内存分解或 vLLM 的权重/KV 缓存日志。
- 计算 `误差 MiB = 实测峰值 - 静态估算` 和误差比例；后续候选至少增加该修正量。
- 估算日志不能证明张量真的驻留在 GPU。Pinned RAM 异常上升、VRAM 明显低于声称分配或 Decode GPU 利用率低时，标记为“可能溢出主存/受 PCIe 限制”。

## 搜索形状

不要做无差别笛卡尔积，按四个阶段搜索：

1. **驻留边界**：固定最小上下文、1 槽、低 KV 精度和保守 Batch，寻找最大安全 GPU 驻留。
2. **上下文/KV**：固定驻留方案，搜索 Q4/Q8/F16 KV 和 2K/4K/8K 每槽上下文。
3. **Prefill 调优**：搜索 Batch/µBatch，关注峰值显存与 Prompt TPS。
4. **并发容量**：增加槽位或 `max-num-seqs`，关注 p95 TTFT、请求吞吐、失败率与 KV 余量。

新版 llama.cpp 原生 `--fit` 可用时先验证其建议；只在建议失败、偏差过大或需要找边界时二分 `-ngl`。失败后遵循单调回退：

- OOM/分配失败：先增加安全余量或减少 GPU 层，再缩短上下文/降低 Batch；
- 启动超时：保存日志，区分“仍在加载”和“卡死”；最多一次延长超时，不无限等待；
- 不支持：停止该分支，不通过降显存反复重试；
- 达到试验/时间预算：剩余候选标记为 `planned`，不能记为失败。

## 压测与稳定性

### 三级验收语义

- `load_verified`：服务通过健康检查，并成功完成短请求；不能据此宣称配置的最大上下文或并发容量可用。
- `capacity_verified`：每个请求的实测 Prompt Token 达到目标上下文填充率（默认 85%，允许 5% 计数误差），并至少有与配置槽位相同数量的请求同时成功。
- `performance_sampled`：先满足容量验收，再按固定工作负载采集足够样本；p50 至少 2 个、p95 至少 20 个、p99 至少 100 个成功样本。

配置了 `max_model_len=8192` 与 `max_num_seqs=2`，但只发送两个 276 Token 请求时，只能得到 `load_verified`，不能称作“8K×2 已验证”。

### 延迟基线

- 并发 1，固定输入和输出 Token；至少一次 Warmup，正式请求建议不少于 5 次。
- 记录 TTFT、TPOT 或 Decode TPS、端到端延迟；不满足统计门槛的 p95/p99 留空。
- 内置流式 TTFT 是单流探针；不能冒充并发 TTFT。按 SSE 内容事件估计的 Decode 速度必须标记为近似，不参与最终推荐排序。

### 并发与吞吐

- 分别测试目标并发 1/2/4…，保持工作负载一致。
- 记录请求吞吐、输入/输出/总 Token 吞吐、失败率、队列时间、p95 TTFT 和 p95 TPOT。
- vLLM 安装了 bench 依赖时优先运行 `vllm bench serve` 并保存原始 JSON；否则使用内置 API 压测器。

### 稳定性

- 推荐点冷启动复验一次，再进行可配置的短时 Soak Test。
- 检查服务存活、OOM、NVIDIA Xid、温度、功耗、VRAM/RAM 峰值。
- 推荐命令和保守回退命令都必须至少成功冷启动一次。
- 默认容量搜索为冷启动复验和回退点预留两次试验预算。主候选成功后先等待 GPU 回到基线，再自动复验同一命令；保守回退降低上下文、并发和 `gpu-memory-utilization`。任一步因预算或 GPU 未释放而跳过时，不得把主命令标记为最终推荐。
- 并发容量必须记录客户端请求区间和最大同时在途请求数；仅有“成功请求数量”不能证明并发。若需要证明引擎内部同时调度，还应采集服务端 running-request 指标。

## 失败分类

- `oom`：CUDA/主存分配失败或显存不足。
- `unsupported`：未知参数、不支持的 KV 类型/架构/量化内核。
- `timeout`：在启动预算内未通过健康检查。
- `busy_gpu`：已有负载超过阈值。
- `port_busy`：专用端口已占用。
- `runtime_error`：其他进程退出或运行错误。
- `dependency_missing`：运行时环境中缺少 `ninja`、Python 模块或动态库。该错误对相同运行时通常是分支不变量，应停止同分支后续显存候选。
- `workload_invalid`：Token 校准失败、构造的 Prompt 超出目标上下文或压测负载本身无效。该错误与 GPU 层数无关，必须停止当前压测分支，禁止通过降低 `ngl` 重试。
- `request_rejected`：服务端以 HTTP 4xx 拒绝请求，但尚不足以归为更具体的负载错误。保存状态码和响应体，停止相同请求的资源回退。
- `placement_mismatch`：规划声称的驻留与实测 VRAM/RAM/日志证据不一致。

每个失败都保留日志尾部和完整启动命令。

只有 `oom` 等已证明随资源压力单调变化的错误才能降低 GPU 层数。`dependency_missing`、`unsupported`、`workload_invalid` 和重复的 HTTP 4xx 是分支不变量，不得消耗剩余试验预算。

## 报告解释

- 报告必须使用具体验收等级，禁止用含糊的 `verified` 混合加载、容量和性能结论。
- `stopped_after_success` 表示达到目标后主动停止；`budget_exhausted` 才表示试验/时间预算不足。两者不得混用。
- 推荐排序优先使用实测并发上下文容量、目标并发、输出吞吐和显存余量；同一模型不同启动参数不能用固定“质量代理”制造伪 Pareto。
- TTFT 来自流式响应的第一个非空内容事件；Prefill/Decode 优先使用服务端计时，同时保留原始响应。
- 完成全部正式请求、服务未退出且无 OOM 才算稳定；短试跑只能称为“短时稳定”。
- 没有评测集时，Pareto 中的“质量”只能是量化精度代理。若要比较 Q3/Q4 的真实质量，使用固定样本集或 lm-evaluation-harness，并将评测版本和原始结果纳入报告。
