---
name: llm-small-vram-probe
description: 通过 SSH 探测远程 GPU 服务器、解析 GGUF 或 Hugging Face 模型，按模型格式、显卡能力、运行时兼容性和显存预算选择 llama.cpp 或 vLLM，并可执行带 OOM 回退的小显存部署搜索，最终生成结构化 Markdown/HTML 报告。适用于量化、GPU 层卸载、KV Cache、上下文、Batch 和并发实验；不用于训练或自动安装驱动。
---

# 大模型小显存探测器

从一个 SSH 目标出发，建立“环境证据 → 模型结构 → 后端决策 → 原生规划 → 实测校准 → 参数搜索 → 并发与稳定性验证 → 推荐命令”的可复现实验链。理论估算只用于缩小搜索范围，真实启动、资源驻留和压测结果才是验收依据。

## 输入

收集或自动推断：

- SSH 目标或 SSH Config 别名。支持 OpenSSH 可用的认证方式；优先使用密钥或 SSH Agent。
- 已知时提供一个或多个远程 GGUF 文件或 Hugging Face 模型目录。未提供时，只在常见模型目录中进行有界发现；未经明确授权，不扫描整个根文件系统，也不下载模型。
- 可选的 `llama-server`、`llama-fit-params`、`llama-bench`、`vllm` 路径。
- 远程实验目录、总时长/试验次数、每用户上下文、并发目标，以及是否授权真实启动和压测。

用户显式调用本 Skill，并使用“运行、自动完成、执行搜索、跑实验、完成部署”等动作词时，默认执行有界 `run`；只有用户明确说“仅规划/只读/不要启动”，或只是询问能力而未要求执行时，才使用 `plan`。`run` 授权不代表授权安装软件、下载模型、修改驱动、停止无关服务或把无认证 API 暴露到公网。

## 安全边界

- 保留 OpenSSH 主机密钥校验，不添加绕过校验的选项。
- 临时服务只绑定 `127.0.0.1`，并使用专用端口。
- GPU 已明显被占用时中止试跑，除非用户明确允许共享。
- 只结束本工具创建的进程组，禁止使用宽泛的 `pkill`、`killall` 或按名称杀进程。
- 使用显式远程工作目录；默认不把大文件写入 `/`、用户主目录或云同步盘。
- 限制启动超时、试验次数、生成 Token 和总运行时间。OOM、启动失败或超时后单调降低资源压力，禁止无限重试。
- 没有运行评测集或裁判模型时，不得宣称“模型质量已实测”；量化精度只能标记为质量代理。

## 工作流

1. **预检与候选后端生成**
   - 先完整阅读 [references/workflow.md](references/workflow.md)；需要理解设计依据时阅读 [references/research-notes.md](references/research-notes.md)。
   - 用 `scripts/remote_orchestrator.py plan` 完成硬件、CUDA/PyTorch 架构、PCIe/NUMA、后端版本、模型格式和模型结构探测。
   - 自动发现系统 PATH 与常见虚拟环境中的 vLLM；把 vLLM 可执行文件、同环境 Python、依赖工具 PATH、PyTorch CUDA 与 GPU 架构作为一个不可拆分的运行时进行验证。
   - 用户可见的 GPU 型号、VRAM、RAM 和版本必须直接引用 `hardware.json` 的探测值；不要按显卡商品名、租赁页面或先验印象推断容量。
   - 不使用统一显存阈值。按 `权重驻留 + KV Cache + 运行时/计算缓冲 + 并发增量 + 安全余量` 计算任务门槛，同时检查模型架构、量化内核、GPU Compute Capability 和 PyTorch Wheel 的编译架构。
   - 原生 GGUF 且需要分层 CPU/GPU 卸载时优先考虑 llama.cpp；受支持的 Hugging Face 权重能够满足执行预算、目标偏向高吞吐/多并发时优先考虑 vLLM；超大 MoE 且 CPU 指令集、RAM/NUMA 合适时，将 KTransformers 标记为“需单独验证的实验候选”，不静默安装或自动执行。
   - 输出主推荐、备选和阻塞原因，而不是强行二选一。

2. **原生规划与交叉估算**
   - llama.cpp 新版本优先使用 `llama-fit-params` 或 `--fit` 给出第一组候选，并保留其模型、上下文、计算和未归因显存分解；旧版本才由独立估算器直接给出 `-ngl` 起点。
   - vLLM 先保存 `vllm collect-env`，再用显式 `--gpu-memory-utilization` 或受支持时的 `--kv-cache-memory-bytes` 启动；保存启动日志中的 KV 容量与最大并发估计。
   - 原生规划器与独立估算器相互校验。任何“理论可放入”的结论都必须通过一次受控加载确认。

3. **受控加载与校准**
   - `run` 模式只在已授权时执行。
   - 首次成功加载后记录实际峰值 VRAM、RAM、模型/上下文/计算缓冲分解和真实张量驻留证据；计算“实测 − 估算”的偏差，将修正量用于后续候选。
   - llama.cpp CPU 线程数默认取可见 CPU、Affinity 与 cgroup CPU 配额的最小值；不得只按宿主机逻辑核数启动线程。
   - 不只相信日志中的“已分配层数”。若出现 GPU 显存偏低、Pinned RAM 异常或 GPU 利用率很低，报告潜在的主存溢出/PCIe 瓶颈。
   - 空闲 PCIe 链路可能因省电降速；只有负载期链路和资源遥测支持时才能归因为 PCIe 瓶颈。

4. **分阶段参数搜索**
   - 按“权重驻留/卸载 → 单槽上下文与 KV 精度 → Batch/µBatch → 并发槽位”的顺序搜索，每次只改变一类变量。
   - llama.cpp 原生 `--fit` 可用时以其建议为起点；仅在原生规划不可用、明显不准或需要验证边界时二分最大 `-ngl`。
   - OOM、启动超时或服务崩溃后自动降低配置；不把未运行的候选标记为失败。

5. **性能、并发与稳定性验证**
   - 使用三级验收：`load_verified` 只证明服务和短请求可用；`capacity_verified` 必须用接近目标上下文的真实 Token，并以目标槽位并发成功；`performance_sampled` 还必须满足正式样本量要求。
   - 先测并发 1 的延迟基线，再测目标并发和吞吐；固定输入/输出长度，区分 Warmup 与正式请求。
   - 至少记录 TTFT、TPOT/Decode、端到端延迟、请求吞吐、输出 Token 吞吐、失败率和峰值 VRAM/RAM；p95 至少 20 个成功样本，p99 至少 100 个成功样本，否则字段留空，不外推。
   - vLLM 的 `vllm bench serve` 可用时优先保存其原始结果；否则使用内置 OpenAI API 压测器。
   - 推荐配置至少重新冷启动一次，并执行短时稳定性测试。记录 OOM、Xid、进程退出、温度和功耗异常。
   - 容量模式在预算允许时由执行器自动完成“最大候选 → 推荐点冷启动复验 → 更低上下文/并发及显存利用率的保守回退验证”；三类试验写入同一结果集，不依赖 Agent 手工拼接。

6. **报告与验收**
   - 输出原始 JSON、日志、Markdown 和独立 HTML。
   - 明确区分“估算、原生规划、加载成功、容量验证、性能采样、稳定性通过”。配置参数中的 8K×2 不等于实际验证了 8K×2。
   - 报告硬件/模型/运行时版本、所有假设和失败点、估算误差、Pareto 配置、推荐命令、保守回退命令及未解决风险。
   - 推荐命令和回退命令必须经过真实冷启动验证；解释或扩展产物时使用 [references/artifact-schema.md](references/artifact-schema.md)。

## 组件

- `scripts/hardware_probe.py`：硬件、CUDA、PCIe、NUMA、cgroup 和后端能力清单。
- `scripts/model_discovery.py`：有界发现完整 GGUF 与本地 Hugging Face 权重目录。
- `scripts/model_inspector.py`：直接解析 GGUF 元数据和张量，得到架构、层数、量化类型、KV Heads、Head Dimension 与分层存储字节。
- `scripts/backend_advisor.py`：依据模型格式、运行时兼容性和模型专属显存门槛选择 llama.cpp/vLLM，并给出实验性异构候选。
- `scripts/native_planner.py`：汇总 llama.cpp 原生 Fit、vLLM 环境/KV 能力与独立估算，生成 Run 阶段的第一步建议。
- `scripts/config_search.py`：独立显存预算、搜索空间和有序候选生成。
- `scripts/benchmark_runner.py`：llama.cpp 自有进程生命周期、原生适配/二分边界、OOM 回退、API 测量与原始结果。
- `scripts/vllm_runner.py`：vLLM 上下文、并发、Batch、KV 精度和显式 CPU Offload 试验。
- `scripts/render_report.py`：生成 Markdown/HTML、估算误差、Pareto 点和推荐/回退命令。
- `scripts/remote_orchestrator.py`：通过 SSH 暂存脚本、执行、取回结果并在本地渲染报告。

优先复用这些脚本，不重新手写一串远程 Shell 命令。只有目标环境出现已证实的不兼容时，才检查或修改辅助脚本。

修改 Skill 后，必须运行 `scripts/self_test.py` 和 Skill Creator 的 `quick_validate.py`。离线自测不能被当作真实 GPU 验证。
