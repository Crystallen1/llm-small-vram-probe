#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
STAGED_SCRIPTS = [
    "lab_common.py",
    "hardware_probe.py",
    "model_discovery.py",
    "model_inspector.py",
    "backend_advisor.py",
    "native_planner.py",
    "config_search.py",
    "benchmark_runner.py",
    "vllm_runner.py",
]


def validate_remote_dir(path: str) -> None:
    if not path.startswith("/") or any(char.isspace() for char in path):
        raise SystemExit("--remote-workdir 必须是不含空白字符的绝对路径")
    if path in ("/", "/root", "/home"):
        raise SystemExit("拒绝使用范围过大的远程工作目录")


class SSH:
    def __init__(self, target: str, port: int | None, identity: str | None, options: list[str]):
        self.target = target
        self.common = []
        if port:
            self.common.extend(["-p", str(port)])
        if identity:
            self.common.extend(["-i", os.path.expanduser(identity)])
        for option in options:
            self.common.extend(["-o", option])

    def run(self, argv: list[str], check: bool = True) -> subprocess.CompletedProcess:
        command = ["ssh"] + self.common + [self.target, shlex.join(argv)]
        return subprocess.run(command, check=check)

    def capture(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        command = ["ssh"] + self.common + [self.target, shlex.join(argv)]
        return subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def scp_to(self, sources: list[str], remote_dir: str) -> None:
        common = []
        index = 0
        while index < len(self.common):
            flag = self.common[index]
            value = self.common[index + 1]
            common.extend(["-P" if flag == "-p" else flag, value])
            index += 2
        subprocess.run(["scp"] + common + sources + [f"{self.target}:{remote_dir}/"], check=True)

    def scp_from(self, remote_path: str, local_dir: str, recursive: bool = False) -> None:
        common = []
        index = 0
        while index < len(self.common):
            flag = self.common[index]
            value = self.common[index + 1]
            common.extend(["-P" if flag == "-p" else flag, value])
            index += 2
        args = ["scp"] + common
        if recursive:
            args.append("-r")
        args.extend([f"{self.target}:{remote_path}", local_dir])
        subprocess.run(args, check=True)


def run_local_report(local_root: Path, model_files: list[Path]) -> None:
    raw = local_root / "raw"
    argv = [
        sys.executable,
        str(SCRIPT_DIR / "render_report.py"),
        "--hardware", str(raw / "hardware.json"),
        "--backend-decision", str(raw / "backend-decision.json"),
        "--output-dir", str(local_root),
    ]
    for model in model_files:
        argv.extend(["--model", str(model)])
    if (raw / "plan.json").exists():
        argv.extend(["--plan", str(raw / "plan.json")])
    if (raw / "discovery.json").exists():
        argv.extend(["--discovery", str(raw / "discovery.json")])
    if (raw / "results.json").exists():
        argv.extend(["--results", str(raw / "results.json")])
    if (raw / "native-planning.json").exists():
        argv.extend(["--native-planning", str(raw / "native-planning.json")])
    subprocess.run(argv, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="通过 OpenSSH 编排大模型小显存探测实验")
    parser.add_argument("mode", nargs="?", default="run", choices=["plan", "run"], help="默认 run；plan 仅做只读规划")
    parser.add_argument("--ssh", required=True, help="OpenSSH 目标或 SSH Config 别名")
    parser.add_argument("--ssh-port", type=int, help="SSH 端口")
    parser.add_argument("--identity", help="SSH 私钥路径")
    parser.add_argument("--ssh-option", action="append", default=[], help="额外 OpenSSH -o 选项；可重复")
    parser.add_argument("--gguf-model", action="append", default=[], help="远程 GGUF 文件；可重复")
    parser.add_argument("--hf-model", action="append", default=[], help="远程 HF 模型目录或仓库 ID；可重复")
    parser.add_argument("--model-root", action="append", default=[], help="有界模型发现根目录；可重复")
    parser.add_argument("--max-discovered-models", type=int, default=4)
    parser.add_argument("--llama-server")
    parser.add_argument("--llama-fit-params")
    parser.add_argument("--llama-bench")
    parser.add_argument("--remote-python", help="远程辅助脚本使用的 Python；默认自动探测")
    parser.add_argument("--vllm-python", help="vLLM 所属 Python；默认由 vLLM 可执行文件推导")
    parser.add_argument("--vllm")
    parser.add_argument("--remote-workdir", default="/tmp/llm-small-vram-lab")
    parser.add_argument("--output", required=True)
    parser.add_argument("--contexts", default="2048,4096,8192")
    parser.add_argument("--parallel", default="1,2")
    parser.add_argument("--kv-types", default="q4_0,q8_0")
    parser.add_argument("--batch-pairs", default="512:128,1024:256")
    parser.add_argument("--vllm-kv-types", default="auto")
    parser.add_argument("--vllm-gpu-memory-utilization", default="0.92")
    parser.add_argument("--vllm-cpu-offload-gb", default="0")
    parser.add_argument("--max-trials", type=int, default=12)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--service-port", type=int, default=18080)
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--validation-level", choices=["load", "capacity", "performance"], default="capacity")
    parser.add_argument("--requests", type=int, default=5)
    parser.add_argument("--capacity-fill-ratio", type=float, default=0.85)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if args.mode == "run" and not args.yes:
        raise SystemExit("run 模式必须显式传入 --yes")
    validate_remote_dir(args.remote_workdir)
    local_root = Path(args.output).expanduser().resolve()
    local_raw = local_root / "raw"
    local_raw.mkdir(parents=True, exist_ok=True)
    ssh = SSH(args.ssh, args.ssh_port, args.identity, args.ssh_option)
    remote_python = args.remote_python
    if remote_python:
        probe = ssh.capture([remote_python, "-c", "import sys; print(sys.executable)"])
        if probe.returncode != 0:
            raise SystemExit(f"指定的远程 Python 不可用：{remote_python}\n{probe.stderr.strip()}")
    else:
        probe = ssh.capture([
            "sh", "-lc",
            "command -v python3 || command -v python || "
            "for p in /root/miniconda3/bin/python /opt/conda/bin/python /usr/bin/python3; do "
            "[ -x \"$p\" ] && { echo \"$p\"; break; }; done",
        ])
        remote_python = probe.stdout.strip().splitlines()[0] if probe.returncode == 0 and probe.stdout.strip() else None
        if not remote_python:
            raise SystemExit("未找到远程 Python；可通过 --remote-python 显式指定")
    remote_scripts = args.remote_workdir + "/scripts"
    remote_raw = args.remote_workdir + "/raw"
    remote_run = args.remote_workdir + "/run"
    ssh.run(["mkdir", "-p", remote_scripts, remote_raw, remote_run])
    ssh.scp_to([str(SCRIPT_DIR / name) for name in STAGED_SCRIPTS], remote_scripts)

    hardware_cmd = [
        remote_python, remote_scripts + "/hardware_probe.py",
        "--output", remote_raw + "/hardware.json",
    ]
    if args.vllm_python:
        hardware_cmd.extend(["--vllm-python", args.vllm_python])
    if args.llama_server:
        hardware_cmd.extend(["--llama-server", args.llama_server])
    if args.llama_fit_params:
        hardware_cmd.extend(["--llama-fit-params", args.llama_fit_params])
    if args.llama_bench:
        hardware_cmd.extend(["--llama-bench", args.llama_bench])
    if args.vllm:
        hardware_cmd.extend(["--vllm", args.vllm])
    ssh.run(hardware_cmd)

    if not args.gguf_model and not args.hf_model:
        discovery_cmd = [
            remote_python, remote_scripts + "/model_discovery.py",
            "--output", remote_raw + "/discovery.json",
            "--max-models", str(args.max_discovered_models),
        ]
        for root in args.model_root:
            discovery_cmd.extend(["--root", root])
        ssh.run(discovery_cmd)
        ssh.scp_from(remote_raw + "/discovery.json", str(local_raw))
        discovery = json.loads((local_raw / "discovery.json").read_text(encoding="utf-8"))
        args.gguf_model = [row["path"] for row in discovery.get("gguf", [])]
        args.hf_model = [row["path"] for row in discovery.get("huggingface", [])]

    if not args.gguf_model and not args.hf_model:
        ssh.scp_from(remote_raw, str(local_root), recursive=True)
        run_local_report(local_root, [])
        print("未发现本地模型权重，已生成仅包含硬件的报告。", file=sys.stderr)
        print(local_root)
        return 0

    remote_model_jsons = []
    for index, model in enumerate(args.gguf_model, 1):
        target = f"{remote_raw}/model-{index:03d}.json"
        ssh.run([remote_python, remote_scripts + "/model_inspector.py", "--model", model, "--output", target])
        remote_model_jsons.append(target)

    advisor_cmd = [
        remote_python, remote_scripts + "/backend_advisor.py",
        "--hardware", remote_raw + "/hardware.json",
        "--context", args.contexts.split(",")[0],
        "--parallel", args.parallel.split(",")[0],
        "--output", remote_raw + "/backend-decision.json",
    ]
    for model_json in remote_model_jsons:
        advisor_cmd.extend(["--gguf-model", model_json])
    for model in args.hf_model:
        advisor_cmd.extend(["--hf-model", model])
    ssh.run(advisor_cmd)

    if remote_model_jsons:
        plan_cmd = [
            remote_python, remote_scripts + "/config_search.py",
            "--hardware", remote_raw + "/hardware.json",
            "--output", remote_raw + "/plan.json",
            "--contexts", args.contexts,
            "--parallel", args.parallel,
            "--kv-types", args.kv_types,
            "--batch-pairs", args.batch_pairs,
            "--max-trials", str(args.max_trials),
        ]
        for model_json in remote_model_jsons:
            plan_cmd.extend(["--model", model_json])
        ssh.run(plan_cmd)

    native_cmd = [
        remote_python, remote_scripts + "/native_planner.py",
        "--hardware", remote_raw + "/hardware.json",
        "--backend-decision", remote_raw + "/backend-decision.json",
        "--output", remote_raw + "/native-planning.json",
    ]
    if remote_model_jsons:
        native_cmd.extend(["--plan", remote_raw + "/plan.json"])
    ssh.run(native_cmd)

    ssh.scp_from(remote_raw, str(local_root), recursive=True)
    local_models = sorted(local_raw.glob("model-*.json"))

    if args.mode == "run":
        hardware = json.loads((local_raw / "hardware.json").read_text(encoding="utf-8"))
        decisions = json.loads((local_raw / "backend-decision.json").read_text(encoding="utf-8"))
        llama_decisions = [
            row for row in decisions.get("decisions", [])
            if row.get("recommended_backend") in ("llama_cpp", "llama_cpp_after_gguf")
        ]
        vllm_decisions = [row for row in decisions.get("decisions", []) if row.get("recommended_backend") == "vllm"]
        if llama_decisions and (local_raw / "plan.json").exists():
            server = args.llama_server or hardware.get("backends", {}).get("llama_server", {}).get("path")
            if not server:
                raise SystemExit("后端决策选择了 llama.cpp，但未找到 llama-server")
            run_cmd = [
                remote_python, remote_scripts + "/benchmark_runner.py",
                "--plan", remote_raw + "/plan.json",
                "--hardware", remote_raw + "/hardware.json",
                "--server", server,
                "--output", remote_run,
                "--execute", "--yes",
                "--max-trials", str(args.max_trials),
                "--max-seconds", str(args.max_seconds),
                "--port", str(args.service_port),
                "--validation-level", args.validation_level,
                "--requests", str(args.requests),
                "--capacity-fill-ratio", str(args.capacity_fill_ratio),
            ]
            llama_caps = hardware.get("backends", {}).get("llama_server", {}).get("capabilities", {})
            if llama_caps.get("native_fit"):
                run_cmd.extend(["--native-fit", "--fit-target-mib", "1024"])
            if args.allow_busy_gpu:
                run_cmd.append("--allow-busy-gpu")
            ssh.run(run_cmd, check=False)
            ssh.scp_from(remote_run + "/results.json", str(local_raw))
            local_logs = local_root / "logs"
            local_logs.mkdir(exist_ok=True)
            ssh.scp_from(remote_run + "/logs", str(local_root), recursive=True)
        if vllm_decisions and not llama_decisions:
            vllm_executable = args.vllm or hardware.get("backends", {}).get("vllm", {}).get("path")
            if not vllm_executable:
                raise SystemExit("后端决策选择了 vLLM，但未找到 vllm 可执行文件")
            source = vllm_decisions[0]["source"]
            run_cmd = [
                remote_python, remote_scripts + "/vllm_runner.py",
                "--vllm", vllm_executable,
                "--model", source,
                "--output", remote_run,
                "--contexts", args.contexts,
                "--parallel", args.parallel,
                "--kv-types", args.vllm_kv_types,
                "--gpu-memory-utilization", args.vllm_gpu_memory_utilization,
                "--cpu-offload-gb", args.vllm_cpu_offload_gb,
                "--execute", "--yes",
                "--max-trials", str(args.max_trials),
                "--max-seconds", str(args.max_seconds),
                "--port", str(args.service_port),
                "--validation-level", args.validation_level,
                "--requests", str(args.requests),
                "--capacity-fill-ratio", str(args.capacity_fill_ratio),
            ]
            if args.allow_busy_gpu:
                run_cmd.append("--allow-busy-gpu")
            ssh.run(run_cmd, check=False)
            ssh.scp_from(remote_run + "/results.json", str(local_raw))
            ssh.scp_from(remote_run + "/logs", str(local_root), recursive=True)

    run_local_report(local_root, local_models)
    print(local_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
