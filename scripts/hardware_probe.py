#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import socket
import subprocess
import sys
from pathlib import Path

from lab_common import (
    SCHEMA_VERSION,
    dump_json,
    first_executable,
    parse_int,
    read_text,
    run,
    utc_now,
)


def parse_meminfo() -> dict[str, int]:
    result: dict[str, int] = {}
    text = read_text("/proc/meminfo", "") or ""
    for line in text.splitlines():
        match = re.match(r"([^:]+):\s+(\d+)\s+kB", line)
        if match:
            result[match.group(1)] = int(match.group(2)) * 1024
    return result


def cgroup_value(paths: list[str]) -> str | None:
    for path in paths:
        value = read_text(path)
        if value is not None:
            return value
    return None


def parse_cpu() -> dict:
    cpuinfo = read_text("/proc/cpuinfo", "") or ""
    model = None
    flags: list[str] = []
    for line in cpuinfo.splitlines():
        if line.lower().startswith("model name"):
            model = line.split(":", 1)[1].strip()
        if line.lower().startswith("flags") and not flags:
            flags = line.split(":", 1)[1].strip().split()
    status = read_text("/proc/self/status", "") or ""
    allowed = None
    for line in status.splitlines():
        if line.startswith("Cpus_allowed_list"):
            allowed = line.split(":", 1)[1].strip()
            break
    cpu_max = cgroup_value(["/sys/fs/cgroup/cpu.max"])
    quota_cpus = None
    if cpu_max and cpu_max != "max":
        parts = cpu_max.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota_cpus = float(parts[0]) / float(parts[1])
            except (ValueError, ZeroDivisionError):
                pass
    lscpu = run(["lscpu", "-J"], timeout=10) if first_executable(["lscpu"]) else None
    return {
        "model": model,
        "os_cpu_count": os.cpu_count(),
        "affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "allowed_list": allowed,
        "cgroup_cpu_max": cpu_max,
        "cgroup_quota_cpus": quota_cpus,
        "flags": flags,
        "heterogeneous_cpu_capabilities": {
            "avx2": "avx2" in flags,
            "avx512": any(flag.startswith("avx512") for flag in flags),
            "avx_vnni": "avx_vnni" in flags or "avx512_vnni" in flags,
            "amx_int8": "amx_int8" in flags,
            "amx_bf16": "amx_bf16" in flags,
            "amx_tile": "amx_tile" in flags,
        },
        "lscpu_json": lscpu.stdout.strip() if lscpu and lscpu.returncode == 0 else None,
    }


def parse_memory() -> dict:
    meminfo = parse_meminfo()
    limit_raw = cgroup_value(
        [
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ]
    )
    usage_raw = cgroup_value(
        [
            "/sys/fs/cgroup/memory.current",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ]
    )
    limit = None if not limit_raw or limit_raw == "max" else parse_int(limit_raw)
    usage = parse_int(usage_raw)
    return {
        "host_visible_total_bytes": meminfo.get("MemTotal"),
        "host_visible_available_bytes": meminfo.get("MemAvailable"),
        "cgroup_limit_bytes": limit,
        "cgroup_usage_bytes": usage,
        "effective_limit_bytes": min(
            [x for x in [limit, meminfo.get("MemTotal")] if x is not None],
            default=None,
        ),
    }


def query_nvidia() -> tuple[list[dict], dict]:
    smi = first_executable(["nvidia-smi", "/usr/bin/nvidia-smi"])
    if not smi:
        return [], {"available": False, "error": "nvidia-smi not found"}

    banner = run([smi], timeout=20)
    cuda_version = None
    match = re.search(r"CUDA Version:\s*([0-9.]+)", banner.stdout + banner.stderr)
    if match:
        cuda_version = match.group(1)

    fields = [
        "index",
        "name",
        "uuid",
        "memory.total",
        "memory.used",
        "driver_version",
        "compute_cap",
        "pci.bus_id",
        "pcie.link.gen.current",
        "pcie.link.width.current",
        "pcie.link.gen.max",
        "pcie.link.width.max",
    ]
    query = run(
        [smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        timeout=20,
    )
    if query.returncode != 0:
        fields = ["index", "name", "uuid", "memory.total", "memory.used", "driver_version", "pci.bus_id"]
        query = run(
            [smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            timeout=20,
        )

    gpus: list[dict] = []
    if query.returncode == 0:
        for line in query.stdout.splitlines():
            values = [part.strip() for part in line.split(",")]
            row = dict(zip(fields, values))
            bus_id = row.get("pci.bus_id")
            numa = None
            if bus_id:
                normalized = bus_id.lower()
                if len(normalized.split(":")) == 2:
                    normalized = "0000:" + normalized
                numa = parse_int(read_text(f"/sys/bus/pci/devices/{normalized}/numa_node"))
            gpus.append(
                {
                    "index": parse_int(row.get("index")),
                    "name": row.get("name"),
                    "uuid": row.get("uuid"),
                    "vram_total_mib": parse_int(row.get("memory.total")),
                    "vram_used_mib": parse_int(row.get("memory.used")),
                    "driver_version": row.get("driver_version"),
                    "cuda_driver_max": cuda_version,
                    "compute_capability": row.get("compute_cap"),
                    "pci_bus_id": bus_id,
                    "pcie_gen_current": parse_int(row.get("pcie.link.gen.current")),
                    "pcie_width_current": parse_int(row.get("pcie.link.width.current")),
                    "pcie_gen_max": parse_int(row.get("pcie.link.gen.max")),
                    "pcie_width_max": parse_int(row.get("pcie.link.width.max")),
                    "numa_node": numa,
                }
            )
    return gpus, {
        "available": query.returncode == 0,
        "path": smi,
        "returncode": query.returncode,
        "error": query.stderr.strip() or None,
        "topology": run([smi, "topo", "-m"], timeout=20).stdout.strip(),
    }


def runtime_env(executable: str | None) -> dict[str, str]:
    env = os.environ.copy()
    if executable:
        env["PATH"] = str(Path(executable).resolve().parent) + os.pathsep + env.get("PATH", "")
    return env


def discover_vllm_candidates(explicit: str | None) -> list[str]:
    patterns = [
        "/root/autodl-tmp/venvs/*/bin/vllm",
        "/root/.venvs/*/bin/vllm",
        "/root/miniconda3/envs/*/bin/vllm",
        "/opt/conda/envs/*/bin/vllm",
        "/opt/venvs/*/bin/vllm",
        "/workspace/venvs/*/bin/vllm",
    ]
    raw = [explicit, first_executable(["vllm"])]
    for pattern in patterns:
        raw.extend(sorted(glob.glob(pattern)))
    found: list[str] = []
    for item in raw:
        if not item or not os.access(item, os.X_OK):
            continue
        resolved = os.path.realpath(item)
        if resolved not in found:
            found.append(resolved)
    return found[:12]


def sibling_python(vllm: str) -> str | None:
    for name in ("python", "python3"):
        candidate = str(Path(vllm).resolve().with_name(name))
        if os.access(candidate, os.X_OK):
            return candidate
    return None


def executable_info(path: str | None, kind: str, env: dict[str, str] | None = None) -> dict:
    if not path:
        return {"available": False}
    if kind == "llama-server":
        try:
            version = run([path, "--version"], timeout=20)
            help_result = run([path, "--help"], timeout=20)
        except subprocess.TimeoutExpired:
            return {"available": True, "path": path, "error": "capability probe timed out"}
        help_text = help_result.stdout + help_result.stderr
        return {
            "available": True,
            "path": path,
            "version": (version.stdout + version.stderr).strip(),
            "capabilities": {
                "gpu_layers": "--gpu-layers" in help_text or "--n-gpu-layers" in help_text,
                "kv_quantization": "--cache-type-k" in help_text and "--cache-type-v" in help_text,
                "parallel": "--parallel" in help_text,
                "flash_attention": "--flash-attn" in help_text,
                "jinja": "--jinja" in help_text,
                "native_fit": "--fit" in help_text and "--fit-target" in help_text,
                "fit_min_context": "--fit-ctx" in help_text,
                "cpu_moe": "--cpu-moe" in help_text,
                "tensor_override": "--override-tensor" in help_text,
                "automatic_gpu_layers": bool(re.search(r"gpu-layers.*auto", help_text, re.IGNORECASE)),
            },
        }
    if kind == "llama-fit-params":
        try:
            version = run([path, "--version"], timeout=20)
            help_result = run([path, "--help"], timeout=20)
        except subprocess.TimeoutExpired:
            return {"available": True, "path": path, "error": "能力探测超时"}
        help_text = help_result.stdout + help_result.stderr
        return {
            "available": True,
            "path": path,
            "version": (version.stdout + version.stderr).strip(),
            "capabilities": {
                "native_fit": "--fit" in help_text or "--fit-target" in help_text,
                "fit_target": "--fit-target" in help_text,
                "fit_min_context": "--fit-ctx" in help_text,
            },
        }
    if kind == "vllm":
        try:
            version = run([path, "--version"], timeout=30, env=env)
            root_help = run([path, "--help"], timeout=30, env=env)
            serve_help = run([path, "serve", "--help=all"], timeout=60, env=env)
        except subprocess.TimeoutExpired:
            return {"available": True, "path": path, "error": "能力探测超时"}
        root_text = root_help.stdout + root_help.stderr
        serve_text = serve_help.stdout + serve_help.stderr
        collect_env = None
        if "collect-env" in root_text:
            try:
                env_result = run([path, "collect-env"], timeout=120, env=env)
                collect_env = {
                    "returncode": env_result.returncode,
                    "output": (env_result.stdout + env_result.stderr)[-30000:],
                }
            except subprocess.TimeoutExpired:
                collect_env = {"error": "vllm collect-env 超时"}
        return {
            "available": True,
            "path": path,
            "version": (version.stdout + version.stderr).strip(),
            "capabilities": {
                "collect_env": "collect-env" in root_text,
                "bench_serve": "bench" in root_text,
                "kv_cache_memory_bytes": "--kv-cache-memory-bytes" in serve_text,
                "kv_offloading": "--kv-offloading" in serve_text or "--kv-offloading-size" in serve_text,
                "cpu_weight_offload": "--cpu-offload-gb" in serve_text,
                "max_num_seqs": "--max-num-seqs" in serve_text,
                "max_num_batched_tokens": "--max-num-batched-tokens" in serve_text,
            },
            "collect_env": collect_env,
        }
    try:
        version = run([path, "--version"], timeout=30)
    except subprocess.TimeoutExpired:
        return {"available": True, "path": path, "error": "version probe timed out"}
    return {
        "available": True,
        "path": path,
        "version": (version.stdout + version.stderr).strip(),
    }


def python_runtime_probe(python_path: str, env: dict[str, str] | None = None) -> dict:
    code = r'''
import importlib
import json
import shutil

out = {"python": None, "torch": None, "vllm": None, "packages": {}, "tools": {}}
try:
    import sys
    out["python"] = sys.executable
except Exception:
    pass
try:
    import torch
    out["torch"] = {
        "version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "architectures": torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else [],
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }
except Exception as exc:
    out["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
try:
    import vllm
    out["vllm"] = {"version": getattr(vllm, "__version__", "unknown"), "path": vllm.__file__}
except Exception as exc:
    out["vllm"] = {"error": f"{type(exc).__name__}: {exc}"}
for package, module in [
    ("flashinfer", "flashinfer"),
    ("cutlass_dsl", "cutlass"),
    ("transformers", "transformers"),
    ("ninja", "ninja"),
]:
    try:
        loaded = importlib.import_module(module)
        out["packages"][package] = getattr(loaded, "__version__", "present")
    except Exception as exc:
        out["packages"][package] = None
for tool in ("ninja", "nvcc"):
    out["tools"][tool] = shutil.which(tool)
print(json.dumps(out))
'''
    try:
        result = run([python_path, "-c", code], timeout=60, env=env)
    except subprocess.TimeoutExpired:
        return {"python": python_path, "error": "Python runtime probe timed out"}
    if result.returncode != 0:
        return {"python": python_path, "error": result.stderr.strip() or result.stdout.strip()}
    try:
        return json.loads(result.stdout)
    except Exception as exc:
        return {"python": python_path, "error": f"invalid probe JSON: {exc}", "raw": result.stdout[-2000:]}


def main() -> int:
    parser = argparse.ArgumentParser(description="探测远程硬件与大模型推理后端")
    parser.add_argument("--output", required=True, help="输出 JSON 路径")
    parser.add_argument("--llama-server", help="llama-server 可执行文件")
    parser.add_argument("--llama-fit-params", help="llama-fit-params 可执行文件")
    parser.add_argument("--llama-bench", help="llama-bench 可执行文件")
    parser.add_argument("--vllm", help="vLLM 可执行文件")
    parser.add_argument("--vllm-python", help="用于探测 PyTorch/vLLM 的 Python；默认从 vllm 同目录推导")
    args = parser.parse_args()

    llama_server = first_executable(
        [
            args.llama_server,
            "llama-server",
            "/root/autodl-tmp/src/llama.cpp/build/bin/llama-server",
            "/usr/local/bin/llama-server",
        ]
    )
    llama_bench = first_executable(
        [
            args.llama_bench,
            "llama-bench",
            "/root/autodl-tmp/src/llama.cpp/build/bin/llama-bench",
            "/usr/local/bin/llama-bench",
        ]
    )
    llama_fit_params = first_executable(
        [
            args.llama_fit_params,
            "llama-fit-params",
            str(Path(llama_server).with_name("llama-fit-params")) if llama_server else None,
            "/root/autodl-tmp/src/llama.cpp/build/bin/llama-fit-params",
            "/usr/local/bin/llama-fit-params",
        ]
    )
    vllm_candidates = discover_vllm_candidates(args.vllm)
    candidate_probes = []
    for candidate in vllm_candidates:
        candidate_env = runtime_env(candidate)
        candidate_python = args.vllm_python or sibling_python(candidate) or sys.executable
        runtime = python_runtime_probe(candidate_python, candidate_env)
        torch = runtime.get("torch") or {}
        vllm_import = runtime.get("vllm") or {}
        score = sum([
            4 if not vllm_import.get("error") else 0,
            3 if torch.get("cuda_available") else 0,
            2 if torch.get("device_capability") else 0,
            1 if Path(candidate).parent == Path(candidate_python).parent else 0,
        ])
        candidate_probes.append({
            "path": candidate,
            "python": candidate_python,
            "score": score,
            "runtime": runtime,
        })
    selected_probe = max(candidate_probes, key=lambda row: row["score"], default=None)
    vllm = selected_probe["path"] if selected_probe else None
    vllm_python = selected_probe["python"] if selected_probe else (args.vllm_python or sys.executable)
    vllm_env = runtime_env(vllm)
    gpus, nvidia = query_nvidia()
    nvcc = first_executable(["nvcc", "/usr/local/cuda/bin/nvcc"])
    nvcc_result = run([nvcc, "--version"], timeout=20) if nvcc else None

    data = {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "hostname": socket.gethostname(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "cpu": parse_cpu(),
        "memory": parse_memory(),
        "gpus": gpus,
        "nvidia": nvidia,
        "toolkit": {
            "nvcc_path": nvcc,
            "nvcc_version": (nvcc_result.stdout + nvcc_result.stderr).strip() if nvcc_result else None,
            "cuda_symlink": os.path.realpath("/usr/local/cuda") if Path("/usr/local/cuda").exists() else None,
        },
        "backends": {
            "llama_server": executable_info(llama_server, "llama-server"),
            "llama_fit_params": executable_info(llama_fit_params, "llama-fit-params"),
            "llama_bench": executable_info(llama_bench, "llama-bench"),
            "vllm": executable_info(vllm, "vllm", vllm_env),
            "vllm_candidates": candidate_probes,
            "python_runtime": selected_probe["runtime"] if selected_probe else python_runtime_probe(vllm_python, vllm_env),
        },
    }
    dump_json(args.output, data)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
