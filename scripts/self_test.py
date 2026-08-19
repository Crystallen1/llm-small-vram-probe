#!/usr/bin/env python3
from __future__ import annotations

import json
import copy
import struct
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from benchmark_runner import (
    _token_count,
    build_prompt,
    classify_failure,
    effective_thread_count,
    failure_allows_gpu_fallback,
    failure_stops_branch,
    parse_llama_offload,
    summarize_measurements,
    validate_capacity,
    validation_satisfies,
)
from render_report import choose_recommendation, hf_model_rows, verified_capacity
from vllm_runner import make_fallback_candidate, parse_native_memory


HERE = Path(__file__).resolve().parent


def write_string(handle, value: str) -> None:
    raw = value.encode("utf-8")
    handle.write(struct.pack("<Q", len(raw)))
    handle.write(raw)


def synthetic_gguf(path: Path) -> None:
    metadata = [
        ("general.architecture", 8, "qwen35"),
        ("general.name", 8, "Synthetic 4L"),
        ("general.file_type", 4, 15),
        ("general.alignment", 4, 32),
        ("qwen35.block_count", 4, 4),
        ("qwen35.embedding_length", 4, 128),
        ("qwen35.attention.head_count", 4, 8),
        ("qwen35.attention.head_count_kv", 4, 2),
        ("qwen35.context_length", 4, 4096),
    ]
    tensors = [(f"blk.{index}.attn.weight", [128, 128], 12, index * 128) for index in range(4)]
    tensors.append(("output.weight", [128, 128], 12, 4 * 128))
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), len(metadata)))
        for key, value_type, value in metadata:
            write_string(handle, key)
            handle.write(struct.pack("<I", value_type))
            if value_type == 8:
                write_string(handle, value)
            else:
                handle.write(struct.pack("<I", value))
        for name, dims, tensor_type, offset in tensors:
            write_string(handle, name)
            handle.write(struct.pack("<I", len(dims)))
            for dim in dims:
                handle.write(struct.pack("<Q", dim))
            handle.write(struct.pack("<IQ", tensor_type, offset))
        while handle.tell() % 32:
            handle.write(b"\0")
        handle.write(b"X" * (5 * 128))


def call(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True, stdout=subprocess.DEVNULL)


class TokenHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path in ("/v1/chat/completions/input_tokens", "/apply-template"):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if self.path == "/tokenize" and "content" in payload:
            count = max(1, len(payload["content"].encode("utf-8")) // 12)
            body = json.dumps({"tokens": list(range(count))}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = b'{"tokens":[]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args) -> None:
        return


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="small-vram-skill-") as temp:
        root = Path(temp)
        model_path = root / "test-Q4_K_M.gguf"
        synthetic_gguf(model_path)
        hardware = {
            "schema_version": 1,
            "hostname": "synthetic",
            "cpu": {
                "affinity_count": 20,
                "heterogeneous_cpu_capabilities": {"avx2": True, "avx512": False, "amx_tile": False},
            },
            "memory": {"effective_limit_bytes": 32 * 1024**3},
            "gpus": [{
                "name": "RTX 3080 Ti",
                "vram_total_mib": 12288,
                "vram_used_mib": 1,
                "compute_capability": "8.6",
                "driver_version": "595",
                "cuda_driver_max": "13.2",
            }],
            "backends": {
                "llama_server": {
                    "available": True,
                    "path": "/tmp/llama-server",
                    "capabilities": {"native_fit": True},
                },
                "llama_fit_params": {"available": True, "path": "/tmp/llama-fit-params"},
                "vllm": {
                    "available": True,
                    "path": "/tmp/vllm",
                    "capabilities": {"collect_env": True, "kv_cache_memory_bytes": True},
                },
                "python_runtime": {
                    "torch": {
                        "cuda_available": True,
                        "device_capability": [8, 6],
                        "architectures": ["sm_80", "sm_86", "sm_90"],
                    },
                    "vllm": {"version": "0.27.1"},
                    "packages": {},
                },
            },
        }
        (root / "hardware.json").write_text(json.dumps(hardware), encoding="utf-8")
        call(str(HERE / "model_inspector.py"), "--model", str(model_path), "--output", str(root / "model.json"))
        call(
            str(HERE / "backend_advisor.py"),
            "--hardware", str(root / "hardware.json"),
            "--gguf-model", str(root / "model.json"),
            "--output", str(root / "backend-decision.json"),
        )
        call(
            str(HERE / "config_search.py"),
            "--hardware", str(root / "hardware.json"),
            "--model", str(root / "model.json"),
            "--contexts", "2048,4096",
            "--parallel", "1,2",
            "--kv-types", "q4_0,q8_0",
            "--batch-pairs", "512:128",
            "--output", str(root / "plan.json"),
        )
        call(
            str(HERE / "native_planner.py"),
            "--hardware", str(root / "hardware.json"),
            "--backend-decision", str(root / "backend-decision.json"),
            "--plan", str(root / "plan.json"),
            "--output", str(root / "native-planning.json"),
        )
        call(
            str(HERE / "render_report.py"),
            "--hardware", str(root / "hardware.json"),
            "--backend-decision", str(root / "backend-decision.json"),
            "--model", str(root / "model.json"),
            "--plan", str(root / "plan.json"),
            "--native-planning", str(root / "native-planning.json"),
            "--output-dir", str(root / "report"),
        )
        model = json.loads((root / "model.json").read_text(encoding="utf-8"))
        decision = json.loads((root / "backend-decision.json").read_text(encoding="utf-8"))
        plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        native = json.loads((root / "native-planning.json").read_text(encoding="utf-8"))
        assert model["block_count"] == 4
        assert model["kv_head_count"] == 2
        assert model["head_dimension"] == 16
        assert decision["decisions"][0]["recommended_backend"] == "llama_cpp"
        assert len(plan["candidates"]) == 8
        assert native["llama_cpp"]["next_action"] == "run_native_fit_then_verify"
        assert "--fit-target" in native["llama_cpp"]["proposed_fit_command"]
        assert effective_thread_count(hardware) == 20
        assert effective_thread_count({"cpu": {"affinity_count": 80, "cgroup_quota_cpus": 20}}) == 20
        assert _token_count({"tokens": []}) is None
        token_server = ThreadingHTTPServer(("127.0.0.1", 0), TokenHandler)
        token_thread = threading.Thread(target=token_server.serve_forever, daemon=True)
        token_thread.start()
        try:
            built_messages, built_tokens = build_prompt(
                f"http://127.0.0.1:{token_server.server_port}", "synthetic", 200
            )
            assert built_messages[0]["content"]
            assert 190 <= built_tokens <= 200
        finally:
            token_server.shutdown()
            token_server.server_close()
            token_thread.join(timeout=2)
        assert classify_failure(
            "request (270705 tokens) exceeds the available context size (2048 tokens)", False, 0
        ) == "workload_invalid"
        assert classify_failure(
            "", False, 0,
            measurements=[{"error": "HTTP 400", "error_class": "request_rejected"}],
        ) == "request_rejected"
        assert failure_stops_branch("workload_invalid")
        assert failure_stops_branch("dependency_missing")
        assert not failure_allows_gpu_fallback("runtime_error")
        assert failure_allows_gpu_fallback("oom")
        assert parse_llama_offload("load_tensors: offloaded 61/65 layers to GPU") == {
            "offloaded_layers": 61,
            "total_layers": 65,
        }
        summary = summarize_measurements(
            [
                {"wall_s": 1.0, "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "timings": None, "error": None},
                {"wall_s": 2.0, "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "timings": None, "error": None},
            ],
            {"ttft_s": 0.1, "approx_decode_tps": 5.0},
            2.0,
        )
        assert summary["request_throughput_rps"] == 1.0
        assert summary["output_token_throughput"] == 5.0
        assert summary["e2e_s_p50"] == 1.5
        assert summary["e2e_s_p95"] is None
        assert summary["percentile_eligibility"]["p95"] is False
        enough = summarize_measurements(
            [
                {"wall_s": float(index), "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "timings": None, "error": None}
                for index in range(1, 21)
            ],
            None,
            20.0,
        )
        assert enough["e2e_s_p95"] is not None
        assert enough["percentile_eligibility"]["p95"] is True
        capacity = validate_capacity(
            [
                {"usage": {"prompt_tokens": 3500}, "start_offset_s": 0.0, "end_offset_s": 2.0, "error": None},
                {"usage": {"prompt_tokens": 3490}, "start_offset_s": 0.01, "end_offset_s": 1.9, "error": None},
            ],
            level="capacity",
            configured_context=4096,
            configured_slots=2,
            target_prompt_tokens=3481,
            required_fill_ratio=0.85,
        )
        assert capacity["grade"] == "capacity_verified"
        assert capacity["maximum_observed_request_overlap"] == 2
        assert validation_satisfies(capacity, "capacity")
        load = validate_capacity(
            [{"usage": {"prompt_tokens": 12}, "start_offset_s": 0.0, "end_offset_s": 0.5, "error": None}],
            level="load",
            configured_context=2048,
            configured_slots=1,
            target_prompt_tokens=12,
            required_fill_ratio=0.85,
        )
        assert load["grade"] == "load_verified"
        synthetic_trial = {
            "validation": capacity,
            "configuration": {"parallel_slots": 2},
            "summary": {"output_token_throughput": 10.0},
            "peak_vram_mib": 10000,
        }
        assert verified_capacity(synthetic_trial) == 6980
        assert choose_recommendation([synthetic_trial], 12288)[0] is synthetic_trial
        native_memory = parse_native_memory(
            "model weights took 21.34 GiB\n"
            "Available KV cache memory: 4.41 GiB\n"
            "GPU KV cache size: 83,740 tokens\n"
            "Maximum concurrency for 8,192 tokens per request: 10.22x\n"
            "CUDA graph pool memory: 0.81 GiB (actual), 0.79 GiB (estimated)\n"
            "Actual usage is 21.76 GiB for consumed memory (weights + non-torch), "
            "2.68 GiB for peak activation, and 0.81 GiB for CUDAGraph memory. "
            "Replace gpu_memory_utilization config with `--kv-cache-memory=3700319990` "
            "(3.45 GiB) to fit into requested memory, or `--kv-cache-memory=5863063040` "
            "(5.46 GiB) to fully utilize gpu memory."
        )
        assert native_memory["weights_and_non_torch_gib"] == 21.76
        assert native_memory["activation_peak_gib"] == 2.68
        assert native_memory["kv_cache_gib"] == 4.41
        assert native_memory["kv_cache_fit_requested_bytes"] == 3700319990
        assert native_memory["suggested_kv_cache_memory"] == "5863063040"
        fallback_candidate = make_fallback_candidate(
            {
                "context_per_slot": 8192,
                "parallel_slots": 2,
                "kv_type": "auto",
                "gpu_memory_utilization": 0.92,
                "cpu_offload_gb": 0,
            },
            [2048, 4096, 8192],
        )
        assert fallback_candidate["context_per_slot"] == 4096
        assert fallback_candidate["parallel_slots"] == 1
        assert fallback_candidate["gpu_memory_utilization"] == 0.9

        hf_model = root / "hf-moe"
        hf_model.mkdir()
        (hf_model / "config.json").write_text(
            json.dumps({"model_type": "synthetic_moe", "num_local_experts": 8}),
            encoding="utf-8",
        )
        (hf_model / "model.safetensors").write_bytes(b"0" * 1024)
        blackwell = copy.deepcopy(hardware)
        blackwell["gpus"][0].update({
            "name": "RTX 5090",
            "vram_total_mib": 32607,
            "compute_capability": "12.0",
        })
        blackwell["backends"]["python_runtime"]["torch"].update({
            "device_capability": [12, 0],
            "architectures": ["sm_90", "sm_100", "sm_120"],
        })
        (root / "hardware-blackwell.json").write_text(json.dumps(blackwell), encoding="utf-8")
        call(
            str(HERE / "backend_advisor.py"),
            "--hardware", str(root / "hardware-blackwell.json"),
            "--hf-model", str(hf_model),
            "--output", str(root / "backend-blackwell.json"),
        )
        blackwell_decision = json.loads((root / "backend-blackwell.json").read_text(encoding="utf-8"))["decisions"][0]
        assert blackwell_decision["recommended_backend"] == "vllm"
        assert any(item["backend"] == "ktransformers" for item in blackwell_decision["alternatives"])
        hf_rows = hf_model_rows({
            "sources": [{
                "source": str(hf_model),
                "format": "huggingface_local",
                "size_bytes": 1024,
                "config": {
                    "architectures": ["SyntheticForCausalLM"],
                    "num_hidden_layers": 64,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "quantization_config": {"quant_method": "compressed-tensors"},
                },
            }]
        })
        assert hf_rows[0]["architecture"] == "SyntheticForCausalLM"
        assert hf_rows[0]["block_count"] == 64
        assert hf_rows[0]["quant_label"] == "compressed-tensors"

        incompatible = copy.deepcopy(blackwell)
        incompatible["backends"]["python_runtime"]["torch"]["architectures"] = ["sm_90"]
        (root / "hardware-incompatible.json").write_text(json.dumps(incompatible), encoding="utf-8")
        call(
            str(HERE / "backend_advisor.py"),
            "--hardware", str(root / "hardware-incompatible.json"),
            "--hf-model", str(hf_model),
            "--output", str(root / "backend-incompatible.json"),
        )
        incompatible_decision = json.loads((root / "backend-incompatible.json").read_text(encoding="utf-8"))["decisions"][0]
        assert incompatible_decision["recommended_backend"] != "vllm"
        assert any("sm_120" in blocker for blocker in incompatible_decision["blockers"])
        assert (root / "report" / "report.md").exists()
        assert (root / "report" / "report.html").exists()
    print("SELF_TEST=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
