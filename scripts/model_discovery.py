#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from lab_common import SCHEMA_VERSION, dump_json, utc_now


DEFAULT_ROOTS = [
    "/root/autodl-tmp/models",
    "/root/models",
    "/models",
    "/workspace/models",
    "/home/featurize/data",
    "/home/featurize/work/models",
]


def discover(roots: list[str], max_depth: int, max_models: int) -> dict:
    gguf = []
    hf_dirs = []
    scanned = []
    errors = []
    seen_hf = set()
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.is_dir():
            continue
        scanned.append(str(root.resolve()))
        root_depth = len(root.resolve().parts)
        try:
            for current, dirs, files in os.walk(root):
                current_path = Path(current)
                depth = len(current_path.resolve().parts) - root_depth
                dirs[:] = [
                    name for name in dirs
                    if not name.startswith(".") and name not in {"cache", "__pycache__", "node_modules"}
                ]
                if depth >= max_depth:
                    dirs[:] = []
                for name in files:
                    lowered = name.lower()
                    if lowered.endswith((".partial", ".incomplete", ".curl-partial", ".tmp")):
                        continue
                    item = current_path / name
                    if lowered.endswith(".gguf"):
                        try:
                            size = item.stat().st_size
                        except OSError:
                            continue
                        if size >= 1024 * 1024:
                            gguf.append({"path": str(item.resolve()), "size_bytes": size})
                    if name == "config.json" and str(current_path) not in seen_hf:
                        weight_files = list(current_path.glob("*.safetensors")) + list(current_path.glob("*.bin"))
                        if weight_files:
                            size = sum(path.stat().st_size for path in weight_files if path.is_file())
                            hf_dirs.append({
                                "path": str(current_path.resolve()),
                                "size_bytes": size,
                                "weight_files": len(weight_files),
                            })
                            seen_hf.add(str(current_path))
                if len(gguf) + len(hf_dirs) >= max_models * 4:
                    break
        except OSError as exc:
            errors.append({"root": str(root), "error": f"{type(exc).__name__}: {exc}"})
    gguf.sort(key=lambda row: row["size_bytes"], reverse=True)
    hf_dirs.sort(key=lambda row: row["size_bytes"], reverse=True)
    return {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "scanned_roots": scanned,
        "gguf": gguf[:max_models],
        "huggingface": hf_dirs[:max_models],
        "errors": errors,
        "limits": {"max_depth": max_depth, "max_models_per_format": max_models},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="有界发现本地 GGUF 与 Hugging Face 模型权重")
    parser.add_argument("--root", action="append", default=[])
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-models", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    roots = args.root or DEFAULT_ROOTS
    result = discover(roots, args.max_depth, args.max_models)
    dump_json(args.output, result)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
