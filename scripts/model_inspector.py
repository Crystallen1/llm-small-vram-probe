#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, BinaryIO

from lab_common import SCHEMA_VERSION, dump_json, utc_now


GGUF_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8",
    33: "Q4_0_8_8", 34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4",
    37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8", 39: "MXFP4",
}

FILE_TYPES = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0", 10: "MOSTLY_Q2_K", 11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L", 14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M", 16: "MOSTLY_Q5_K_S", 17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K", 19: "MOSTLY_IQ2_XXS", 20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_IQ3_XXS", 22: "MOSTLY_IQ1_S", 23: "MOSTLY_IQ4_NL",
    24: "MOSTLY_IQ3_S", 25: "MOSTLY_IQ2_S", 26: "MOSTLY_IQ4_XS",
    27: "MOSTLY_IQ1_M", 28: "MOSTLY_BF16", 39: "MOSTLY_MXFP4",
}

META_SCALARS = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
    7: "?", 10: "Q", 11: "q", 12: "d",
}


class GGUFReader:
    def __init__(self, handle: BinaryIO):
        self.f = handle

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize("<" + fmt)
        raw = self.f.read(size)
        if len(raw) != size:
            raise EOFError("unexpected end of GGUF")
        return struct.unpack("<" + fmt, raw)[0]

    def string(self, capture: bool = True) -> str | None:
        length = self.unpack("Q")
        if length > (1 << 34):
            raise ValueError(f"unreasonable GGUF string length: {length}")
        raw = self.f.read(length)
        if len(raw) != length:
            raise EOFError("truncated GGUF string")
        return raw.decode("utf-8", errors="replace") if capture else None

    def value(self, value_type: int, capture: bool = True) -> Any:
        if value_type in META_SCALARS:
            return self.unpack(META_SCALARS[value_type])
        if value_type == 8:
            return self.string(capture)
        if value_type == 9:
            element_type = self.unpack("I")
            count = self.unpack("Q")
            keep = capture and count <= 256
            values = [] if keep else None
            for _ in range(count):
                item = self.value(element_type, keep)
                if keep:
                    values.append(item)
            return values if keep else {"element_type": element_type, "count": count}
        raise ValueError(f"unsupported GGUF metadata type: {value_type}")


def layer_index(name: str) -> int | None:
    patterns = [
        r"(?:^|\.)blk\.(\d+)\.",
        r"(?:^|\.)block\.(\d+)\.",
        r"(?:^|\.)layers\.(\d+)\.",
    ]
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            return int(match.group(1))
    return None


def quant_label(path: str, file_type: Any) -> str:
    name = Path(path).name.upper()
    match = re.search(r"(?:UD-)?(IQ\d[^.]*|Q\d[^.]*)\.GGUF$", name)
    if match:
        return match.group(1)
    return FILE_TYPES.get(file_type, f"FILE_TYPE_{file_type}")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect(path: str, with_sha256: bool = False) -> dict:
    size = os.path.getsize(path)
    metadata: dict[str, Any] = {}
    tensors: list[dict] = []
    with open(path, "rb") as handle:
        reader = GGUFReader(handle)
        if handle.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = reader.unpack("I")
        tensor_count = reader.unpack("Q")
        metadata_count = reader.unpack("Q")

        for _ in range(metadata_count):
            key = reader.string(True)
            value_type = reader.unpack("I")
            capture = not key.startswith("tokenizer.")
            value = reader.value(value_type, capture)
            if capture:
                metadata[key] = value

        for _ in range(tensor_count):
            name = reader.string(True)
            n_dims = reader.unpack("I")
            dims = [reader.unpack("Q") for _ in range(n_dims)]
            ggml_type = reader.unpack("I")
            offset = reader.unpack("Q")
            tensors.append({"name": name, "dims": dims, "type": ggml_type, "offset": offset})

        alignment = int(metadata.get("general.alignment", 32))
        info_end = handle.tell()
        data_start = (info_end + alignment - 1) // alignment * alignment

    ordered = sorted(tensors, key=lambda item: item["offset"])
    type_counts: Counter[str] = Counter()
    type_bytes: Counter[str] = Counter()
    layer_bytes: defaultdict[int, int] = defaultdict(int)
    non_layer_tensor_bytes = 0
    for index, tensor in enumerate(ordered):
        start = data_start + tensor["offset"]
        end = (
            data_start + ordered[index + 1]["offset"]
            if index + 1 < len(ordered)
            else size
        )
        stored = max(0, end - start)
        type_name = GGUF_TYPES.get(tensor["type"], f"TYPE_{tensor['type']}")
        type_counts[type_name] += 1
        type_bytes[type_name] += stored
        block = layer_index(tensor["name"])
        if block is None:
            non_layer_tensor_bytes += stored
        else:
            layer_bytes[block] += stored

    architecture = metadata.get("general.architecture")
    prefix = f"{architecture}." if architecture else ""

    def meta(*suffixes: str) -> Any:
        for suffix in suffixes:
            key = prefix + suffix
            if key in metadata:
                return metadata[key]
        return None

    blocks = meta("block_count")
    embedding = meta("embedding_length")
    heads = meta("attention.head_count")
    kv_heads = meta("attention.head_count_kv") or heads
    key_length = meta("attention.key_length")
    head_dim = key_length
    if head_dim is None and embedding and heads:
        head_dim = int(embedding) // int(heads)
    file_type = metadata.get("general.file_type")

    return {
        "schema_version": SCHEMA_VERSION,
        "captured_at": utc_now(),
        "path": os.path.realpath(path),
        "size_bytes": size,
        "sha256": sha256_file(path) if with_sha256 else None,
        "gguf_version": version,
        "architecture": architecture,
        "name": metadata.get("general.name"),
        "file_type": file_type,
        "file_type_name": FILE_TYPES.get(file_type, f"FILE_TYPE_{file_type}"),
        "quant_label": quant_label(path, file_type),
        "alignment": alignment,
        "block_count": int(blocks) if blocks is not None else (max(layer_bytes) + 1 if layer_bytes else None),
        "embedding_length": int(embedding) if embedding is not None else None,
        "head_count": int(heads) if heads is not None else None,
        "kv_head_count": int(kv_heads) if kv_heads is not None else None,
        "head_dimension": int(head_dim) if head_dim is not None else None,
        "context_length": meta("context_length"),
        "tensor_count": tensor_count,
        "metadata_count": metadata_count,
        "tensor_type_counts": dict(sorted(type_counts.items())),
        "tensor_type_bytes": dict(sorted(type_bytes.items())),
        "layer_bytes": [
            {"index": index, "stored_bytes": layer_bytes.get(index, 0)}
            for index in range((max(layer_bytes) + 1) if layer_bytes else 0)
        ],
        "non_layer_tensor_bytes": non_layer_tensor_bytes,
        "container_overhead_bytes": max(0, data_start),
        "metadata": metadata,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="不加载模型权重，直接解析 GGUF 结构")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sha256", action="store_true")
    args = parser.parse_args()
    result = inspect(args.model, args.sha256)
    dump_json(args.output, result)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
