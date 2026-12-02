#!/usr/bin/env python3
"""Repack the NVIDIA Qwen3.8-27B ModelOpt checkpoint for ComfyUI."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct

import torch

CHUNK = 16 * 1024**2
FORMATS = {"U8": "nvfp4", "F8_E4M3": "float8_e4m3fn"}


def swizzle_scales(raw):
    rows, cols = raw.shape
    row_tiles, col_tiles = (rows + 127) // 128, (cols + 3) // 4
    padded = torch.zeros((row_tiles * 128, col_tiles * 4), dtype=torch.uint8)
    padded[:rows, :cols] = raw
    # cuBLAS layout: row tile, column tile, row % 32, row // 32, column % 4.
    return padded.reshape(row_tiles, 4, 32, col_tiles, 4).permute(0, 3, 2, 1, 4).contiguous()


def convert(source, output):
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    tmp = output.with_suffix(output.suffix + ".partial")
    with ExitStack() as stack:
        tensors = {}
        for filename in sorted(set(index.values())):
            reader = stack.enter_context((source / filename).open("rb"))
            header_size, = struct.unpack("<Q", reader.read(8))
            header = json.loads(reader.read(header_size))
            header.pop("__metadata__", None)
            start = reader.tell()
            for name, spec in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
                begin, end = spec["data_offsets"]
                tensors[name] = reader, start + begin, end - begin, spec["dtype"], spec["shape"]

        formats = {name.removesuffix(".weight"): FORMATS[dtype]
                   for name, (_, _, _, dtype, _) in tensors.items()
                   if name.endswith(".weight") and not name.startswith("mtp.") and dtype in FORMATS}
        header = {"__metadata__": {
            "source": "nvidia/Qwen3.8-27B-NVFP4",
            "conversion": "lossless ModelOpt layout repack, MTP omitted",
        }}
        offset = 0
        plan = []
        for name, (reader, start, length, dtype, shape) in tensors.items():
            if name.startswith("mtp."):
                continue
            prefix, _, suffix = name.rpartition(".")
            fmt = formats.get(prefix)
            block = fmt == "nvfp4" and suffix == "weight_scale"
            swap = fmt == "nvfp4" and suffix == "weight"
            if block:
                rows, cols = ((shape[0] + 127) // 128 * 128, (shape[1] + 3) // 4 * 4)
                out_shape, out_size = [rows, cols], rows * cols
            else:
                out_shape, out_size = shape, length
            header[name] = dict(dtype=dtype, shape=out_shape, data_offsets=[offset, offset + out_size])
            offset += out_size
            plan.append((reader, start, length, shape, block, swap))
            if fmt and suffix == "weight":
                marker = json.dumps({"format": fmt}, separators=(",", ":")).encode()
                end = offset + len(marker)
                header[prefix + ".comfy_quant"] = dict(dtype="U8", shape=[len(marker)], data_offsets=[offset, end])
                offset = end
                plan.append(marker)

        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with tmp.open("xb") as dst:
            dst.write(struct.pack("<Q", len(encoded)) + encoded)
            for item in plan:
                if isinstance(item, bytes):
                    dst.write(item)
                    continue
                reader, start, length, shape, block, swap = item
                reader.seek(start)
                if block:
                    raw = torch.frombuffer(bytearray(reader.read(length)), dtype=torch.uint8).reshape(shape)
                    dst.write(memoryview(swizzle_scales(raw).numpy()).cast("B"))
                    continue
                for pos in range(0, length, CHUNK):
                    raw = reader.read(min(CHUNK, length - pos))
                    if swap:
                        packed = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                        raw = memoryview(((packed << 4) | (packed >> 4)).numpy())
                    dst.write(raw)

    os.link(tmp, output)
    tmp.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    convert(args.source, args.output)
