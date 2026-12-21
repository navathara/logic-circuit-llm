#!/usr/bin/env python3
"""
inspect_download.py - figures out what AutoScientist's download is and prepares a folder
called adapter/ that eval_model.py can load with --adapter adapter.

    python inspect_download.py autoscientist_XXXX_download

It recognises: zstd-compressed tar (.tar.zst, which is what AutoScientist sends),
zip archives, tar archives, and a bare .safetensors file (the usual LoRA
adapter format). For a bare safetensors file there is no adapter_config.json, so this
script writes one, inferring the LoRA rank and the target modules from the tensor names.
The one value it cannot infer is lora_alpha: it uses 32, the value in the settings that
were recommended for this run. Please check it against your run's details if you can.
"""

import json
import re
import shutil
import struct
import sys
import tarfile
import zipfile
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.5-2B"
ASSUMED_ALPHA = 32
OUT = Path("adapter")


def read_safetensors_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            return None
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > 50_000_000 or n + 8 > path.stat().st_size:
            return None
        blob = f.read(n)
    if not blob.startswith(b"{"):
        return None
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python inspect_download.py <downloaded file>")
    src = Path(sys.argv[1])
    if not src.exists():
        sys.exit(f"{src} not found")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()

    size_mb = src.stat().st_size / 1e6
    if src.read_bytes()[:4] == b"\x28\xb5\x2f\xfd":
        try:
            import zstandard
        except ImportError:
            sys.exit("This file is zstd-compressed. Install the decompressor first:  pip install zstandard")
        print(f"{src} is a zstd-compressed archive ({size_mb:.1f} MB). Decompressing ...")
        tar_path = Path(str(src) + ".tar")
        with open(src, "rb") as compressed, open(tar_path, "wb") as plain:
            zstandard.ZstdDecompressor().copy_stream(compressed, plain)
        src = tar_path
        size_mb = src.stat().st_size / 1e6
    if zipfile.is_zipfile(src):
        print(f"{src} is a zip archive ({size_mb:.1f} MB). Extracting to {OUT}/ ...")
        zipfile.ZipFile(src).extractall(OUT)
    elif tarfile.is_tarfile(src):
        print(f"{src} is a tar archive ({size_mb:.1f} MB). Extracting to {OUT}/ ...")
        with tarfile.open(src) as tar:
            tar.extractall(OUT)
    else:
        header = read_safetensors_header(src)
        if header is None:
            print(f"{src} ({size_mb:.1f} MB) is not a zip, tar or safetensors file.")
            print("First 64 bytes:", src.read_bytes()[:64])
            sys.exit("Paste the line above back to me and I will work out the format.")
        shutil.copy(src, OUT / "adapter_model.safetensors")
        names = [k for k in header if k != "__metadata__"]
        lora_a = [k for k in names if "lora_A" in k]
        lora_b = [k for k in names if "lora_B" in k]
        print(f"{src} is a safetensors file ({size_mb:.1f} MB) with {len(names)} tensors "
              f"({len(lora_a)} lora_A, {len(lora_b)} lora_B).")
        print("First tensor names:")
        for k in names[:4]:
            print(f"  {k}  shape={header[k].get('shape')}  dtype={header[k].get('dtype')}")
        if not lora_a:
            sys.exit("No LoRA tensors found, so this is not a LoRA adapter. Paste the names above back to me.")
        rank = header[lora_a[0]]["shape"][0]
        modules = sorted({re.split(r"\.lora_A", k)[0].split(".")[-1] for k in lora_a})
        print(f"Inferred LoRA rank: {rank}; target modules: {modules}")
        config = {
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": BASE_MODEL,
            "r": rank, "lora_alpha": ASSUMED_ALPHA, "lora_dropout": 0.0, "target_modules": modules,
            "bias": "none", "inference_mode": True,
        }
        (OUT / "adapter_config.json").write_text(json.dumps(config, indent=2))
        print(f"Wrote {OUT}/adapter_config.json (lora_alpha assumed to be {ASSUMED_ALPHA}).")

    nested = list(OUT.rglob("adapter_model.safetensors"))
    if nested and nested[0].parent != OUT:
        for item in nested[0].parent.iterdir():
            shutil.move(str(item), str(OUT / item.name))
    if (OUT / "adapter_model.safetensors").exists() and not (OUT / "adapter_config.json").exists():
        header = read_safetensors_header(OUT / "adapter_model.safetensors")
        if header:
            names = [k for k in header if k != "__metadata__"]
            lora_a = [k for k in names if "lora_A" in k]
            if lora_a:
                rank = header[lora_a[0]]["shape"][0]
                modules = sorted({re.split(r"\.lora_A", k)[0].split(".")[-1] for k in lora_a})
                config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": BASE_MODEL,
                          "r": rank, "lora_alpha": ASSUMED_ALPHA, "lora_dropout": 0.0,
                          "target_modules": modules, "bias": "none", "inference_mode": True}
                (OUT / "adapter_config.json").write_text(json.dumps(config, indent=2))
                print(f"No adapter_config.json in the archive, so I wrote one (rank {rank}, "
                      f"lora_alpha assumed {ASSUMED_ALPHA}, modules {modules}).")
    print(f"\nContents of {OUT}/:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(OUT)}  ({p.stat().st_size / 1e6:.1f} MB)")
    print("\nNext: zip the folder with   python -m zipfile -c adapter.zip adapter")
    print("then upload adapter.zip to Colab.")


if __name__ == "__main__":
    main()
