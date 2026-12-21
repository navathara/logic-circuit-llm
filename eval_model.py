#!/usr/bin/env python3
"""
eval_model.py - runs a model on your tests and saves its answers (built for Google Colab).

    python eval_model.py --model Qwen/Qwen3.5-2B --tests tests.jsonl --style guided --thinking off --out base2b_guided.jsonl

Then score the answers with:
    python verifier.py score tests.jsonl base2b_guided.jsonl --out base2b_guided_results.json

--style guided   The prompt also explains the circuit format and shows one worked example.
                 Use this for BASE models, which have never seen your format.
--style bare     The prompt is only your request. Use this for the TUNED model, which learned
                 the format during training.
--thinking off   Qwen3.5 models think before answering by default; "off" asks for a direct
                 answer. "on" lets the model reason first (slow, needs a large --max-new-tokens).
--adapter PATH   Optional LoRA adapter folder (the tuned model) to load on top of --model.
--limit N        Only run the first N tests. Use --limit 3 first as a quick smoke test.

I could not run this on a GPU here, so the first Colab run is also its first real test.
If something fails, paste the error back.
"""

import argparse
import json
import sys
import time
from pathlib import Path

GUIDE = """You design combinational logic circuits. Answer with ONLY a JSON object (no explanation, no markdown) in exactly this format:
{"inputs": ["<input names>"], "gates": [{"id": "g1", "type": "<GATE TYPE>", "inputs": ["<signal>", "<signal>"]}], "outputs": {"<output name>": "<id of a gate, or an input name>"}}
Allowed gate types: NOT (exactly 1 input) and AND, OR, NAND, NOR, XOR, XNOR (exactly 2 inputs each). Never use a gate with 3 or more inputs: chain 2-input gates instead. Every gate id is unique and different from the input names. A gate input is a circuit input name or the id of another gate. No feedback loops. Use exactly the input and output names written in the request you are asked to solve. The names in the example below (P, Q, R, Z) are only an illustration: never copy them.

Example request: Design a circuit with inputs P, Q, R and output Z that is 1 when P is 1 and Q is 0, or when R is 1.
Example answer: {"inputs": ["P", "Q", "R"], "gates": [{"id": "g1", "type": "NOT", "inputs": ["Q"]}, {"id": "g2", "type": "AND", "inputs": ["P", "g1"]}, {"id": "g3", "type": "OR", "inputs": ["g2", "R"]}], "outputs": {"Z": "g3"}}

Request: <<REQUEST>>"""

REMOVE_TOKENS = ["<|im_end|>", "<|endoftext|>"]


def build_prompt(style, request):
    return request if style == "bare" else GUIDE.replace("<<REQUEST>>", request)


def clean_output(raw, thinking, special_tokens=()):
    """Remove padding/end tokens and any thinking block; return '' if thinking never finished."""
    text = raw
    for token in list(special_tokens) + REMOVE_TOKENS:
        if token:
            text = text.replace(token, "")
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif thinking or "<think>" in text:
        return ""
    return text.strip()


def load_model(model_id, adapter):
    import torch
    import transformers
    from transformers import AutoTokenizer

    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model, errors = None, []
    for class_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, class_name, None)
        if cls is None:
            continue
        for dtype_arg in ("dtype", "torch_dtype"):
            try:
                model = cls.from_pretrained(model_id, device_map="auto", **{dtype_arg: dtype})
                break
            except TypeError as exc:
                errors.append(f"{class_name} ({dtype_arg}): {exc}")
            except Exception as exc:  # loading problems for this class: try the next one
                errors.append(f"{class_name}: {exc}")
                break
        if model is not None:
            break
    if model is None:
        sys.exit("Could not load the model. Errors:\n" + "\n".join(errors))

    if adapter:
        model = attach_adapter(model, adapter)
    model.eval()
    return tokenizer, model


def rename_keys(keys):
    """Map adapter tensor names saved from the multimodal wrapper onto the text-only model."""
    return {k: k.replace(".language_model.", ".") for k in keys}


def prepare_adapter(adapter_dir):
    """Write a copy of the adapter with '.language_model.' removed from tensor names; return its path."""
    import shutil
    from safetensors import safe_open
    from safetensors.torch import save_file

    src_dir = Path(adapter_dir)
    weights = src_dir / "adapter_model.safetensors"
    if not weights.exists():
        return adapter_dir
    tensors, changed = {}, 0
    with safe_open(str(weights), framework="pt") as f:
        mapping = rename_keys(list(f.keys()))
        for old, new in mapping.items():
            changed += old != new
            tensors[new] = f.get_tensor(old)
    if not changed:
        return adapter_dir
    out_dir = Path(str(src_dir).rstrip("/\\") + "_fixed")
    out_dir.mkdir(exist_ok=True)
    for other in src_dir.iterdir():
        if other.is_file() and other.name != "adapter_model.safetensors":
            shutil.copy(other, out_dir / other.name)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    print(f"Renamed {changed} tensor names in the adapter; fixed copy saved in {out_dir}/")
    return str(out_dir)


def attach_adapter(model, adapter):
    """Attach a LoRA adapter and PROVE its trained weights loaded (they start at zero until loaded)."""
    from peft import PeftModel

    def trained(m):
        lora_b = [p for n, p in m.named_parameters() if "lora_B" in n]
        return len(lora_b), bool(lora_b) and any(float(p.abs().sum()) > 0.0 for p in lora_b)

    peft_model = PeftModel.from_pretrained(model, adapter)
    count, ok = trained(peft_model)
    if ok:
        print(f"Adapter attached: {count} LoRA matrices with trained (non-zero) weights.")
        return peft_model

    print("The adapter's weights did not load as-is. Trying again with '.language_model.' removed "
          "from the tensor names ...")
    base = peft_model.unload()
    fixed = prepare_adapter(adapter)
    if fixed == adapter:
        sys.exit("ERROR: the adapter did not load and no renaming applies. Results would just equal "
                 "the base model, so I am stopping. Paste this message back to me.")
    peft_model = PeftModel.from_pretrained(base, fixed)
    count, ok = trained(peft_model)
    if not ok:
        sys.exit("ERROR: the adapter still did not load after renaming. Stopping, because results would "
                 "just equal the base model. Paste this message back to me.")
    print(f"Adapter attached after renaming: {count} LoRA matrices with trained (non-zero) weights.")
    return peft_model


def generate_all(tokenizer, model, prompts, thinking, max_new_tokens, batch_size):
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        try:
            texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=thinking))
        except TypeError:
            texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    raws = [None] * len(texts)
    started = time.time()
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        for row, i in zip(out, idx):
            raws[i] = tokenizer.decode(row[batch["input_ids"].shape[1]:], skip_special_tokens=False)
        done = min(start + batch_size, len(order))
        print(f"  {done}/{len(order)} done ({time.time() - started:.0f}s)", flush=True)
    return raws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tests", default="tests.jsonl")
    parser.add_argument("--style", choices=["guided", "bare"], default="guided")
    parser.add_argument("--thinking", choices=["on", "off"], default="off")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tests = [json.loads(line) for line in Path(args.tests).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        tests = tests[:args.limit]
    thinking = args.thinking == "on"
    if thinking and args.max_new_tokens < 4000:
        print("Note: thinking is on; consider --max-new-tokens 6000 or the reasoning may be cut off.")

    print(f"Loading {args.model}" + (f" + adapter {args.adapter}" if args.adapter else "") + " ...")
    tokenizer, model = load_model(args.model, args.adapter)

    prompts = [build_prompt(args.style, t["prompt"]) for t in tests]
    print(f"Generating answers for {len(prompts)} tests (style={args.style}, thinking={args.thinking}) ...")
    raws = generate_all(tokenizer, model, prompts, thinking, args.max_new_tokens, args.batch_size)

    special = [tokenizer.pad_token, tokenizer.eos_token]
    with open(args.out, "w", encoding="utf-8") as f:
        for test, raw in zip(tests, raws):
            f.write(json.dumps({"id": test["id"], "output": clean_output(raw, thinking, special), "raw": raw}) + "\n")
    print(f"\nSaved {len(tests)} answers to {args.out}")
    print("First answer, so you can see what the model produced:\n")
    print(clean_output(raws[0], thinking, special)[:600] or "(empty: the model never finished its answer)")


if __name__ == "__main__":
    main()
