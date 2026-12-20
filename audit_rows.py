#!/usr/bin/env python3
"""
audit_rows.py - prints random verified rows so YOU can check the prose against the SPEC.

    python audit_rows.py pilot2_rows.jsonl --n 30

The verifier already proved that each circuit matches its SPEC. What it cannot
prove is that the SPEC matches the English request. So for each row this prints:
the request, the SPEC, and the SPEC's truth table. Your job: read the request and
decide whether the truth table is what it describes. Count the rows where it is not.

Needs verifier.py and filter_rows.py in the same folder.
"""

import argparse
import random

from verifier import load_jsonl, parse_model_output, reference_table, verify
from filter_rows import build_spec, split_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows")
    parser.add_argument("--n", type=int, default=20, help="how many rows to show")
    parser.add_argument("--seed", type=int, default=1, help="change to see a different sample")
    parser.add_argument("--prompt-col", default="enhanced_prompt")
    parser.add_argument("--completion-col", default="enhanced_completion")
    args = parser.parse_args()

    candidates = []
    for i, row in enumerate(load_jsonl(args.rows)):
        prose, spec_text = split_prompt(row[args.prompt_col])
        if spec_text is None:
            continue
        try:
            spec = build_spec(spec_text)
            reference_table(spec)
            result = verify(parse_model_output(row[args.completion_col]), spec)
        except (ValueError, SyntaxError, KeyError, TypeError):
            continue
        if result["equivalent"]:
            candidates.append((i, prose, spec_text, spec))

    random.Random(args.seed).shuffle(candidates)
    shown = candidates[:args.n]

    for i, prose, spec_text, spec in shown:
        names, outs = spec["inputs"], list(spec["outputs"])
        table = reference_table(spec)
        print("=" * 72)
        print(f"row {i}")
        print(prose)
        print("SPEC:", spec_text)
        if len(names) <= 4:
            print(" ".join(names) + " | " + " ".join(outs))
            for bits, result in table:
                left = " ".join(str(b).ljust(len(n)) for b, n in zip(bits, names))
                right = " ".join(str(result[o]).ljust(len(o)) for o in outs)
                print(f"{left} | {right}")
        else:
            print(f"({len(names)} inputs, so the full table is long. Combinations where each output is 1:)")
            for o in outs:
                ones = ["".join(map(str, bits)) for bits, result in table if result[o] == 1]
                preview = ", ".join(ones[:10]) + (" ..." if len(ones) > 10 else "")
                print(f"  {o} is 1 on {len(ones)} of {len(table)} combinations, e.g. {preview}")
                print(f"  (bit order: {' '.join(names)})")

    print("=" * 72)
    print(f"Showed {len(shown)} of {len(candidates)} verified rows.")
    print("Now count the rows whose request does NOT match the truth table above it.")


if __name__ == "__main__":
    main()
