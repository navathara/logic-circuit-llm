#!/usr/bin/env python3
"""
count_failure_modes.py - sorts every test result into a failure category, for your write-up.

    python count_failure_modes.py --tests tests.jsonl \
        --preds "base model=base2b_guided_v2.jsonl" --preds "tuned run2=tuned2b_run2_bare.jsonl"

Categories:
  correct                     the circuit matches the expected truth table
  wrong logic                 valid circuit, right names, wrong truth table
  wrong signal names          valid circuit but its input/output names differ from the request
  malformed circuit           parsed, but breaks a rule (3-input gate, unknown gate type, loop, ...)
  unparseable JSON            the answer is not valid JSON and is short
  runaway repetition          the answer never finished (very long, or dozens of repeated gate ids)

Needs verifier.py in the same folder.
"""

import argparse
import re
import sys
from collections import Counter, defaultdict

from verifier import load_jsonl, parse_model_output, validate_netlist, verify

ORDER = ["correct", "wrong logic", "wrong signal names", "malformed circuit", "unparseable JSON",
         "runaway repetition", "no answer"]


def classify(spec, pred):
    if pred is None:
        return "no answer"
    text = pred.get("output", "")
    try:
        netlist = pred["netlist"] if "netlist" in pred else parse_model_output(text)
    except ValueError:
        repeated_ids = len(re.findall(r'"id"\s*:\s*"g\d+"', text))
        return "runaway repetition" if (len(text) > 3000 or repeated_ids > 40) else "unparseable JSON"
    order, err = validate_netlist(netlist)
    if err:
        return "malformed circuit"
    result = verify(netlist, spec)
    if result["equivalent"]:
        return "correct"
    if set(netlist["inputs"]) != set(spec["inputs"]) or set(netlist["outputs"]) != set(spec["outputs"]):
        return "wrong signal names"
    return "wrong logic"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", default="tests.jsonl")
    parser.add_argument("--preds", action="append", required=True, metavar="LABEL=FILE")
    args = parser.parse_args()

    tests = load_jsonl(args.tests)
    for entry in args.preds:
        if "=" not in entry:
            sys.exit(f"--preds needs LABEL=FILE, got {entry!r}")
        label, path = entry.split("=", 1)
        preds = {p["id"]: p for p in load_jsonl(path)}
        counts, ids = Counter(), defaultdict(list)
        for spec in tests:
            category = classify(spec, preds.get(spec["id"]))
            counts[category] += 1
            ids[category].append(spec["id"])
        print(f"\n{label}  ({len(tests)} tests)")
        for category in ORDER:
            if counts[category]:
                print(f"  {counts[category]:3d}  {category}")
        for category in ("runaway repetition", "malformed circuit", "wrong signal names"):
            if ids[category]:
                print(f"  {category}: {', '.join(ids[category][:12])}{' ...' if len(ids[category]) > 12 else ''}")


if __name__ == "__main__":
    main()
