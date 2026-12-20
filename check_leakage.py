#!/usr/bin/env python3
"""
check_leakage.py - checks that no TRAINING row computes the same function as one of your
TEST cases, and that every training circuit is well-formed.

    python check_leakage.py train_file.jsonl tests.jsonl
    python check_leakage.py train_file.jsonl tests.jsonl --clean-out train_clean.jsonl

It works from the circuits themselves: it simulates each training circuit on every input
combination and compares the resulting truth table with your tests, ignoring signal names
and input order. So it catches leakage no matter how the training file was made.

For circuits with 5 or 6 inputs the comparison is a close approximation, so a few extra
rows may be flagged that are not true duplicates (harmless).

Needs verifier.py and filter_rows.py in the same folder.
"""

import argparse
import itertools
import json
import sys
from collections import Counter

from verifier import load_jsonl, parse_model_output, simulate, validate_netlist
from filter_rows import signature, signature_from_tables


def tables_of(netlist, order):
    names, outs = netlist["inputs"], list(netlist["outputs"])
    tables = [[] for _ in outs]
    for bits in itertools.product((0, 1), repeat=len(names)):
        got = simulate(netlist, order, dict(zip(names, bits)))
        for k, name in enumerate(outs):
            tables[k].append(got[name])
    return len(names), tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("tests")
    parser.add_argument("--prompt-col", default="prompt")
    parser.add_argument("--completion-col", default="completion")
    parser.add_argument("--clean-out", help="write the rows that are valid and not leaked to this file")
    args = parser.parse_args()

    rows = load_jsonl(args.train)
    test_sigs = {signature(t): t["id"] for t in load_jsonl(args.tests)}
    if not rows:
        sys.exit("no rows found")
    if args.completion_col not in rows[0]:
        sys.exit(f"column {args.completion_col!r} not found. Columns: {list(rows[0])}")

    invalid, leaked, clean = Counter(), [], []
    for row in rows:
        try:
            netlist = parse_model_output(row[args.completion_col])
            order, err = validate_netlist(netlist)
            if err:
                invalid[err.split(" ")[0] + " ..."] += 1
                continue
            n, tables = tables_of(netlist, order)
        except (ValueError, KeyError, TypeError) as exc:
            invalid[f"unreadable: {str(exc)[:40]}"] += 1
            continue
        twin = test_sigs.get(signature_from_tables(n, tables))
        if twin:
            leaked.append((twin, row.get(args.prompt_col, "")))
        else:
            clean.append(row)

    total = len(rows)
    print(f"Training rows:                           {total}")
    print(f"Unreadable or malformed circuits:        {sum(invalid.values())}")
    print(f"Rows computing the SAME function as a test: {len(leaked)}   <-- should be 0")
    print(f"Clean rows:                              {len(clean)}")
    if invalid:
        print("\nProblems found:")
        for why, count in invalid.most_common(8):
            print(f"  {count:4d}  {why}")
    if leaked:
        print("\nExamples of leaked rows (test id -> training prompt):")
        for twin, prompt in leaked[:10]:
            print(f"  {twin}: {prompt[:110]}")
        print("\nThese rows teach the model the exact test functions, so any score on those tests is inflated.")
    if args.clean_out:
        with open(args.clean_out, "w", encoding="utf-8") as f:
            for row in clean:
                f.write(json.dumps(row) + "\n")
        print(f"\nWrote {len(clean)} clean rows to {args.clean_out}")


if __name__ == "__main__":
    main()
