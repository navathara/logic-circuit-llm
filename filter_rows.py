#!/usr/bin/env python3
"""
filter_rows.py - turns raw Invent-a-Dataset rows into a clean training file.

    python filter_rows.py pilot_rows.jsonl tests.jsonl

For every generated row it:
  1. reads the "SPEC:" line from the prompt (the formal answer key),
  2. checks the circuit in the completion against that SPEC with verifier.py,
  3. drops any row that computes the same function as one of YOUR test cases
     (so your test set stays a fair exam),
  4. removes the SPEC line from the prompt, so the model trains on plain
     language only,
  5. prints statistics that show what the dataset actually looks like.

Outputs: train.jsonl (kept rows) and rejected.jsonl (dropped rows + reasons).
Needs verifier.py in the same folder.
"""

import argparse
import itertools
import json
import re
import sys
from collections import Counter

from verifier import load_jsonl, parse_model_output, reference_table, verify

NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
STANDARD_WORDS = ["adder", "subtractor", "multiplexer", "mux", "demultiplexer", "decoder",
                  "encoder", "comparator", "parity", "majority"]


def split_prompt(prompt):
    """Return (prompt_without_spec, spec_text); spec_text is None if there is no SPEC line."""
    idx = prompt.rfind("SPEC:")
    if idx == -1:
        return prompt.strip(), None
    return prompt[:idx].strip(), prompt[idx + len("SPEC:"):].strip()


def build_spec(spec_text):
    """'Sum = (A ^ B); Cout = (A & B)' -> {'inputs': [...], 'outputs': {...}}"""
    outputs = {}
    for part in spec_text.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"SPEC part has no '=': {part!r}")
        name, expr = (x.strip() for x in part.split("=", 1))
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"bad output name in SPEC: {name!r}")
        outputs[name] = expr
    if not outputs:
        raise ValueError("empty SPEC")
    inputs = []
    for expr in outputs.values():
        for ident in NAME_RE.findall(expr):
            if ident not in inputs:
                inputs.append(ident)
    return {"inputs": inputs, "outputs": outputs}


def signature_from_tables(n, tables):
    """
    A fingerprint of WHAT a circuit computes, ignoring signal names, input order and
    output order. `tables` is a list of output truth tables; each table lists the output
    for every input combination, with the first input as the most significant bit.
    Up to 4 inputs it is exact; for 5-6 inputs it is a strong approximation, which
    may occasionally drop an extra row (harmless).
    """
    if n <= 4:
        best = None
        for perm in itertools.permutations(range(n)):
            columns = []
            for table in tables:
                bits = []
                for combo in itertools.product((0, 1), repeat=n):
                    original = [0] * n
                    for i, p in enumerate(perm):
                        original[p] = combo[i]
                    bits.append(table[int("".join(map(str, original)), 2)])
                columns.append(tuple(bits))
            candidate = tuple(sorted(columns))
            if best is None or candidate < best:
                best = candidate
        return ("exact", n, best)

    per_output = []
    for table in tables:
        influence = []
        for i in range(n):
            flip = 1 << (n - 1 - i)
            influence.append(sum(table[k] != table[k ^ flip] for k in range(len(table))))
        per_output.append((sum(table), tuple(sorted(influence))))
    return ("approx", n, tuple(sorted(per_output)))


def signature(spec):
    """Fingerprint of a reference spec (see signature_from_tables)."""
    rows = reference_table(spec)
    tables = [[r[1][o] for r in rows] for o in spec["outputs"]]
    return signature_from_tables(len(spec["inputs"]), tables)


def category(reason):
    """Group failure reasons so the summary stays readable."""
    r = reason.lower()
    if r.startswith("truth table mismatch"):
        return "wrong truth table"
    if "outputs" in r and "do not match expected" in r:
        return "output names differ from SPEC"
    if "inputs" in r and "do not match expected" in r:
        return "input names differ from SPEC"
    if "needs exactly" in r:
        return "wrong number of gate inputs"
    if "loop" in r:
        return "feedback loop"
    if "no spec" in r:
        return "no SPEC line"
    if "same function" in r:
        return "same function as a test case"
    if "spec" in r or "reference" in r or "syntax" in r:
        return "bad SPEC syntax"
    return "other: " + reason[:60]


def words(text):
    return len(text.split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", help="downloaded rows, e.g. pilot_rows.jsonl")
    parser.add_argument("tests", help="your hand-written tests.jsonl")
    parser.add_argument("--prompt-col", default="enhanced_prompt")
    parser.add_argument("--completion-col", default="enhanced_completion")
    parser.add_argument("--train-out", default="train.jsonl")
    parser.add_argument("--rejected-out", default="rejected.jsonl")
    args = parser.parse_args()

    rows = load_jsonl(args.rows)
    tests = load_jsonl(args.tests)
    if not rows:
        sys.exit("no rows found")
    for col in (args.prompt_col, args.completion_col):
        if col not in rows[0]:
            sys.exit(f"column {col!r} not found. Columns in your file: {list(rows[0])}\n"
                     "Re-run with --prompt-col and --completion-col.")

    test_sigs = {signature(t): t["id"] for t in tests}

    kept, rejected = [], []
    reasons = Counter()
    verified_ok = 0

    for i, row in enumerate(rows):
        prompt, completion = row[args.prompt_col], row[args.completion_col]
        clean_prompt, spec_text = split_prompt(prompt)
        reason, netlist, spec = None, None, None

        if spec_text is None:
            reason = "no SPEC line in prompt"
        else:
            try:
                spec = build_spec(spec_text)
                reference_table(spec)  # raises if the SPEC expression is malformed
                netlist = parse_model_output(completion)
                result = verify(netlist, spec)
                if not result["equivalent"]:
                    reason = result["reason"]
                else:
                    verified_ok += 1
                    twin = test_sigs.get(signature(spec))
                    if twin:
                        reason = f"same function as test case '{twin}'"
            except (ValueError, SyntaxError, KeyError, TypeError) as exc:
                reason = f"{type(exc).__name__}: {exc}"

        if reason:
            reasons[category(reason)] += 1
            rejected.append({"row": i, "reason": reason, "prompt": prompt})
        else:
            kept.append({"prompt": clean_prompt, "completion": json.dumps(netlist),
                         "_n_inputs": len(netlist["inputs"]), "_n_gates": len(netlist["gates"])})

    with open(args.train_out, "w", encoding="utf-8") as f:
        for k in kept:
            f.write(json.dumps({"prompt": k["prompt"], "completion": k["completion"]}) + "\n")
    with open(args.rejected_out, "w", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r) + "\n")

    n = len(rows)
    print(f"Rows in file:                         {n}")
    print(f"Circuit verified against its SPEC:    {verified_ok}/{n}  ({100 * verified_ok / n:.0f}%)")
    print(f"Kept after dropping test look-alikes: {len(kept)}/{n}  -> {args.train_out}")
    if reasons:
        print("\nWhy rows were dropped:")
        for name, count in reasons.most_common():
            print(f"  {count:3d}  {name}")

    if kept:
        print("\nWhat the kept rows look like:")
        print("  inputs per circuit:", dict(sorted(Counter(k["_n_inputs"] for k in kept).items())))
        print("  gates per circuit: ", dict(sorted(Counter(k["_n_gates"] for k in kept).items())))
        train_words = sum(words(k["prompt"]) for k in kept) / len(kept)
        test_words = sum(words(t.get("prompt", "")) for t in tests) / len(tests)
        print(f"  average prompt length: {train_words:.0f} words in training vs {test_words:.0f} words in YOUR tests")
        mentions = Counter()
        for k in kept:
            low = k["prompt"].lower()
            for w in STANDARD_WORDS:
                if w in low:
                    mentions[w] += 1
        print("  prompts that name a standard circuit:", dict(mentions) if mentions else "none")
        print("\n  Large gaps between training and test prompts (length, style, circuit types)")
        print("  mean the tuned model may not improve on your tests.")


if __name__ == "__main__":
    main()
