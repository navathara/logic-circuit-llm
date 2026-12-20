#!/usr/bin/env python3
"""
verifier.py - checks logic-circuit netlists against a reference spec.

A netlist (what the model must output) looks like this:

    {
      "inputs":  ["A", "B", "Cin"],
      "gates": [
        {"id": "g1", "type": "XOR", "inputs": ["A", "B"]},
        {"id": "g2", "type": "XOR", "inputs": ["g1", "Cin"]}
      ],
      "outputs": {"Sum": "g2"}
    }

Allowed gate types: NOT (1 input), AND, OR, NAND, NOR, XOR, XNOR (2 inputs each).
A gate input is either a circuit input name or the id of another gate.

A spec (what the circuit must do) looks like this:

    {"id": "t1", "prompt": "...", "inputs": ["A", "B"],
     "outputs": {"Sum": "A ^ B", "Carry": "A & B"}}

Reference expressions may only use input names, 0, 1, & (AND), | (OR),
^ (XOR), ~ (NOT) and parentheses. ALWAYS use parentheses: in Python, & binds
tighter than ^, which binds tighter than |.

Commands:
    python verifier.py demo
    python verifier.py table tests.jsonl
    python verifier.py score tests.jsonl predictions.jsonl [--out results.json]
"""

import argparse
import ast
import itertools
import json
import sys
from pathlib import Path

MAX_INPUTS = 6

# gate type -> (number of inputs, function taking a list of 0/1 values)
GATES = {
    "NOT": (1, lambda v: 1 - v[0]),
    "AND": (2, lambda v: v[0] & v[1]),
    "OR": (2, lambda v: v[0] | v[1]),
    "NAND": (2, lambda v: 1 - (v[0] & v[1])),
    "NOR": (2, lambda v: 1 - (v[0] | v[1])),
    "XOR": (2, lambda v: v[0] ^ v[1]),
    "XNOR": (2, lambda v: 1 - (v[0] ^ v[1])),
}


# --------------------------------------------------------------------------
# Reading model output
# --------------------------------------------------------------------------
def parse_model_output(text):
    """Pull the JSON object out of raw model text (ignores ``` fences/chatter)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}")


# --------------------------------------------------------------------------
# Checking that a netlist is well-formed
# --------------------------------------------------------------------------
def validate_netlist(nl):
    """Return (gate_order, None) if valid, otherwise (None, reason)."""
    if not isinstance(nl, dict):
        return None, "netlist is not a JSON object"
    for key in ("inputs", "gates", "outputs"):
        if key not in nl:
            return None, f"missing key '{key}'"

    inputs, gates, outputs = nl["inputs"], nl["gates"], nl["outputs"]

    if not (isinstance(inputs, list) and inputs and all(isinstance(x, str) for x in inputs)):
        return None, "'inputs' must be a non-empty list of names"
    if len(set(inputs)) != len(inputs):
        return None, "duplicate input names"
    if len(inputs) > MAX_INPUTS:
        return None, f"more than {MAX_INPUTS} inputs"
    if not isinstance(gates, list):
        return None, "'gates' must be a list"
    if not (isinstance(outputs, dict) and outputs):
        return None, "'outputs' must be a non-empty object of name -> signal"

    known = set(inputs)
    by_id = {}
    for g in gates:
        if not isinstance(g, dict) or not all(k in g for k in ("id", "type", "inputs")):
            return None, "each gate needs id, type and inputs"
        gid, gtype, gin = g["id"], str(g["type"]).upper(), g["inputs"]
        if not isinstance(gid, str) or gid in known:
            return None, f"bad or duplicate gate id {gid!r}"
        if gtype not in GATES:
            return None, f"unknown gate type {g['type']!r}"
        arity = GATES[gtype][0]
        if not (isinstance(gin, list) and len(gin) == arity and all(isinstance(x, str) for x in gin)):
            return None, f"gate {gid} ({gtype}) needs exactly {arity} input(s)"
        known.add(gid)
        by_id[gid] = {"type": gtype, "inputs": gin}

    for gid, g in by_id.items():
        for src in g["inputs"]:
            if src not in known:
                return None, f"gate {gid} reads unknown signal {src!r}"
    for name, src in outputs.items():
        if not isinstance(src, str) or src not in known:
            return None, f"output {name} reads unknown signal {src!r}"

    # Put gates in an order where every gate's inputs are ready before it runs.
    remaining = dict(by_id)
    ready = set(inputs)
    order = []
    while remaining:
        progressed = False
        for gid in list(remaining):
            if all(s in ready for s in remaining[gid]["inputs"]):
                order.append((gid, remaining[gid]))
                ready.add(gid)
                del remaining[gid]
                progressed = True
        if not progressed:
            return None, "circuit contains a loop (feedback)"
    return order, None


def simulate(nl, order, assignment):
    """Run the circuit for one combination of input bits."""
    values = dict(assignment)
    for gid, g in order:
        fn = GATES[g["type"]][1]
        values[gid] = fn([values[s] for s in g["inputs"]])
    return {name: values[src] for name, src in nl["outputs"].items()}


# --------------------------------------------------------------------------
# Reference expressions (safe: we walk the parse tree, no eval())
# --------------------------------------------------------------------------
def _eval_node(node, env):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unknown input '{node.id}' in reference expression")
        return env[node.id]
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in (0, 1):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return 1 - _eval_node(node.operand, env)
    if isinstance(node, ast.BinOp):
        left, right = _eval_node(node.left, env), _eval_node(node.right, env)
        if isinstance(node.op, ast.BitAnd):
            return left & right
        if isinstance(node.op, ast.BitOr):
            return left | right
        if isinstance(node.op, ast.BitXor):
            return left ^ right
    raise ValueError("reference expressions may only use names, 0, 1, & | ^ ~ and parentheses")


def reference_table(spec):
    """Return a list of (input_bits, {output_name: bit}) for the reference spec."""
    names = spec["inputs"]
    if len(names) > MAX_INPUTS:
        raise ValueError(f"spec {spec.get('id')} has more than {MAX_INPUTS} inputs")
    trees = {n: ast.parse(expr, mode="eval") for n, expr in spec["outputs"].items()}
    rows = []
    for bits in itertools.product((0, 1), repeat=len(names)):
        env = dict(zip(names, bits))
        rows.append((bits, {n: _eval_node(t, env) for n, t in trees.items()}))
    return rows


# --------------------------------------------------------------------------
# The main check: is this netlist valid AND equal to the spec?
# --------------------------------------------------------------------------
def verify(nl, spec):
    order, err = validate_netlist(nl)
    if err:
        return {"valid": False, "equivalent": False, "reason": err, "mismatches": []}

    if set(nl["inputs"]) != set(spec["inputs"]):
        return {"valid": True, "equivalent": False, "mismatches": [],
                "reason": f"inputs {sorted(nl['inputs'])} do not match expected {sorted(spec['inputs'])}"}
    if set(nl["outputs"]) != set(spec["outputs"]):
        return {"valid": True, "equivalent": False, "mismatches": [],
                "reason": f"outputs {sorted(nl['outputs'])} do not match expected {sorted(spec['outputs'])}"}

    mismatches = []
    for bits, want in reference_table(spec):
        assignment = dict(zip(spec["inputs"], bits))
        got = simulate(nl, order, assignment)
        for name, expected in want.items():
            if got[name] != expected:
                mismatches.append({"inputs": assignment, "output": name,
                                   "expected": expected, "got": got[name]})
    if mismatches:
        return {"valid": True, "equivalent": False, "mismatches": mismatches[:3],
                "reason": f"truth table mismatch ({len(mismatches)} wrong output bits)"}
    return {"valid": True, "equivalent": True, "reason": "truth table matches", "mismatches": []}


# --------------------------------------------------------------------------
# Command-line commands
# --------------------------------------------------------------------------
def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit(f"{path} line {lineno}: invalid JSON ({exc})")
    return rows


def cmd_table(args):
    """Print the reference truth table of every test so you can sanity-check them."""
    for spec in load_jsonl(args.tests):
        print(f"\n[{spec.get('id')}] {spec.get('prompt', '')}")
        try:
            rows = reference_table(spec)
        except (ValueError, SyntaxError) as exc:
            print(f"  PROBLEM in this test: {exc}")
            continue
        outs = list(spec["outputs"])
        print("  " + " ".join(spec["inputs"]) + " | " + " ".join(outs))
        for bits, result in rows:
            left = " ".join(str(b).ljust(len(n)) for b, n in zip(bits, spec["inputs"]))
            right = " ".join(str(result[o]).ljust(len(o)) for o in outs)
            print(f"  {left} | {right}")


def cmd_score(args):
    tests = {t["id"]: t for t in load_jsonl(args.tests)}
    preds = {p["id"]: p for p in load_jsonl(args.predictions)}

    results, n_valid, n_equiv = [], 0, 0
    for tid, spec in tests.items():
        pred = preds.get(tid)
        if pred is None:
            res = {"valid": False, "equivalent": False, "reason": "no prediction", "mismatches": []}
        else:
            try:
                nl = pred["netlist"] if "netlist" in pred else parse_model_output(pred["output"])
                res = verify(nl, spec)
            except (ValueError, KeyError) as exc:
                res = {"valid": False, "equivalent": False, "reason": str(exc), "mismatches": []}
        res["id"] = tid
        results.append(res)
        n_valid += res["valid"]
        n_equiv += res["equivalent"]

    n = len(tests)
    print(f"Examples:            {n}")
    print(f"Valid circuits:      {n_valid}/{n}  ({100 * n_valid / n:.0f}%)")
    print(f"Truth-table correct: {n_equiv}/{n}  ({100 * n_equiv / n:.0f}%)   <-- the headline score")
    failures = [r for r in results if not r["equivalent"]]
    if failures:
        print("\nFirst failures:")
        for r in failures[:10]:
            print(f"  {r['id']}: {r['reason']}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nPer-example results saved to {args.out}")


def cmd_demo(_args):
    spec = {
        "id": "full_adder",
        "prompt": "Full adder: inputs A, B, Cin; outputs Sum and Cout.",
        "inputs": ["A", "B", "Cin"],
        "outputs": {"Sum": "A ^ B ^ Cin", "Cout": "(A & B) | (Cin & (A ^ B))"},
    }
    good = {
        "inputs": ["A", "B", "Cin"],
        "gates": [
            {"id": "g1", "type": "XOR", "inputs": ["A", "B"]},
            {"id": "g2", "type": "XOR", "inputs": ["g1", "Cin"]},
            {"id": "g3", "type": "AND", "inputs": ["A", "B"]},
            {"id": "g4", "type": "AND", "inputs": ["g1", "Cin"]},
            {"id": "g5", "type": "OR", "inputs": ["g3", "g4"]},
        ],
        "outputs": {"Sum": "g2", "Cout": "g5"},
    }
    bad = json.loads(json.dumps(good))
    bad["gates"][1]["type"] = "OR"  # Sum uses OR instead of XOR: a subtle bug
    looped = json.loads(json.dumps(good))
    looped["gates"][0]["inputs"] = ["g2", "B"]  # g1 reads g2, g2 reads g1: a loop

    for label, nl in (("correct circuit", good), ("buggy circuit (OR instead of XOR)", bad),
                      ("circuit with a feedback loop", looped)):
        res = verify(nl, spec)
        print(f"{label}:\n  valid={res['valid']} equivalent={res['equivalent']} -> {res['reason']}")
        if res["mismatches"]:
            print(f"  example mismatch: {res['mismatches'][0]}")


def main():
    parser = argparse.ArgumentParser(description="Logic-circuit netlist verifier")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run a built-in self-test").set_defaults(func=cmd_demo)

    p_table = sub.add_parser("table", help="print reference truth tables of a test file")
    p_table.add_argument("tests")
    p_table.set_defaults(func=cmd_table)

    p_score = sub.add_parser("score", help="score model predictions against tests")
    p_score.add_argument("tests")
    p_score.add_argument("predictions")
    p_score.add_argument("--out", help="save per-example results as JSON")
    p_score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
