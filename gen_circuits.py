#!/usr/bin/env python3
"""
gen_circuits.py - generates (request, circuit) training pairs with CODE, so the labels
are correct by construction.

    python gen_circuits.py --n 1500 --tests tests.jsonl --audit 25

How correctness is guaranteed, in two independent layers:
  1. Each family (adder, comparator, decoder, ...) has a "meaning" written as plain
     integer arithmetic (for example: sum = a + b + cin). The English request is
     produced from the same parameters.
  2. A separate builder constructs the gates. Before a row is kept, the circuit is
     simulated on EVERY input combination and compared with the integer meaning.
     A mismatch means a bug in this script, and the script stops loudly.

What this cannot guarantee: that the English wording matches the meaning. That part is
checked by YOUR eyes, with --audit.

Outputs:
  train_gen.jsonl   one {"prompt", "completion"} per line (the training file)
  gen_meta.jsonl    the family and input count of each row (for your write-up)

Needs verifier.py and filter_rows.py in the same folder.
"""

import argparse
import itertools
import json
import random
import statistics
import sys
from collections import Counter

from verifier import MAX_INPUTS, load_jsonl, simulate, validate_netlist
from filter_rows import signature, signature_from_tables


class Skip(Exception):
    """This random draw was degenerate (for example a constant output); try again."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
LEADS = ["Design", "Build", "Create", "Implement"]
SUFFIXES = ["", "", "", " Use basic logic gates.", " Give the gate-level circuit.", " Keep the circuit as small as is reasonable."]
PAIRS = [("A", "B"), ("X", "Y"), ("P", "Q"), ("U", "V")]
OUT_NAMES = ["Y", "Z", "Out", "F"]


def val(bits):
    return int("".join(map(str, bits)), 2) if bits else 0


def to_bits(value, n):
    return tuple(int(c) for c in format(value, f"0{n}b"))


def bit_names(prefix, n):
    """Most significant bit first: A2, A1, A0."""
    return [f"{prefix}{i}" for i in range(n - 1, -1, -1)]


def bits_or_single(prefix, n):
    return [prefix] if n == 1 else bit_names(prefix, n)


def fmt(names):
    return ", ".join(names)


POOLS = [list("ABCDEFGH"), [f"X{i}" for i in range(1, 9)], [f"I{i}" for i in range(8)],
         ["Door", "Window", "Motion", "Key", "Switch", "Sensor", "Pedal", "Button"]]


def generic_names(n, rng):
    pool = rng.choice(POOLS)
    return rng.sample(pool, n) if pool is POOLS[3] else pool[:n]


def pick_out(taken, rng, options=None):
    options = [o for o in (options or OUT_NAMES) if o not in taken]
    return rng.choice(options)


class Net:
    """Builds a netlist gate by gate."""

    def __init__(self, inputs):
        self.inputs = list(inputs)
        self.gates = []
        self._nots = {}

    def _add(self, gate_type, *ins):
        gid = f"g{len(self.gates) + 1}"
        self.gates.append({"id": gid, "type": gate_type, "inputs": list(ins)})
        return gid

    def NOT(self, a):
        if a not in self._nots:
            self._nots[a] = self._add("NOT", a)
        return self._nots[a]

    def AND(self, a, b):
        return self._add("AND", a, b)

    def OR(self, a, b):
        return self._add("OR", a, b)

    def XOR(self, a, b):
        return self._add("XOR", a, b)

    def XNOR(self, a, b):
        return self._add("XNOR", a, b)

    def NOR(self, a, b):
        return self._add("NOR", a, b)

    def chain(self, gate_type, signals):
        acc = signals[0]
        for s in signals[1:]:
            acc = self._add(gate_type, acc, s)
        return acc

    def lit(self, name, positive):
        return name if positive else self.NOT(name)

    def netlist(self, outputs):
        return {"inputs": self.inputs, "gates": self.gates, "outputs": outputs}


def sop(net, names, fn_bit):
    """One output built as a sum of products from a truth function (names: MSB first)."""
    combos = list(itertools.product((0, 1), repeat=len(names)))
    ones = [b for b in combos if fn_bit(b)]
    if not ones or len(ones) == len(combos):
        raise Skip("constant output")

    def terms(rows):
        products = [net.chain("AND", [net.lit(nm, bool(b)) for nm, b in zip(names, row)])
                    for row in rows]
        return net.chain("OR", products)

    if len(ones) > len(combos) // 2:
        return net.NOT(terms([b for b in combos if not fn_bit(b)]))
    return terms(ones)


def make(family, prompt, inputs, outs, fn, net, signals):
    return {"family": family, "prompt": prompt, "inputs": list(inputs), "outs": list(outs),
            "fn": fn, "netlist": net.netlist(dict(zip(outs, signals)))}


# --------------------------------------------------------------------------
# Families. Each returns one example built from random parameters.
# --------------------------------------------------------------------------
def fam_threshold(rng):
    n = rng.randint(3, 6)
    xs = generic_names(n, rng)
    y = pick_out(xs, rng)
    kind = rng.choice(["atleast", "exactly", "majority"])
    lead = rng.choice(LEADS)
    net = Net(xs)
    memo = {}

    def at_least(k, i):
        if (k, i) in memo:
            return memo[(k, i)]
        m = n - i
        if k == m:
            r = net.chain("AND", xs[i:])
        elif k == 1:
            r = net.chain("OR", xs[i:])
        else:
            r = net.OR(net.AND(xs[i], at_least(k - 1, i + 1)), at_least(k, i + 1))
        memo[(k, i)] = r
        return r

    if kind == "atleast":
        k = rng.randint(2, n - 1)
        sig = at_least(k, 0)
        fn = lambda b: (int(sum(b) >= k),)
        prompt = rng.choice([
            f"{lead} a circuit with inputs {fmt(xs)} and output {y} that is 1 when at least {k} of the {n} inputs are 1.",
            f"Output {y} must be 1 whenever {k} or more of the inputs {fmt(xs)} are 1, and 0 otherwise."])
    elif kind == "majority":
        k = n // 2 + 1
        sig = at_least(k, 0)
        fn = lambda b: (int(sum(b) >= k),)
        prompt = rng.choice([
            f"{lead} a {n}-input majority circuit with inputs {fmt(xs)}: output {y} is 1 when more than half of the inputs are 1.",
            f"Majority voter: {y} is 1 if more than half of {fmt(xs)} are 1, otherwise 0."])
    else:
        k = rng.randint(1, n - 1)
        sig = net.AND(at_least(k, 0), net.NOT(at_least(k + 1, 0)))
        fn = lambda b: (int(sum(b) == k),)
        prompt = rng.choice([
            f"{lead} a circuit whose output {y} is 1 only when exactly {k} of the inputs {fmt(xs)} are 1.",
            f"Inputs: {fmt(xs)}. Output {y} is 1 if exactly {k} of them are high and 0 otherwise."])
    return make("threshold", prompt, xs, [y], fn, net, [sig])


def fam_parity(rng):
    n = rng.randint(3, 6)
    xs = bit_names("D", n) if rng.random() < 0.5 else generic_names(n, rng)
    kind = rng.choice(["odd_flag", "even_flag", "even_bit", "odd_bit", "checker"])
    lead = rng.choice(LEADS)
    net = Net(xs)
    x = net.chain("XOR", xs)
    if kind in ("odd_flag", "even_bit", "checker"):
        sig, fn = x, (lambda b: (sum(b) % 2,))
    else:
        sig, fn = net.NOT(x), (lambda b: ((sum(b) + 1) % 2,))
    if kind == "odd_flag":
        y = pick_out(xs, rng)
        prompt = f"Output {y} is 1 when an odd number of the inputs {fmt(xs)} are 1."
    elif kind == "even_flag":
        y = pick_out(xs, rng)
        prompt = f"Output {y} is 1 when an even number of the inputs {fmt(xs)} are 1 (zero counts as even)."
    elif kind == "even_bit":
        y = "P"
        prompt = (f"{lead} an even-parity generator for the data bits {fmt(xs)}: output P is chosen so that "
                  f"the number of 1s among the data bits and P together is even.")
    elif kind == "odd_bit":
        y = "P"
        prompt = (f"{lead} an odd-parity generator for the data bits {fmt(xs)}: output P is chosen so that "
                  f"the number of 1s among the data bits and P together is odd.")
    else:
        y = "Error"
        prompt = (f"Parity checker: {fmt(xs)} are received bits that were sent with even parity. "
                  f"Output Error is 1 when the number of 1s among them is odd.")
    return make("parity", prompt, xs, [y], fn, net, [sig])


def fam_adder(rng):
    cin = rng.random() < 0.4
    n = rng.randint(1, 2) if cin else rng.randint(1, 3)
    p1, p2 = rng.choice(PAIRS)
    a, b = bits_or_single(p1, n), bits_or_single(p2, n)
    s = bits_or_single("S", n)
    inputs = a + b + (["Cin"] if cin else [])
    outs = s + ["Cout"]
    net = Net(inputs)
    sums, carry = [None] * n, ("Cin" if cin else None)
    for i in range(n - 1, -1, -1):
        x = net.XOR(a[i], b[i])
        if carry is None:
            sums[i], cout = x, net.AND(a[i], b[i])
        else:
            sums[i] = net.XOR(x, carry)
            cout = net.OR(net.AND(a[i], b[i]), net.AND(x, carry))
        carry = cout

    def fn(bits):
        total = val(bits[:n]) + val(bits[n:2 * n]) + (bits[2 * n] if cin else 0)
        return to_bits(total % (1 << n), n) + (total >> n,)

    msb = " (the highest-numbered bit is the most significant)" if n > 1 else ""
    prompt = (f"{rng.choice(LEADS)} a {n}-bit binary adder. Inputs: {fmt(a)} and {fmt(b)}"
              f"{' and a carry-in Cin' if cin else ''}{msb}. Outputs: sum {fmt(s)} and carry-out Cout.")
    return make("adder", prompt, inputs, outs, fn, net, sums + [carry])


def fam_subtractor(rng):
    bin_ = rng.random() < 0.4
    n = rng.randint(1, 2) if bin_ else rng.randint(1, 3)
    p1, p2 = rng.choice(PAIRS)
    a, b = bits_or_single(p1, n), bits_or_single(p2, n)
    d = bits_or_single("Diff", n)
    inputs = a + b + (["Bin"] if bin_ else [])
    outs = d + ["Borrow"]
    net = Net(inputs)
    diffs, borrow = [None] * n, ("Bin" if bin_ else None)
    for i in range(n - 1, -1, -1):
        x = net.XOR(a[i], b[i])
        if borrow is None:
            diffs[i], bout = x, net.AND(net.NOT(a[i]), b[i])
        else:
            diffs[i] = net.XOR(x, borrow)
            bout = net.OR(net.AND(net.NOT(a[i]), b[i]), net.AND(net.XNOR(a[i], b[i]), borrow))
        borrow = bout

    def fn(bits):
        result = val(bits[:n]) - val(bits[n:2 * n]) - (bits[2 * n] if bin_ else 0)
        return to_bits(result % (1 << n), n) + (int(result < 0),)

    msb = " (the highest-numbered bit is the most significant)" if n > 1 else ""
    prompt = (f"{rng.choice(LEADS)} a {n}-bit subtractor that computes {p1} - {p2}{' - Bin' if bin_ else ''}. "
              f"Inputs: {fmt(a)} and {fmt(b)}{', and a borrow-in Bin' if bin_ else ''}{msb}. "
              f"Outputs: difference {fmt(d)} (the result modulo 2^{n}) and Borrow, which is 1 when the true result is negative.")
    return make("subtractor", prompt, inputs, outs, fn, net, diffs + [borrow])


def fam_comparator(rng):
    n = rng.randint(1, 3)
    p1, p2 = rng.choice(PAIRS)
    a, b = bits_or_single(p1, n), bits_or_single(p2, n)
    want = rng.choice([["GT", "EQ", "LT"], ["GT"], ["EQ"], ["LT"]])
    inputs = a + b
    net = Net(inputs)
    need_gt = "GT" in want or "LT" in want
    need_eq = "EQ" in want or "LT" in want
    eq = [net.XNOR(a[i], b[i]) for i in range(n)] if (need_eq or (need_gt and n > 1)) else []
    gt = [net.AND(a[i], net.NOT(b[i])) for i in range(n)] if need_gt else []
    sig = {}
    if need_gt:
        terms, prefix = [], None
        for i in range(n):
            terms.append(gt[i] if prefix is None else net.AND(prefix, gt[i]))
            if i < n - 1:
                prefix = eq[i] if prefix is None else net.AND(prefix, eq[i])
        sig["GT"] = net.chain("OR", terms)
    if need_eq:
        sig["EQ"] = net.chain("AND", eq)
    if "LT" in want:
        sig["LT"] = net.NOR(sig["GT"], sig["EQ"])

    def fn(bits):
        va, vb = val(bits[:n]), val(bits[n:])
        full = {"GT": int(va > vb), "EQ": int(va == vb), "LT": int(va < vb)}
        return tuple(full[o] for o in want)

    lead = rng.choice(LEADS)
    if len(want) == 3:
        prompt = (f"{lead} a {n}-bit unsigned magnitude comparator for {fmt(a)} and {fmt(b)} with outputs "
                  f"GT ({p1} > {p2}), EQ ({p1} = {p2}) and LT ({p1} < {p2}).")
    else:
        word = {"GT": "greater than", "EQ": "equal to", "LT": "less than"}[want[0]]
        prompt = f"Output {want[0]} is 1 when the {n}-bit unsigned number {fmt(a)} is {word} the {n}-bit unsigned number {fmt(b)}."
    return make("comparator", prompt, inputs, want, fn, net, [sig[o] for o in want])


def fam_const_compare(rng):
    n = rng.randint(2, 4)
    xs = bit_names(rng.choice(["D", "X", "N"]), n)
    y = pick_out(xs, rng)
    rel = rng.choice(["greater than", "less than", "equal to", "at least", "at most"])
    c = rng.randint(0, (1 << n) - 1) if rel == "equal to" else rng.randint(1, (1 << n) - 2)
    test = {"greater than": lambda v: v > c, "less than": lambda v: v < c, "equal to": lambda v: v == c,
            "at least": lambda v: v >= c, "at most": lambda v: v <= c}[rel]
    net = Net(xs)
    sig = sop(net, xs, lambda bits: int(test(val(bits))))
    prompt = (f"Output {y} is 1 when the {n}-bit unsigned number {fmt(xs)} is {rel} {c} "
              f"({xs[0]} is the most significant bit).")
    return make("const_compare", prompt, xs, [y], lambda bits: (int(test(val(bits))),), net, [sig])


def fam_decoder(rng):
    n = rng.choice([2, 3])
    en = rng.random() < 0.5
    a = bit_names("A", n)
    inputs = a + (["En"] if en else [])
    outs = [f"Y{k}" for k in range(1 << n)]
    net = Net(inputs)
    sigs = []
    for k in range(1 << n):
        lits = [net.lit(a[j], bool((k >> (n - 1 - j)) & 1)) for j in range(n)]
        sigs.append(net.chain("AND", lits + (["En"] if en else [])))

    def fn(bits):
        k, active = val(bits[:n]), (bits[n] if en else 1)
        return tuple(int(active and j == k) for j in range(1 << n))

    prompt = (f"{rng.choice(LEADS)} a {n}-to-{1 << n} decoder with inputs {fmt(a)} ({a[0]} is the most significant bit)"
              f"{' and enable En' if en else ''}. Exactly one output of Y0 to Y{(1 << n) - 1} is 1: the one whose index "
              f"equals the binary value of {fmt(a)}.{' When En is 0, all outputs are 0.' if en else ''}")
    return make("decoder", prompt, inputs, outs, fn, net, sigs)


def fam_mux(rng):
    k = rng.choice([1, 2])
    m = 1 << k
    sel = bits_or_single("S", k)
    net_inputs_data = [f"D{i}" for i in range(m)]
    lead = rng.choice(LEADS)
    msb = f" ({sel[0]} is the most significant bit)" if k > 1 else ""
    if rng.random() < 0.3:  # demultiplexer
        inputs = ["D"] + sel
        outs = [f"Y{i}" for i in range(m)]
        net = Net(inputs)
        sigs = [net.chain("AND", [net.lit(sel[j], bool((i >> (k - 1 - j)) & 1)) for j in range(k)] + ["D"])
                for i in range(m)]

        def fn(bits):
            s = val(bits[1:])
            return tuple(bits[0] if j == s else 0 for j in range(m))

        prompt = (f"{lead} a 1-to-{m} demultiplexer with data input D and select {'input' if k == 1 else 'inputs'} "
                  f"{fmt(sel)}{msb}: the data goes to the output Y{{i}} whose index i is the binary value of the select "
                  f"{'input' if k == 1 else 'inputs'}, and every other output is 0.").replace("Y{i}", "Yi")
        return make("demux", prompt, inputs, outs, fn, net, sigs)

    inputs = net_inputs_data + sel
    net = Net(inputs)
    terms = [net.chain("AND", [net.lit(sel[j], bool((i >> (k - 1 - j)) & 1)) for j in range(k)] + [net_inputs_data[i]])
             for i in range(m)]
    sig = net.chain("OR", terms)
    fn = lambda bits: (bits[val(bits[m:])],)
    prompt = (f"{lead} a {m}-to-1 multiplexer with data inputs {fmt(net_inputs_data)} and select "
              f"{'input' if k == 1 else 'inputs'} {fmt(sel)}{msb}: output Y equals the data input whose index is the "
              f"binary value of the select {'input' if k == 1 else 'inputs'}.")
    return make("mux", prompt, inputs, ["Y"], fn, net, [sig])


def fam_priority(rng):
    n = rng.choice([3, 4])
    r = [f"R{i}" for i in range(n - 1, -1, -1)]  # most significant request first

    def fn(bits):
        hi = next((n - 1 - j for j, v in enumerate(bits) if v), None)
        return (0, 0, 0) if hi is None else ((hi >> 1) & 1, hi & 1, 1)

    net = Net(r)
    sigs = [sop(net, r, lambda bits, idx=idx: fn(bits)[idx]) for idx in range(3)]
    prompt = (f"{rng.choice(LEADS)} a {n}-input priority encoder with request lines {fmt(r)} ({r[0]} has the highest "
              f"priority). Valid is 1 if any request is active. The 2-bit code Q1 Q0 (Q1 is the most significant bit) is "
              f"the binary index of the highest-priority active request, and is 00 when no request is active.")
    return make("priority", prompt, r, ["Q1", "Q0", "Valid"], fn, net, sigs)


def fam_convert(rng):
    n = rng.choice([3, 4])
    kind = rng.choice(["gray", "gray2bin", "increment", "negate"])
    lead = rng.choice(LEADS)
    if kind == "gray":
        inp, out = bit_names("B", n), bit_names("G", n)
        net = Net(inp)
        sigs = [inp[0]] + [net.XOR(inp[j - 1], inp[j]) for j in range(1, n)]
        fn = lambda bits: to_bits(val(bits) ^ (val(bits) >> 1), n)
        prompt = (f"{lead} a binary-to-Gray-code converter: {n}-bit binary input {fmt(inp)} "
                  f"({inp[0]} is the most significant bit) and Gray-code output {fmt(out)}.")
    elif kind == "gray2bin":
        inp, out = bit_names("G", n), bit_names("B", n)
        net = Net(inp)
        sigs = [inp[0]]
        for j in range(1, n):
            sigs.append(net.XOR(sigs[j - 1], inp[j]))

        def fn(bits):
            g, b = val(bits), 0
            while g:
                b ^= g
                g >>= 1
            return to_bits(b, n)

        prompt = (f"{lead} a Gray-code-to-binary converter: {n}-bit Gray-code input {fmt(inp)} "
                  f"({inp[0]} is the most significant bit) and binary output {fmt(out)}.")
    elif kind == "increment":
        inp, out = bit_names("B", n), bit_names("N", n)
        net = Net(inp)
        sigs, carry = [None] * n, None
        for j in range(n - 1, -1, -1):
            if carry is None:
                sigs[j], carry = net.NOT(inp[j]), inp[j]
            else:
                sigs[j] = net.XOR(inp[j], carry)
                carry = net.AND(carry, inp[j])
        fn = lambda bits: to_bits((val(bits) + 1) % (1 << n), n)
        prompt = (f"{lead} a circuit that adds 1 to the {n}-bit unsigned input {fmt(inp)} and outputs {fmt(out)}, "
                  f"wrapping around to 0 after the maximum value ({inp[0]} and {out[0]} are the most significant bits).")
    else:
        inp, out = bit_names("B", n), bit_names("N", n)
        net = Net(inp)
        sigs, lower = [None] * n, inp[n - 1]
        sigs[n - 1] = inp[n - 1]
        for j in range(n - 2, -1, -1):
            sigs[j] = net.XOR(inp[j], lower)
            lower = net.OR(lower, inp[j])
        fn = lambda bits: to_bits((-val(bits)) % (1 << n), n)
        prompt = (f"{lead} a circuit that outputs the {n}-bit two's complement negation {fmt(out)} of the {n}-bit "
                  f"input {fmt(inp)} ({inp[0]} and {out[0]} are the most significant bits).")
    return make("convert", prompt, inp, out, fn, net, sigs)


def fam_predicate(rng):
    n = rng.choice([3, 4])
    xs = bit_names(rng.choice(["D", "X", "N"]), n)
    y = pick_out(xs, rng)
    top = (1 << n) - 1
    primes = {v for v in range(2, top + 1) if all(v % d for d in range(2, v))}
    lo = rng.randint(1, top - 2)
    hi = rng.randint(lo + 1, top - 1)
    options = [("a prime number", lambda v: v in primes),
               ("a multiple of 3 (zero counts as a multiple)", lambda v: v % 3 == 0),
               ("a power of two (zero is not a power of two)", lambda v: v > 0 and v & (v - 1) == 0),
               ("a perfect square (zero counts)", lambda v: int(v ** 0.5) ** 2 == v),
               (f"between {lo} and {hi} inclusive", lambda v: lo <= v <= hi)]
    if n == 4:
        options.append(("a valid BCD digit (at most 9)", lambda v: v <= 9))
    desc, test = rng.choice(options)
    net = Net(xs)
    sig = sop(net, xs, lambda bits: int(test(val(bits))))
    prompt = (f"Output {y} is 1 when the {n}-bit unsigned number {fmt(xs)} is {desc} "
              f"({xs[0]} is the most significant bit).")
    return make("predicate", prompt, xs, [y], lambda bits: (int(test(val(bits))),), net, [sig])


# ---- free-form rules ------------------------------------------------------
def _verb(node):
    if node[0] == "lit":
        return f"{node[1]} is {1 if node[2] else 0}"
    op, kids = node
    parts = [_verb(k) if k[0] == "lit" else "(" + _verb(k) + ")" for k in kids]
    if op == "and":
        return " and ".join(parts)
    if op == "or":
        return " or ".join(parts)
    return "exactly one of the following is true: " + "; ".join(parts)


def _eval(node, env):
    if node[0] == "lit":
        return env[node[1]] if node[2] else 1 - env[node[1]]
    op, kids = node
    vals = [_eval(k, env) for k in kids]
    return int(all(vals)) if op == "and" else int(any(vals)) if op == "or" else sum(vals) % 2


def _build(net, node):
    if node[0] == "lit":
        return net.lit(node[1], node[2])
    op, kids = node
    return net.chain({"and": "AND", "or": "OR", "xor": "XOR"}[op], [_build(net, k) for k in kids])


def fam_rule(rng):
    if rng.random() < 0.35:
        return _controller(rng)
    top = rng.choice(["and", "or", "xor"])
    m = 2 if top == "xor" else rng.randint(2, 3)
    while True:
        sizes = [rng.choice([1, 2]) for _ in range(m)]
        if 3 <= sum(sizes) <= 6:
            break
    names = generic_names(sum(sizes), rng)
    y = pick_out(names, rng, OUT_NAMES + ["Alarm", "Run"])
    it = iter(names)
    kids = []
    for s in sizes:
        if s == 1:
            kids.append(("lit", next(it), rng.random() > 0.4))
        else:
            ops = [o for o in ("and", "or") if o != top] or ["and", "or"]
            kids.append((rng.choice(ops), [("lit", next(it), rng.random() > 0.4) for _ in range(2)]))
    tree = (top, kids)
    net = Net(names)
    sig = _build(net, tree)
    fn = lambda bits: (_eval(tree, dict(zip(names, bits))),)
    prompt = f"{rng.choice(LEADS)} a circuit where {y} is 1 when {_verb(tree)}, and 0 otherwise."
    return make("rule", prompt, names, [y], fn, net, [sig])


def _controller(rng):
    a, b, c = rng.sample(["Start", "Hold", "Enable", "Door", "Sensor", "Manual", "Reset", "Ready", "Pedal", "Key"], 3)
    y = pick_out([a, b, c], rng, ["Run", "Alarm", "Open", "Light", "Pump"])
    net = Net([a, b, c])
    kind = rng.randint(1, 4)
    if kind == 1:
        sig = net.AND(net.AND(a, net.NOT(b)), net.NOT(c))
        fn = lambda v: (int(v[0] and not v[1] and not v[2]),)
        text = f"{y} is 1 when {a} is 1 and {b} is 0, unless {c} is 1, in which case {y} is 0."
    elif kind == 2:
        sig = net.AND(net.OR(a, b), c)
        fn = lambda v: (int((v[0] or v[1]) and v[2]),)
        text = f"{y} is 1 when at least one of {a} and {b} is 1, but only while {c} is 1."
    elif kind == 3:
        sig = net.OR(net.XOR(a, b), c)
        fn = lambda v: (int((v[0] != v[1]) or v[2]),)
        text = f"{y} is 1 when either exactly one of {a} and {b} is 1, or {c} is 1."
    else:
        sig = net.AND(net.XNOR(a, b), c)
        fn = lambda v: (int(v[0] == v[1] and v[2]),)
        text = f"{y} is 1 when {a} and {b} have the same value and {c} is 1."
    return make("rule", f"{rng.choice(LEADS)} a circuit: {text}", [a, b, c], [y], fn, net, [sig])


FAMILIES = {"threshold": (fam_threshold, 12), "parity": (fam_parity, 8), "adder": (fam_adder, 9),
            "subtractor": (fam_subtractor, 8), "comparator": (fam_comparator, 9),
            "const_compare": (fam_const_compare, 8), "decoder": (fam_decoder, 6), "mux": (fam_mux, 8),
            "priority": (fam_priority, 5), "convert": (fam_convert, 8), "predicate": (fam_predicate, 7),
            "rule": (fam_rule, 12)}


# --------------------------------------------------------------------------
# Checking and reporting
# --------------------------------------------------------------------------
def check(ex):
    """Simulate the circuit on every input combination and compare with the integer meaning."""
    nl = ex["netlist"]
    order, err = validate_netlist(nl)
    if err:
        raise AssertionError(f"BUG in {ex['family']}: invalid netlist ({err})\n{ex['prompt']}")
    if len(ex["inputs"]) > MAX_INPUTS:
        raise AssertionError(f"BUG in {ex['family']}: too many inputs")
    tables = [[] for _ in ex["outs"]]
    for bits in itertools.product((0, 1), repeat=len(ex["inputs"])):
        got = simulate(nl, order, dict(zip(ex["inputs"], bits)))
        want = ex["fn"](bits)
        for k, name in enumerate(ex["outs"]):
            if got[name] != want[k]:
                raise AssertionError(f"BUG in {ex['family']}: circuit disagrees with its meaning on inputs "
                                     f"{dict(zip(ex['inputs'], bits))}, output {name}\n{ex['prompt']}")
            tables[k].append(int(want[k]))
    if any(len(set(t)) == 1 for t in tables):
        raise Skip("an output is constant")
    return tables


def show_table(ex, tables):
    names, outs = ex["inputs"], ex["outs"]
    if len(names) <= 4:
        print(" ".join(names) + " | " + " ".join(outs))
        for idx, bits in enumerate(itertools.product((0, 1), repeat=len(names))):
            left = " ".join(str(b).ljust(len(n)) for b, n in zip(bits, names))
            right = " ".join(str(tables[k][idx]).ljust(len(o)) for k, o in enumerate(outs))
            print(f"{left} | {right}")
    else:
        print(f"({len(names)} inputs, bit order {' '.join(names)}; combinations where each output is 1:)")
        for k, o in enumerate(outs):
            ones = ["".join(map(str, b)) for idx, b in enumerate(itertools.product((0, 1), repeat=len(names)))
                    if tables[k][idx]]
            print(f"  {o} is 1 on {len(ones)} of {len(tables[k])}: {', '.join(ones[:10])}{' ...' if len(ones) > 10 else ''}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1500, help="how many rows to produce")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tests", help="your tests.jsonl: rows computing the same function are dropped")
    parser.add_argument("--exclude", default="", help="comma-separated families to leave out (hold-out experiment)")
    parser.add_argument("--max-same", type=int, default=10, help="max rows per identical function")
    parser.add_argument("--out", default="train_gen.jsonl")
    parser.add_argument("--meta", default="gen_meta.jsonl")
    parser.add_argument("--audit", type=int, default=0, help="print this many random rows for you to read")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    excluded = {f.strip() for f in args.exclude.split(",") if f.strip()}
    unknown = excluded - set(FAMILIES)
    if unknown:
        sys.exit(f"unknown families: {sorted(unknown)}. Available: {sorted(FAMILIES)}")
    names = [f for f in FAMILIES if f not in excluded]
    weights = [FAMILIES[f][1] for f in names]

    tests = load_jsonl(args.tests) if args.tests else []
    test_sigs = {signature(t) for t in tests}

    kept, dropped = [], Counter()
    seen_prompts, sig_count, fam_count = set(), Counter(), Counter()
    total_weight = sum(weights)
    quota = {f: int(args.n * FAMILIES[f][1] / total_weight * 1.25) + 1 for f in names}
    attempts = 0
    while len(kept) < args.n and attempts < args.n * 25:
        attempts += 1
        family = rng.choices(names, weights)[0]
        if fam_count[family] >= quota[family]:
            dropped["family quota full"] += 1
            continue
        try:
            ex = FAMILIES[family][0](rng)
            tables = check(ex)
        except Skip:
            dropped["degenerate draw"] += 1
            continue
        ex["prompt"] += rng.choice(SUFFIXES)
        if ex["prompt"] in seen_prompts:
            dropped["duplicate prompt"] += 1
            continue
        sig = signature_from_tables(len(ex["inputs"]), tables)
        if sig in test_sigs:
            dropped["same function as a test case"] += 1
            continue
        if sig_count[sig] >= args.max_same:
            dropped[f"function already used {args.max_same}x"] += 1
            continue
        seen_prompts.add(ex["prompt"])
        sig_count[sig] += 1
        fam_count[family] += 1
        kept.append((ex, tables))

    with open(args.out, "w", encoding="utf-8") as f, open(args.meta, "w", encoding="utf-8") as m:
        for ex, _ in kept:
            f.write(json.dumps({"prompt": ex["prompt"], "completion": json.dumps(ex["netlist"])}) + "\n")
            m.write(json.dumps({"family": ex["family"], "n_inputs": len(ex["inputs"]),
                                "n_gates": len(ex["netlist"]["gates"])}) + "\n")

    print(f"Produced {len(kept)} rows in {attempts} attempts -> {args.out}")
    print("Every circuit was simulated on all input combinations and matched its integer meaning.")
    print("\nRows per family:", dict(sorted(Counter(ex["family"] for ex, _ in kept).items())))
    print("Inputs per circuit:", dict(sorted(Counter(len(ex["inputs"]) for ex, _ in kept).items())))
    gates = [len(ex["netlist"]["gates"]) for ex, _ in kept]
    print(f"Gates per circuit: min {min(gates)}, median {statistics.median(gates):.0f}, max {max(gates)}")
    train_words = statistics.mean(len(ex["prompt"].split()) for ex, _ in kept)
    line = f"Average prompt length: {train_words:.0f} words"
    if tests:
        line += f" (your tests: {statistics.mean(len(t.get('prompt', '').split()) for t in tests):.0f} words)"
    print(line)
    if dropped:
        print("\nDraws that were not kept:")
        for why, count in dropped.most_common():
            print(f"  {count:5d}  {why}")

    if args.audit:
        sample = random.Random(args.seed + 1).sample(kept, min(args.audit, len(kept)))
        for ex, tables in sample:
            print("\n" + "=" * 72)
            print(f"[{ex['family']}] {ex['prompt']}")
            show_table(ex, tables)
        print("\n" + "=" * 72)
        print("Read each request, then decide whether the table under it is what it describes.")
        print("Count the rows where it is NOT.")


if __name__ == "__main__":
    main()
