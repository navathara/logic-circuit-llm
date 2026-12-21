#!/usr/bin/env python3
"""
make_holdout.py - builds an IN-DISTRIBUTION check set: new requests from the same generator
the training data came from (different random seed, prompts the model has never seen).

    python make_holdout.py --train train_gen_2500.jsonl --n 60

Why: if the tuned model scores well on these but poorly on your hand-written tests, the
training worked and your tests simply look different from the generated requests. If it
scores badly on these too, the model did not learn the task well enough (too little training).

Outputs:
  holdout.jsonl          the check set, in the same format as tests.jsonl
  holdout_answers.jsonl  the correct circuits, as a self-test: scoring them must give 100%

Score a model on it exactly like your real tests, for example:
  python verifier.py score holdout.jsonl holdout_answers.jsonl       (must say 100%)
  python eval_model.py ... --tests holdout.jsonl --out holdout_pred.jsonl
  python verifier.py score holdout.jsonl holdout_pred.jsonl

Needs gen_circuits.py, verifier.py and filter_rows.py in the same folder.
"""

import argparse
import itertools
import json
import random
import sys
from collections import Counter

from verifier import load_jsonl
from gen_circuits import FAMILIES, SUFFIXES, Skip, check
from filter_rows import signature_from_tables


def sop_expression(inputs, table):
    """A sum-of-products expression (using only & | ~ and parentheses) for one output."""
    combos = list(itertools.product((0, 1), repeat=len(inputs)))
    ones = [c for c, v in zip(combos, table) if v]
    zeros = [c for c, v in zip(combos, table) if not v]

    def terms(rows):
        products = []
        for row in rows:
            lits = [name if bit else f"~{name}" for name, bit in zip(inputs, row)]
            products.append("(" + " & ".join(lits) + ")")
        return " | ".join(products)

    return terms(ones) if len(ones) <= len(zeros) else "~(" + terms(zeros) + ")"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", help="your training .jsonl: holdout prompts identical to these are skipped")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", default="holdout.jsonl")
    parser.add_argument("--answers-out", default="holdout_answers.jsonl")
    args = parser.parse_args()

    train_prompts = set()
    if args.train:
        train_prompts = {r.get("prompt", "") for r in load_jsonl(args.train)}

    rng = random.Random(args.seed)
    names = list(FAMILIES)
    weights = [FAMILIES[f][1] for f in names]
    quota = {f: int(args.n * FAMILIES[f][1] / sum(weights) * 1.5) + 1 for f in names}

    chosen, fam_count, sig_count, seen = [], Counter(), Counter(), set()
    attempts = 0
    while len(chosen) < args.n and attempts < args.n * 400:
        attempts += 1
        family = rng.choices(names, weights)[0]
        if fam_count[family] >= quota[family]:
            continue
        try:
            ex = FAMILIES[family][0](rng)
            tables = check(ex)
        except Skip:
            continue
        ex["prompt"] += rng.choice(SUFFIXES)
        if ex["prompt"] in train_prompts or ex["prompt"] in seen:
            continue
        sig = signature_from_tables(len(ex["inputs"]), tables)
        if sig_count[sig] >= 2:
            continue
        seen.add(ex["prompt"])
        sig_count[sig] += 1
        fam_count[family] += 1
        chosen.append((ex, tables))

    with open(args.out, "w", encoding="utf-8") as spec_file, open(args.answers_out, "w", encoding="utf-8") as ans_file:
        for i, (ex, tables) in enumerate(chosen):
            test_id = f"{ex['family']}_{i}"
            outputs = {name: sop_expression(ex["inputs"], tables[k]) for k, name in enumerate(ex["outs"])}
            spec_file.write(json.dumps({"id": test_id, "prompt": ex["prompt"], "inputs": ex["inputs"],
                                        "outputs": outputs}) + "\n")
            ans_file.write(json.dumps({"id": test_id, "netlist": ex["netlist"]}) + "\n")

    print(f"Wrote {len(chosen)} in-distribution check cases to {args.out}")
    print("By family:", dict(sorted(fam_count.items())))
    print(f"Self-test answers in {args.answers_out}: run  python verifier.py score {args.out} {args.answers_out}")


if __name__ == "__main__":
    main()
