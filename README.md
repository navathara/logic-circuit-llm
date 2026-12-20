# logic-circuit-llm

Natural-language to gate-level combinational logic circuit synthesis, verified via exhaustive truth-table equivalence.

## Overview
- **Goal:** Fine-tune an LLM to translate plain-English circuit specifications into valid JSON gate-and-wire netlists (`NOT`, `AND`, `OR`, `NAND`, `NOR`, `XOR`, `XNOR`).
- **Evaluation (`verifier.py`):** Checks structural validity (no feedback loops, valid gate fan-in) and tests every input combination ($2^n$) against ground-truth boolean equations.
- **Benchmark (`tests.jsonl`):** 50 held-out test circuits spanning easy gates, adders, multiplexers, decoders, comparators, parity, and majority functions.

## Quickstart

