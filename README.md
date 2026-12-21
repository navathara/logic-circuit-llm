# logic-circuit-llm

**Natural-language to gate-level combinational logic synthesis**, verified through exhaustive 2ⁿ truth-table equivalence.

This project fine-tunes a small language model (**Qwen3.5-2B** with LoRA) to turn plain-English hardware descriptions into valid JSON netlists built from basic logic gates (`NOT`, `AND`, `OR`, `NAND`, `NOR`, `XOR`, `XNOR`)—with zero format instructions required at inference time.

---

## Key Results

| Model / Run | Prompt Style | Valid Circuits (`tests.jsonl`) | Truth-Table Correct (`tests.jsonl`) | Synthetic Holdout (`holdout.jsonl`) |
| :--- | :--- | :---: | :---: | :---: |
| **Base (`Qwen/Qwen3.5-2B`)** | Guided (few-shot) | 84% (42/50) | **12% (6/50)** | — |
| **Run 1 Tuned (1 epoch, `lr=5e-5`)** | Bare (no instructions) | 66% (33/50) | **16% (8/50)** | 10% (6/60) |
| **Run 2 Tuned (4 epochs, `lr=2e-4`)** | Bare (no instructions) | **90% (45/50)** | **32% (16/50)** | **52% (31/60)** |

* **Statistical Significance:** Exact McNemar's test comparing Base vs. Run 2 on `tests.jsonl` yields **11 tuned-only wins vs. 1 base-only win (`p = 0.0063`)**, confirming a statistically significant improvement.

---

## Engineering Highlights

### 1. Deterministic Truth-Table Verifier (`verifier.py`)
Instead of relying on LLM-as-a-judge scores, every generated JSON netlist is checked against two strict criteria:
* **Structural DAG Validity:** Confirms exact signal names, valid gate types, strict 1-input (`NOT`) or 2-input fan-in limits, and zero combinational feedback loops.
* **Exhaustive Boolean Equivalence:** Simulates all 2ⁿ input combinations and compares every output bit against ground-truth specifications.

### 2. Data-Centric Audit & Programmatic Synthesis (`gen_circuits.py`)
* **Uncovering LLM Synthetic Data Errors:** Hand-auditing LLM-generated training pilots revealed a **27% hidden logic error rate** (`8/30` mismatches) where the generator misunderstood concepts like 5-input majority or comparator equality in both its specification and netlist simultaneously.
* **Correct-by-Construction Dataset:** Built `gen_circuits.py` to synthesize **1,177 verified circuits** across 13 digital logic families (adders, subtractors, comparators, multiplexers, demultiplexers, decoders, priority encoders, parity, code converters, thresholds, predicates, and custom rules).
* **Strict Zero-Leakage Filtering (`check_leakage.py`):** Every candidate circuit is simulated and dropped if its boolean function matches any circuit in `tests.jsonl` (`0` function duplicates across all `1,177` training rows).

---

## Repository Structure

* `verifier.py` — Structural netlist validator and exhaustive 2ⁿ truth-table scorer
* `gen_circuits.py` — Programmatic circuit and specification generator with test-function exclusion
* `check_leakage.py` — Automated boolean-equivalence leakage checker
* `make_holdout.py` — Unseen template-distribution holdout generator (`holdout.jsonl`)
* `train_autoscientist.py` & `upload_train.py` — Raw-mode dataset upload and AutoScientist LoRA training runner
* `eval_model.py` — Inference harness for base and LoRA-adapted Qwen3.5 models
* `tests.jsonl` — 50 hand-written benchmark circuits
* `results/` — Saved predictions and per-example evaluation logs across all runs

---

## Quickstart

### 1. Score Predictions Locally
```bash
python verifier.py score tests.jsonl results/tuned2b_run2_bare.jsonl
```

### 2. Generate Zero-Leakage Training Data
```bash
python gen_circuits.py --n 2500 --tests tests.jsonl --audit 25
python check_leakage.py train_gen.jsonl tests.jsonl --clean-out train_clean.jsonl
```
