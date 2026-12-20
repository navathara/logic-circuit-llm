#!/usr/bin/env python3
"""
pilot_invent.py (version 2) - Invent a Dataset pilot for the logic-circuit project.

    python pilot_invent.py              # FREE: only asks Adaption for a credit quote
    python pilot_invent.py --run        # SPENDS credits: really generates the rows

Changes from version 1, based on the first pilot: short plain requests instead of
stories, more inputs (up to 6), textbook definitions spelled out, a push away from
the most common textbook circuits, and no 3-input gates.

Parameter names (dataset_prompt, rows, training_type, estimate) come from
Adaption's published tool documentation. If the SDK rejects one, paste the error back.
"""

import argparse
import sys
import time

from dotenv import load_dotenv
from adaption import Adaption

DATASET_PROMPT = """Generate training data for a model that designs combinational logic circuits from short plain-language requests.

Each row has a prompt and a completion.

PROMPT: a short, plain request (about 10 to 30 words) of the kind a student would type, with no stories, themes, scenarios or analogies. The request must fully determine the circuit's behavior. Describe the behavior in words (for example: output Y is 1 only when exactly two of the three inputs are 1). Never write the Boolean expression inside the request itself. Name every input and output signal in the request and use exactly those names everywhere, including in the SPEC and the completion. Mix short names (A, B, C, S0, D0, X, Y) with descriptive names (Enable, Door, Alarm).

Coverage: use between 1 and 6 inputs and between 1 and 4 outputs. At least a third of the rows must use 4, 5 or 6 inputs. Include many kinds of circuit: custom rules stated in words, threshold and counting rules, adders and subtractors of 1 to 3 bits, comparators, multiplexers and demultiplexers, decoders, encoders and priority encoders, parity generators and checkers, code converters, and simple controllers. Prefer sizes, combinations and rules that are NOT the plain textbook one-bit half adder, full adder, 2-to-1 multiplexer, 3-input majority or 3-input parity.

Definitions to follow exactly when a standard circuit is named: majority means MORE THAN half of the inputs are 1. Binary numbers are unsigned, and the highest-numbered bit is the most significant. A comparator reports greater-than, equal and less-than as separate outputs, and bit equality is XNOR, not XOR. An even-parity bit is 1 when the number of 1s among the data inputs is odd.

After the request, add a final line in exactly this form:
SPEC: <Output1> = <expression>; <Output2> = <expression>
where each expression uses only the input names, the constants 0 and 1, the operators & (AND), | (OR), ^ (XOR), ~ (NOT) and parentheses, with explicit parentheses around every sub-expression. Never use the words AND, OR or NOT inside a SPEC.

COMPLETION: only a single JSON object, with no text before or after it, describing a gate-level circuit that exactly implements the SPEC. Format:
{"inputs": ["A", "B"], "gates": [{"id": "g1", "type": "XOR", "inputs": ["A", "B"]}, {"id": "g2", "type": "AND", "inputs": ["A", "B"]}], "outputs": {"Sum": "g1", "Carry": "g2"}}
Allowed gate types are NOT (exactly 1 input) and AND, OR, NAND, NOR, XOR, XNOR (exactly 2 inputs each). Never use a gate with 3 or more inputs: chain 2-input gates instead. Every gate id is unique and different from the input names. Gate inputs are circuit input names or ids of other gates. No feedback loops. Each output name maps to the id of a gate or to an input name. The circuit must be correct for every combination of input values.

Before finalizing each row, re-read the request and check, one output at a time, that the SPEC matches the request exactly."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100, help="number of rows to invent (default 100)")
    parser.add_argument("--run", action="store_true",
                        help="really generate rows (spends credits). Without this, only a quote is requested.")
    args = parser.parse_args()

    load_dotenv()          # reads ADAPTION_API_KEY from your .env file
    client = Adaption()

    quote_only = not args.run
    try:
        response = client.datasets.invent(
            dataset_prompt=DATASET_PROMPT,
            rows=args.rows,
            training_type="instruction_dataset",
            estimate=quote_only,
        )
    except TypeError as exc:
        sys.exit(f"The SDK did not accept one of the parameters: {exc}\n"
                 "Paste this error back to me and we will fix the call.")

    print("Response from Adaption:")
    print(response)

    if quote_only:
        print("\nQuote only: nothing was generated and no credits should have been spent.")
        print("Check the credit number above. If it is over about 25, stop and tell me.")
        return

    dataset_id = getattr(response, "dataset_id", None)
    if not dataset_id:
        print("\nI could not find a dataset id in the response. Look for the new dataset in the "
              "Adaption web app, and paste the response above back to me.")
        return

    print(f"\nDataset id: {dataset_id}  (save this!)")
    print("Waiting for generation to finish (checking every 15 seconds, up to 15 minutes)...")
    for _ in range(60):
        dataset = client.datasets.get(dataset_id)
        status = str(getattr(dataset, "status", "unknown")).lower()
        print(f"  status: {status}")
        if status in ("succeeded", "failed"):
            break
        time.sleep(15)

    print("\nNext: open the dataset in the Adaption web app and download the rows as JSONL, "
          "saving the file as pilot2_rows.jsonl in this folder (do not overwrite pilot_rows.jsonl).")


if __name__ == "__main__":
    main()
