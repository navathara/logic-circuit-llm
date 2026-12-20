#!/usr/bin/env python3
"""
pilot_invent.py - pilot run of Adaption's Invent a Dataset for the logic-circuit project.

    python pilot_invent.py              # FREE: only asks Adaption for a credit quote
    python pilot_invent.py --run        # SPENDS credits: really generates the rows

Parameter names (dataset_prompt, rows, training_type, estimate) come from
Adaption's published tool documentation. This script has NOT been run against
the live API by me, so if the SDK rejects a parameter, paste the error back.
"""

import argparse
import sys
import time

from dotenv import load_dotenv
from adaption import Adaption

DATASET_PROMPT = """Generate training data for a model that designs combinational logic circuits.

Each row has a prompt and a completion.

PROMPT: a natural-language request, written the way a student or engineer would ask, to design a combinational logic circuit. Name every input signal and every output signal (for example A, B, Cin, S, D0). Use between 1 and 6 inputs and between 1 and 4 outputs. Cover a wide range of difficulty: simple gate combinations, half and full adders, multiplexers, decoders, encoders, comparators, parity generators, majority voters, and custom functions described in words. Vary the wording a lot. After the request, add a final line in exactly this form:
SPEC: <Output1> = <expression>; <Output2> = <expression>
where each expression uses only the input names, the constants 0 and 1, the operators & (AND), | (OR), ^ (XOR), ~ (NOT) and parentheses, with explicit parentheses around every sub-expression.

COMPLETION: only a single JSON object, with no text before or after it, describing a gate-level circuit that exactly implements the SPEC. Format:
{"inputs": ["A", "B"], "gates": [{"id": "g1", "type": "XOR", "inputs": ["A", "B"]}, {"id": "g2", "type": "AND", "inputs": ["A", "B"]}], "outputs": {"Sum": "g1", "Carry": "g2"}}
Allowed gate types are NOT (exactly 1 input) and AND, OR, NAND, NOR, XOR, XNOR (exactly 2 inputs each). Every gate id is unique and different from the input names. Gate inputs are circuit input names or ids of other gates. No feedback loops. Each output name maps to the id of a gate or to an input name. The circuit must be correct for every combination of input values."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=50, help="number of rows to invent (default 50)")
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
        print("Check the credit number above. If it is over about 125, stop and tell me.")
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
          "saving the file as pilot_rows.jsonl in this folder.")


if __name__ == "__main__":
    main()
