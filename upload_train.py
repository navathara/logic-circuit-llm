#!/usr/bin/env python3
"""
upload_train.py - uploads train_gen.jsonl to Adaption in RAW mode (no rewriting of your
verified circuits), waits until it is ready, and can preview AutoScientist's suggested
settings WITHOUT launching a training run.

    python upload_train.py                                   # upload + wait until ready
    python upload_train.py --reuse --recommend Qwen/Qwen3.5-2B   # preview settings for an uploaded dataset
    python upload_train.py --show-sdk                        # print SDK method signatures, then exit

The upload_file signature comes from your own SDK inspection. Everything else is written
defensively because I have not seen the SDK's other return values: if something fails,
paste the message back to me.
"""

import argparse
import inspect
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from adaption import Adaption

ID_FILE = Path("dataset_id.txt")


def show_signatures(client):
    targets = [("datasets.get", client.datasets.get)]
    for name in ("recommend_hyperparams", "get", "wait_for_completion", "download", "list_models", "list"):
        targets.append((f"autoscientist.{name}", getattr(client.autoscientist, name, None)))
    for label, fn in targets:
        try:
            print(f"{label}{inspect.signature(fn)}")
        except (TypeError, ValueError):
            print(f"{label}: could not read signature")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="train_gen.jsonl")
    parser.add_argument("--name", default="logic-circuits-train-v1")
    parser.add_argument("--no-mapping", action="store_true", help="do not pass a column mapping")
    parser.add_argument("--reuse", action="store_true", help="skip uploading; use the id saved in dataset_id.txt")
    parser.add_argument("--recommend", metavar="MODEL", help="print suggested settings for this base model")
    parser.add_argument("--show-sdk", action="store_true", help="print SDK signatures and exit")
    args = parser.parse_args()

    load_dotenv()
    client = Adaption()

    if args.show_sdk:
        show_signatures(client)
        return

    if args.reuse:
        if not ID_FILE.exists():
            sys.exit("dataset_id.txt not found. Run without --reuse first.")
        dataset_id = ID_FILE.read_text().strip()
    else:
        if not Path(args.file).exists():
            sys.exit(f"{args.file} not found in this folder.")
        kwargs = {"name": args.name, "processing_mode": "raw"}
        if not args.no_mapping:
            kwargs["column_mapping"] = {"prompt": "prompt", "completion": "completion"}
        try:
            response = client.datasets.upload_file(args.file, **kwargs)
        except (TypeError, ValueError) as exc:
            sys.exit(f"Upload was rejected: {exc}\nPaste this back to me. "
                     "(If it complains about the column mapping, retry with --no-mapping.)")
        print("Upload response:")
        print(response)
        dataset_id = getattr(response, "dataset_id", None) or getattr(response, "id", None)
        if not dataset_id:
            sys.exit("I could not find a dataset id in that response. Paste it back to me.")
        ID_FILE.write_text(str(dataset_id))

    print(f"\nDataset id: {dataset_id} (saved in {ID_FILE})")
    print("Checking status every 10 seconds (up to 10 minutes)...")
    dataset = None
    for _ in range(60):
        dataset = client.datasets.get(dataset_id)
        status = str(getattr(dataset, "status", "unknown")).lower()
        print(f"  status: {status}")
        if any(word in status for word in ("ready", "succeeded", "failed")):
            break
        time.sleep(10)
    print("\nDataset details:")
    print(dataset)

    if args.recommend:
        print(f"\nAsking AutoScientist for suggested settings with base model {args.recommend} "
              "(this does not launch a run)...")
        try:
            recommendation = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=args.recommend)
        except TypeError as exc:
            print(f"The SDK did not accept those arguments: {exc}")
            print(f"Signature is: recommend_hyperparams{inspect.signature(client.autoscientist.recommend_hyperparams)}")
            return
        print(recommendation)


if __name__ == "__main__":
    main()
