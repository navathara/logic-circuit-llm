#!/usr/bin/env python3
"""
train_autoscientist.py - launches and manages one AutoScientist training run.

    python train_autoscientist.py                          # show the plan, spend NOTHING
    python train_autoscientist.py --launch                 # launch the run (SPENDS credits)
    python train_autoscientist.py --launch --max-iterations 1
    python train_autoscientist.py --status                 # check the run
    python train_autoscientist.py --wait                   # wait for it to finish (up to 4 hours)
    python train_autoscientist.py --cancel                 # stop the run to stop spending
    python train_autoscientist.py --download               # save the trained adapter

Uses dataset_id.txt (from upload_train.py) and saves experiment_id.txt after launching.

Settings I deliberately do NOT pass:
  - augmentation row counts: they would add synthetic rows nobody has verified.
  - hyperparams: we use the platform's recommended defaults for the first run.

The create() signature comes from your own SDK inspection. The cancel/get/download return
values are written defensively because I have not seen them. If something fails, paste the
message back to me.
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from adaption import Adaption

DATASET_FILE = Path("dataset_id.txt")
EXPERIMENT_FILE = Path("experiment_id.txt")


def read_id(path, what):
    if not path.exists():
        sys.exit(f"{path} not found: {what}")
    return path.read_text().strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--max-iterations", type=float, default=None,
                        help="cap on AutoScientist's improvement loops (lower = cheaper). Default: platform default.")
    parser.add_argument("--launch", action="store_true", help="actually start the run (spends credits)")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--cancel", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    client = Adaption()
    auto = client.autoscientist

    if args.status or args.wait or args.cancel or args.download:
        experiment_id = read_id(EXPERIMENT_FILE, "launch a run first with --launch")
        if args.cancel:
            print(f"Cancelling run {experiment_id} ...")
            print(auto.cancel(experiment_id))
        elif args.wait:
            print(f"Waiting for run {experiment_id} (checks with growing gaps, gives up after 4 hours) ...")
            print(auto.wait_for_completion(experiment_id))
        elif args.download:
            response = auto.download(experiment_id)
            target = Path(f"autoscientist_{experiment_id}_download")
            if hasattr(response, "write_to_file"):
                response.write_to_file(target)
            else:
                target.write_bytes(response.read())
            head = target.read_bytes()[:4]
            kind = ("zip archive" if head[:2] == b"PK" else "gzip archive" if head[:2] == b"\x1f\x8b"
                    else "unknown format")
            print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB, looks like a {kind}).")
            print("Tell me this line and I will give you the exact unpacking command.")
        else:
            print(auto.get(experiment_id))
        return

    dataset_id = read_id(DATASET_FILE, "run upload_train.py first")
    kwargs = {
        "dataset_id": dataset_id,
        "model": args.model,
        "training_method": "instruction",
        "data_format": "instruction",
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
    }
    if args.max_iterations is not None:
        kwargs["max_iterations"] = args.max_iterations

    print("Plan for this run:")
    for key, value in kwargs.items():
        print(f"  {key}: {value}")
    print("  hyperparams: platform defaults (1 epoch, learning rate 5e-5, LoRA rank 16 were recommended)")
    print("  augmentation rows: none")

    if not args.launch:
        print("\nNothing was launched and no credits were spent. Add --launch to start the run.")
        return

    print("\nLaunching ...")
    try:
        response = auto.create(**kwargs)
    except TypeError as exc:
        sys.exit(f"The SDK did not accept one of the arguments: {exc}\nPaste this back to me.")
    print(response)
    experiment_id = getattr(response, "experiment_id", None) or getattr(response, "id", None)
    if not experiment_id:
        sys.exit("Launched, but I could not find the experiment id in that response. Paste it back to me, "
                 "and check the Adaption web app for the run.")
    EXPERIMENT_FILE.write_text(str(experiment_id))
    print(f"\nExperiment id: {experiment_id} (saved in {EXPERIMENT_FILE})")
    print("Now watch your credit balance in the Adaption dashboard. If it drops by more than about "
          "150 credits before the run finishes, run:  python train_autoscientist.py --cancel")


if __name__ == "__main__":
    main()
