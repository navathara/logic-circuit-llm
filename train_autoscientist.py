#!/usr/bin/env python3
"""
train_autoscientist.py (version 2) - launches and manages AutoScientist training runs.

    python train_autoscientist.py --dataset-id DATASET_ID                       # show the plan, spend NOTHING
    python train_autoscientist.py --dataset-id DATASET_ID --epochs 4 --lr 2e-4 --tag run2 --launch
    python train_autoscientist.py --tag run2 --status
    python train_autoscientist.py --tag run2 --wait
    python train_autoscientist.py --tag run2 --cancel
    python train_autoscientist.py --tag run2 --download

--tag keeps each run's id in its own file (experiment_id_<tag>.txt), so a new run never
overwrites the id of an old one. Without --tag the file is experiment_id.txt as before.

New in this version: --epochs, --lr, --lora-r, --lora-alpha. When any is given, the full
hyperparameter set is sent, starting from the settings the platform recommended for this
model (1 epoch, learning rate 5e-5, LoRA rank 16, alpha 32) with your changes applied.
The first run's one epoch at 5e-5 was probably too gentle; a public AutoScientist example
I found used 4 epochs at 2e-4. If the SDK rejects the hyperparams, paste the message back.

Settings deliberately NOT passed: augmentation row counts (they add unverified rows).
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from adaption import Adaption

DATASET_FILE = Path("dataset_id.txt")

RECOMMENDED = {
    "training_type": "lora", "n_epochs": 1.0, "learning_rate": 5e-05, "batch_size": "max",
    "lora_r": 16.0, "lora_alpha": 32.0, "lora_dropout": 0.0, "lora_trainable_modules": "all-linear",
    "lr_scheduler_type": "cosine", "min_lr_ratio": 0.1, "scheduler_num_cycles": 0.5,
    "warmup_ratio": 0.03, "max_grad_norm": 1.0, "weight_decay": 0.0, "train_on_inputs": False,
}


def experiment_file(tag):
    return Path(f"experiment_id_{tag}.txt" if tag else "experiment_id.txt")


def read_file(path, hint):
    if not path.exists():
        sys.exit(f"{path} not found: {hint}")
    return path.read_text().strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--dataset-id", help="dataset to train on (default: the id in dataset_id.txt)")
    parser.add_argument("--tag", default="", help="short name for this run, e.g. run2")
    parser.add_argument("--max-iterations", type=float, default=1)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lora-r", type=float)
    parser.add_argument("--lora-alpha", type=float)
    parser.add_argument("--launch", action="store_true", help="actually start the run (spends credits)")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--cancel", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    client = Adaption()
    auto = client.autoscientist
    exp_file = experiment_file(args.tag)

    if args.status or args.wait or args.cancel or args.download:
        experiment_id = read_file(exp_file, "launch a run first with --launch (and the same --tag)")
        if args.cancel:
            print(f"Cancelling run {experiment_id} ...")
            print(auto.cancel(experiment_id))
        elif args.wait:
            print(f"Waiting for run {experiment_id} (gives up after 4 hours) ...")
            print(auto.wait_for_completion(experiment_id))
        elif args.download:
            response = auto.download(experiment_id)
            target = Path(f"autoscientist_{experiment_id}_download")
            if hasattr(response, "write_to_file"):
                response.write_to_file(target)
            else:
                target.write_bytes(response.read())
            print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB).")
            print(f"Next:  python inspect_download.py {target}")
        else:
            print(auto.get(experiment_id))
        return

    dataset_id = args.dataset_id or read_file(DATASET_FILE, "pass --dataset-id or run upload_train.py first")
    kwargs = {
        "dataset_id": dataset_id,
        "model": args.model,
        "training_method": "instruction",
        "data_format": "instruction",
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
        "max_iterations": args.max_iterations,
    }
    changes = {"n_epochs": args.epochs, "learning_rate": args.lr, "lora_r": args.lora_r,
               "lora_alpha": args.lora_alpha}
    changes = {k: v for k, v in changes.items() if v is not None}
    if changes:
        kwargs["hyperparams"] = {**RECOMMENDED, **changes}

    print("Plan for this run:")
    for key, value in kwargs.items():
        print(f"  {key}: {value}")
    if not changes:
        print("  hyperparams: platform defaults")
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
        sys.exit("Launched, but I could not find the experiment id. Paste the response back to me and "
                 "check the Adaption web app.")
    exp_file.write_text(str(experiment_id))
    print(f"\nExperiment id: {experiment_id} (saved in {exp_file})")
    print("Check your credit balance in the dashboard now and again in 10 minutes.")


if __name__ == "__main__":
    main()
