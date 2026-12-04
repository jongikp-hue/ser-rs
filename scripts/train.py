#!/usr/bin/env python3
"""Train a base classifier from configs/jobs.json (33 models in the paper).

    python scripts/train.py --job 0                    # CIFAR-10, sigma 0.25, seed 2027
    python scripts/train.py --job 0 --device neuron    # on a Trainium NeuronCore
    python scripts/train.py --list                     # show all jobs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serrs.device import resolve_device  # noqa: E402
from serrs.train import load_jobs, train  # noqa: E402


def bundle_for(job, data: Path) -> Path:
    return data / (f"esc50_fold{job.fold}.pt" if job.dataset == "esc50" else f"{job.dataset}.pt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", type=int, help="index into configs/jobs.json")
    ap.add_argument("--jobs", default="configs/jobs.json")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or neuron")
    ap.add_argument("--epochs", type=int, help="override the number of epochs (e.g. for a quick test)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    jobs = load_jobs(args.jobs)
    if args.list or args.job is None:
        for i, j in enumerate(jobs):
            print(f"{i:2d}  {j.name:40s} {j.architecture:11s} epochs={j.train['epochs']}")
        return
    job = jobs[args.job]
    device = resolve_device(args.device)
    print(f"training {job.name} on {device}", flush=True)
    path = train(job, bundle_for(job, Path(args.data)), Path(args.out) / f"job_{args.job:03d}.pt", device,
                 epochs=args.epochs, log=lambda s: print(s, flush=True))
    print(path)


if __name__ == "__main__":
    main()
