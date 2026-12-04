#!/usr/bin/env python3
"""Certify the class-balanced test inputs of one model with SER-RS (and, on the same samples,
Restart and Pooled-only).

    python scripts/certify.py --job 0 --device neuron --limit 100
    python scripts/certify.py --job 0 --checkpoint checkpoints/job_000.pt --out results/job_000.jsonl

One JSON line per input: the selected class, its correctness, and per method and target the claim,
the forward passes charged to the decision (n0 + t) and the passes actually run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serrs.certify import NoisyClassifier, certify  # noqa: E402
from serrs.constants import DATASET_SPECS  # noqa: E402
from serrs.device import compile_for, resolve_device  # noqa: E402
from serrs.models import freeze_for_inference  # noqa: E402
from serrs.train import build_for_job, load_jobs  # noqa: E402

BATCH = {"cifar10": 512, "speech_commands": 128, "esc50": 16}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--jobs", default="configs/jobs.json")
    ap.add_argument("--checkpoint", help="default: checkpoints/job_XXX.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", help="default: results/job_XXX.jsonl")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--limit", type=int, help="certify only the first N inputs")
    ap.add_argument("--ratios", default="0.5,1.0,1.5", help="targets R0/sigma")
    ap.add_argument("--methods", default="ser_rs,restart,pooled")
    ap.add_argument("--n0", type=int, default=100)
    ap.add_argument("--cap", type=int, default=100_000)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    job = load_jobs(args.jobs)[args.job]
    device = resolve_device(args.device)
    ckpt = torch.load(args.checkpoint or f"checkpoints/job_{args.job:03d}.pt", map_location="cpu", weights_only=False)
    bundle_name = f"esc50_fold{job.fold}.pt" if job.dataset == "esc50" else f"{job.dataset}.pt"
    bundle = torch.load(Path(args.data) / bundle_name, map_location="cpu", weights_only=False, mmap=True)
    model = build_for_job(job, ckpt["preprocessing"]["mean"], ckpt["preprocessing"]["std"],
                          "conv" if device.type == "neuron" else "stft")
    model.load_state_dict(ckpt["model_state"])
    model = compile_for(freeze_for_inference(model).to(device), device)
    clf = NoisyClassifier(model, device, args.batch_size or BATCH[job.dataset])
    ratios = tuple(float(r) for r in args.ratios.split(","))
    methods = tuple(args.methods.split(","))
    classes = DATASET_SPECS[job.dataset]["classes"]

    indices = bundle["certification_indices"].tolist()[: args.limit]
    out = Path(args.out or f"results/job_{args.job:03d}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for k, i in enumerate(indices):
            t0 = time.time()
            x, y = bundle["test_x"][i].float(), int(bundle["test_y"][i])
            res = certify(clf, x, job.sigma, classes, n0=args.n0, cap=args.cap, alpha=args.alpha,
                          ratios=ratios, methods=methods, seed=args.seed * 1_000_003 + i)
            row = {"job": args.job, "dataset": job.dataset, "sigma": job.sigma, "model_seed": job.model_seed,
                   "fold": job.fold, "example_id": bundle["test_ids"][i], "label": y,
                   "candidate": res.candidate, "correct": res.candidate == y, "selection_hits": res.selection_hits,
                   "drawn": res.drawn, "seconds": round(time.time() - t0, 3)}
            for m in methods:
                for r in ratios:
                    row[f"{m}_{r}_claim"] = res.claims[(m, r)]
                    row[f"{m}_{r}_cost"] = res.cost(m, r, args.n0, args.cap)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"[{k + 1}/{len(indices)}] {row['example_id']}: "
                  + ", ".join(f"{m}@{r}={row[f'{m}_{r}_claim']}({row[f'{m}_{r}_cost']})" for m in methods for r in (1.0,) if r in ratios)
                  + f"  drawn={res.drawn}  {row['seconds']}s", flush=True)
    print(out)


if __name__ == "__main__":
    main()
