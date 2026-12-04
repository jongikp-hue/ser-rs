#!/usr/bin/env python3
"""Summarize certification results like Table 1 of the paper.

    python scripts/summarize.py results/*.jsonl --ratio 1.0
"""
import argparse
import json
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ratio", type=float, default=1.0)
    args = ap.parse_args()
    groups = defaultdict(list)
    for path in args.files:
        for line in open(path):
            row = json.loads(line)
            groups[(row["dataset"], row["sigma"])].append(row)
    methods = ["restart", "pooled", "ser_rs"]
    print(f"Target R0 = {args.ratio:g} sigma. Mean forward passes per input (decision cost n0+t); "
          "certified accuracy = correct class and Certified.")
    print(f"{'dataset':16s} {'sigma':>8s} {'inputs':>6s} " + " ".join(f"{m:>10s}" for m in methods)
          + f" {'SER-RS acc':>11s} {'saved vs Restart':>17s}")
    for (dataset, sigma), rows in sorted(groups.items()):
        r = args.ratio
        means = {m: sum(x[f"{m}_{r}_cost"] for x in rows) / len(rows) for m in methods if f"{m}_{r}_cost" in rows[0]}
        acc = 100 * sum(x["correct"] and x[f"ser_rs_{r}_claim"] == "Certified" for x in rows) / len(rows)
        saved = 100 * (1 - means["ser_rs"] / means["restart"]) if "restart" in means else float("nan")
        print(f"{dataset:16s} {sigma:8g} {len(rows):6d} " + " ".join(f"{means.get(m, float('nan')):10.1f}" for m in methods)
              + f" {acc:10.1f}% {saved:16.1f}%")


if __name__ == "__main__":
    main()
