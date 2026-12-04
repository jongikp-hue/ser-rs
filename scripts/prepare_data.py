#!/usr/bin/env python3
"""Download CIFAR-10, Speech Commands v0.02 and ESC-50 and build the tensors used in the paper.

    python scripts/prepare_data.py --dataset all

Writes data/<dataset>.pt (ESC-50: data/esc50_fold{1..5}.pt) and manifests/<dataset>.jsonl.
The splits and the class-balanced certification inputs are deterministic (seed 2027), so they
match the paper.
"""
import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serrs.prepare import (build_audio_bundle, build_cifar_bundle, prepare_cifar10, prepare_esc50,  # noqa: E402
                           prepare_speech_commands)

SPEECH_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"downloading {url}", flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["cifar10", "speech_commands", "esc50", "all"], default="all")
    ap.add_argument("--raw", default="raw", help="download/extract directory")
    ap.add_argument("--data", default="data", help="output directory for tensor bundles")
    ap.add_argument("--manifests", default="manifests")
    args = ap.parse_args()
    raw, data, man = Path(args.raw), Path(args.data), Path(args.manifests)
    man.mkdir(parents=True, exist_ok=True)
    todo = ["cifar10", "speech_commands", "esc50"] if args.dataset == "all" else [args.dataset]
    if "cifar10" in todo:
        prepare_cifar10(raw / "cifar10", man / "cifar10.jsonl", download=True)
        print(build_cifar_bundle(raw / "cifar10", man / "cifar10.jsonl", data / "cifar10.pt"))
    if "speech_commands" in todo:
        root = raw / "speech_commands_v0.02"
        if not (root / "testing_list.txt").exists():
            with tarfile.open(fetch(SPEECH_URL, raw / "speech_commands_v0.02.tar.gz")) as tar:
                tar.extractall(root, filter="data")
        prepare_speech_commands(root, man / "speech_commands.jsonl")
        print(build_audio_bundle("speech_commands", root, man / "speech_commands.jsonl", data / "speech_commands.pt"))
    if "esc50" in todo:
        root = raw / "ESC-50-master"
        if not (root / "meta" / "esc50.csv").exists():
            with zipfile.ZipFile(fetch(ESC50_URL, raw / "ESC-50-master.zip")) as z:
                z.extractall(raw)
        for fold in range(1, 6):
            prepare_esc50(root, fold, man / f"esc50_fold{fold}.jsonl")
            print(build_audio_bundle("esc50", root, man / f"esc50_fold{fold}.jsonl", data / f"esc50_fold{fold}.pt"))


if __name__ == "__main__":
    main()
