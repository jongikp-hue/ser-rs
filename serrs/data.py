from __future__ import annotations

import csv
import json
import wave
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .repro import config_hash, sha256_file


@dataclass(frozen=True)
class ManifestRecord:
    example_id: str
    path: str
    label: int
    split: str
    fold: int = 0
    source: str = ""
    offset: int = 0
    metadata: dict = field(default_factory=dict)


def write_manifest(records: Iterable[ManifestRecord], path: str | Path) -> dict:
    path = Path(path)
    rows = sorted((asdict(record) for record in records), key=lambda row: (row["split"], row["label"], row["example_id"]))
    ids = [row["example_id"] for row in rows]
    if len(ids) != len(set(ids)):
        duplicates = [identifier for identifier, count in Counter(ids).items() if count > 1]
        raise ValueError(f"manifest IDs are not unique: {duplicates[:5]}")
    content_hash = config_hash(rows)
    metadata_path = path.with_suffix(path.suffix + ".meta.json")
    if path.exists() and metadata_path.exists():
        existing = json.loads(metadata_path.read_text())
        if existing.get("content_hash") == content_hash:
            return existing
        raise RuntimeError(f"refusing to overwrite a completed manifest with different content: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n")
    temporary.replace(path)
    metadata = {"records": len(rows), "sha256": sha256_file(path), "content_hash": content_hash}
    metadata_path.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    return metadata


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    return [ManifestRecord(**json.loads(line)) for line in Path(path).read_text().splitlines() if line]


def balanced_holdout(labels: list[int] | np.ndarray, per_class: int, seed: int = 2027) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    held_out: list[int] = []
    for label in sorted(np.unique(labels)):
        candidates = np.flatnonzero(labels == label)
        if len(candidates) < per_class:
            raise ValueError(f"class {label} has fewer than {per_class} examples")
        held_out.extend(rng.permutation(candidates)[:per_class].tolist())
    held_out_array = np.sort(np.asarray(held_out))
    train = np.setdiff1d(np.arange(len(labels)), held_out_array, assume_unique=True)
    return train, held_out_array


def largest_remainder_total(total: int, fractions: list[float]) -> list[int]:
    raw = np.asarray(fractions, dtype=float) * total
    base = np.floor(raw).astype(int)
    order = np.lexsort((np.arange(len(base)), -(raw - base)))
    base[order[:total - int(base.sum())]] += 1
    return base.tolist()


def construct_speech_split(targets: list[ManifestRecord], unknowns: list[ManifestRecord],
                           background_paths: list[str], split: str, seed: int = 2027) -> list[ManifestRecord]:
    """Create a deterministic 80/10/10 split, recording every silence source/offset."""
    if not targets:
        raise ValueError("target examples are required")
    total = round(len(targets) / 0.8)
    n_target, n_unknown, n_silence = largest_remainder_total(total, [0.8, 0.1, 0.1])
    if n_target != len(targets):
        total = next(n for n in range(len(targets), len(targets) * 2) if largest_remainder_total(n, [0.8, .1, .1])[0] == len(targets))
        n_target, n_unknown, n_silence = largest_remainder_total(total, [0.8, .1, .1])
    if len(unknowns) < n_unknown or not background_paths:
        raise ValueError("insufficient unknown or background examples")
    rng = np.random.default_rng(seed)
    chosen_unknown = [unknowns[i] for i in rng.permutation(len(unknowns))[:n_unknown]]
    records = list(targets) + chosen_unknown
    source_lengths = {}
    for source in background_paths:
        with wave.open(str(source), "rb") as audio:
            if audio.getnchannels() != 1 or audio.getframerate() != 16000:
                raise ValueError(f"background recording must be mono 16 kHz: {source}")
            source_lengths[source] = audio.getnframes()
            if audio.getnframes() < 16000:
                raise ValueError(f"background recording is shorter than one second: {source}")
    for index in range(n_silence):
        source = background_paths[index % len(background_paths)]
        offset = int(rng.integers(0, source_lengths[source] - 16000 + 1))
        records.append(ManifestRecord(f"silence:{split}:{index}:{Path(source).name}:{offset}", source, 11, split,
                                      source=source, offset=offset, metadata={"length": 16000}))
    return records


def validate_cifar_manifest(records: list[ManifestRecord]) -> None:
    counts = Counter((row.split, row.label) for row in records)
    if sum(v for (split, _), v in counts.items() if split == "train") != 45000:
        raise ValueError("CIFAR training split must contain 45,000 images")
    if any(counts[("validation", label)] != 500 for label in range(10)):
        raise ValueError("CIFAR validation must contain exactly 500 images per class")
    if any(counts[("train", label)] != 4500 for label in range(10)):
        raise ValueError("CIFAR training must contain exactly 4,500 images per class")
    if any(counts[("test", label)] != 1000 for label in range(10)):
        raise ValueError("CIFAR test must contain exactly 1,000 images per class")


def validate_speech_manifest(records: list[ManifestRecord]) -> None:
    for split in sorted({row.split for row in records}):
        subset = [row for row in records if row.split == split]
        categories = [sum(row.label < 10 for row in subset), sum(row.label == 10 for row in subset),
                      sum(row.label == 11 for row in subset)]
        if categories != largest_remainder_total(len(subset), [0.8, 0.1, 0.1]):
            raise ValueError(f"Speech Commands {split} is not the deterministic 80/10/10 mixture")
        for row in subset:
            if row.label == 11 and (not row.source or row.offset < 0):
                raise ValueError("silence records require source and offset")


def esc50_splits(records: list[ManifestRecord], test_fold: int, seed: int = 2027) -> list[ManifestRecord]:
    test = [row for row in records if row.fold == test_fold]
    pool = [row for row in records if row.fold != test_fold]
    by_class: dict[int, list[ManifestRecord]] = defaultdict(list)
    for row in pool:
        by_class[row.label].append(row)
    rng = np.random.default_rng(seed)
    result: list[ManifestRecord] = []
    for label in range(50):
        rows = sorted(by_class[label], key=lambda row: row.example_id)
        order = rng.permutation(len(rows))
        validation_indices = set(order[:4].tolist())
        for index, row in enumerate(rows):
            result.append(ManifestRecord(row.example_id, row.path, row.label,
                                         "validation" if index in validation_indices else "train", row.fold,
                                         row.source, row.offset, row.metadata))
    result.extend(ManifestRecord(row.example_id, row.path, row.label, "test", row.fold,
                                 row.source, row.offset, row.metadata) for row in test)
    validate_esc50_manifest(result)
    return result


def validate_esc50_manifest(records: list[ManifestRecord]) -> None:
    counts = Counter((row.split, row.label) for row in records)
    expected = {"train": 28, "validation": 4, "test": 8}
    for split, per_class in expected.items():
        if any(counts[(split, label)] != per_class for label in range(50)):
            raise ValueError(f"ESC-50 {split} must contain {per_class} clips per class")


def verify_paths_and_hashes(records: list[ManifestRecord], root: str | Path) -> dict[str, str]:
    root = Path(root)
    hashes = {}
    for row in records:
        path = root / row.path
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[row.example_id] = sha256_file(path)
    return hashes
