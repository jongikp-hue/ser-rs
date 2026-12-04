from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .audio import (LogMelFrontend, decode_pcm16_wav, decode_wav_fixed_scale,
                    deterministic_resample, estimate_logmel_statistics)
from .constants import DATASET_SPECS
from .data import (ManifestRecord, balanced_holdout, construct_speech_split, esc50_splits,
                   read_manifest, write_manifest)
from .repro import config_hash, derive_seed, sha256_file


TARGET_WORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")


def prepare_cifar10(root: str | Path, output: str | Path, download: bool = False) -> dict:
    from torchvision.datasets import CIFAR10
    dataset = CIFAR10(str(root), train=True, download=download)
    train, validation = balanced_holdout(dataset.targets, 500, 2027)
    split = {int(index): "train" for index in train}
    split.update({int(index): "validation" for index in validation})
    records = [ManifestRecord(f"cifar10:train:{index}", f"cifar10:train:{index}", int(label), split[index])
               for index, label in enumerate(dataset.targets)]
    test = CIFAR10(str(root), train=False, download=download)
    records += [ManifestRecord(f"cifar10:test:{index}", f"cifar10:test:{index}", int(label), "test")
                for index, label in enumerate(test.targets)]
    metadata = write_manifest(records, output)
    source_files = sorted(path for path in (Path(root) / "cifar-10-batches-py").iterdir() if path.is_file())
    _write_hash_inventory({path.name: path for path in source_files}, output)
    return metadata


def _official_speech_split(relative: str, validation: set[str], test: set[str]) -> str:
    return "validation" if relative in validation else "test" if relative in test else "train"


def prepare_speech_commands(root: str | Path, output: str | Path) -> dict:
    root = Path(root)
    validation = set((root / "validation_list.txt").read_text().splitlines())
    test = set((root / "testing_list.txt").read_text().splitlines())
    targets = {split: [] for split in ("train", "validation", "test")}
    unknowns = {split: [] for split in targets}
    for path in sorted(root.glob("*/*.wav")):
        if path.parent.name == "_background_noise_":
            continue
        relative = path.relative_to(root).as_posix()
        split = _official_speech_split(relative, validation, test)
        word = path.parent.name
        label = TARGET_WORDS.index(word) if word in TARGET_WORDS else 10
        record = ManifestRecord(relative, relative, label, split)
        (targets if label < 10 else unknowns)[split].append(record)
    backgrounds = [str(path.resolve()) for path in sorted((root / "_background_noise_").glob("*.wav"))]
    records = []
    for split in targets:
        records.extend(construct_speech_split(targets[split], unknowns[split], backgrounds, split,
                                              derive_seed("speech_commands", split, 2027)))
    metadata = write_manifest(records, output)
    physical = {}
    for row in records:
        path = _resolve_audio_path(root, row)
        physical[str(path.relative_to(root) if path.is_relative_to(root) else path)] = path
    physical["validation_list.txt"] = root / "validation_list.txt"
    physical["testing_list.txt"] = root / "testing_list.txt"
    _write_hash_inventory(physical, output)
    return metadata


def prepare_esc50(root: str | Path, test_fold: int, output: str | Path) -> dict:
    root = Path(root)
    metadata_path = root / "meta" / "esc50.csv"
    records = []
    with metadata_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            records.append(ManifestRecord(row["filename"], str(Path("audio") / row["filename"]),
                                          int(row["target"]), "raw", int(row["fold"]),
                                          metadata={"category": row["category"]}))
    split_records = esc50_splits(records, test_fold, 2027)
    metadata = write_manifest(split_records, output)
    physical = {row.path: root / row.path for row in split_records}
    physical["meta/esc50.csv"] = metadata_path
    _write_hash_inventory(physical, output)
    return metadata


def _write_hash_inventory(files: dict[str, Path], manifest_output: str | Path) -> Path:
    inventory = {name: sha256_file(path) for name, path in sorted(files.items())}
    destination = Path(manifest_output).with_suffix(Path(manifest_output).suffix + ".files.sha256.json")
    destination.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    return destination


def _balanced_indices(labels: torch.Tensor, per_class: int, seed: int = 2027) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    selected = []
    for label in sorted(torch.unique(labels).tolist()):
        candidates = torch.nonzero(labels == label, as_tuple=False).flatten().numpy()
        if len(candidates) < per_class:
            raise ValueError(f"class {label} lacks {per_class} certification examples")
        selected.extend(rng.permutation(candidates)[:per_class].tolist())
    return torch.tensor(sorted(selected), dtype=torch.int64)


def _save_bundle(payload: dict, manifest: str | Path, output: str | Path) -> Path:
    output = Path(output)
    identity = {"manifest_sha256": sha256_file(manifest), "dataset": payload["dataset"],
                "fold": payload.get("fold", 0), "schema_version": 2,
                "preprocessing_version": "fixed-scale-polyphase-v1"}
    payload.update({"schema_version": 2, "bundle_hash": config_hash(identity), **identity})
    if output.exists():
        existing = torch.load(output, map_location="cpu", weights_only=False)
        if existing.get("bundle_hash") != payload["bundle_hash"]:
            raise RuntimeError(f"refusing to overwrite mismatched bundle: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    torch.save(payload, temporary)
    temporary.replace(output)
    return output


def build_cifar_bundle(root: str | Path, manifest: str | Path, output: str | Path) -> Path:
    from torchvision.datasets import CIFAR10
    records = read_manifest(manifest)
    train_source = CIFAR10(str(root), train=True, download=False)
    test_source = CIFAR10(str(root), train=False, download=False)
    split_indices = {"train": [], "validation": []}
    for record in records:
        if record.split in split_indices:
            split_indices[record.split].append(int(record.example_id.rsplit(":", 1)[1]))
    tensors = {}
    source_pixels = torch.from_numpy(train_source.data).permute(0, 3, 1, 2).float().div_(255)
    source_labels = torch.tensor(train_source.targets, dtype=torch.long)
    for split in ("train", "validation"):
        indices = torch.tensor(split_indices[split], dtype=torch.long)
        tensors[f"{split}_x"] = source_pixels[indices]
        tensors[f"{split}_y"] = source_labels[indices]
        tensors[f"{split}_ids"] = [f"cifar10:train:{int(index)}" for index in indices]
    tensors["test_x"] = torch.from_numpy(test_source.data).permute(0, 3, 1, 2).float().div_(255)
    tensors["test_y"] = torch.tensor(test_source.targets, dtype=torch.long)
    tensors["test_ids"] = [f"cifar10:test:{index}" for index in range(len(test_source))]
    tensors["normalization_mean"] = tensors["train_x"].mean(dim=(0, 2, 3))
    tensors["normalization_std"] = tensors["train_x"].std(dim=(0, 2, 3), unbiased=False)
    tensors["normalization_source_ids"] = tensors["train_ids"]
    tensors["certification_indices"] = _balanced_indices(tensors["test_y"], 100)
    return _save_bundle({"dataset": "cifar10", "fold": 0, **tensors}, manifest, output)


def _resolve_audio_path(root: Path, record: ManifestRecord) -> Path:
    candidate = Path(record.source if record.label == 11 and record.source else record.path)
    return candidate if candidate.is_absolute() else root / candidate


def _load_audio_record(root: Path, record: ManifestRecord, dataset: str) -> tuple[torch.Tensor, float, int]:
    path = _resolve_audio_path(root, record)
    if dataset == "speech_commands":
        values, source_rate = decode_wav_fixed_scale(path)
        waveform = torch.from_numpy(decode_pcm16_wav(
            path, 16000, offset=record.offset if record.label == 11 else 0))
        return waveform, float(np.max(np.abs(values), initial=0)), source_rate
    values, source_rate = decode_wav_fixed_scale(path)
    waveform = deterministic_resample(torch.from_numpy(values), source_rate, 16000)
    if len(waveform) < 80000:
        waveform = torch.nn.functional.pad(waveform, (0, 80000 - len(waveform)))
    return waveform[:80000].float(), float(np.max(np.abs(values), initial=0)), source_rate


def build_audio_bundle(dataset: str, root: str | Path, manifest: str | Path,
                       output: str | Path, stats_batch_size: int = 32) -> Path:
    if dataset not in {"speech_commands", "esc50"}:
        raise ValueError(dataset)
    root = Path(root)
    records = read_manifest(manifest)
    payload: dict = {"dataset": dataset, "fold": next((row.fold for row in records if row.split == "test"), 0)}
    for split in ("train", "validation", "test"):
        selected = [row for row in records if row.split == split]
        decoded = [_load_audio_record(root, row, dataset) for row in selected]
        payload[f"{split}_x"] = torch.stack([row[0] for row in decoded])
        payload[f"{split}_y"] = torch.tensor([row.label for row in selected], dtype=torch.long)
        payload[f"{split}_ids"] = [row.example_id for row in selected]
        payload[f"{split}_codec_max_abs"] = [row[1] for row in decoded]
        payload[f"{split}_source_rates"] = [row[2] for row in decoded]
    loader = DataLoader(TensorDataset(payload["train_x"]), batch_size=stats_batch_size, shuffle=False)
    mean, std = estimate_logmel_statistics((batch[0] for batch in loader), LogMelFrontend())
    payload["normalization_mean"], payload["normalization_std"] = mean, std
    payload["normalization_source_ids"] = payload["train_ids"]
    per_class = DATASET_SPECS[dataset]["cert_per_class"]
    payload["certification_indices"] = _balanced_indices(payload["test_y"], per_class)
    return _save_bundle(payload, manifest, output)
