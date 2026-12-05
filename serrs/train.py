"""Training the base classifiers with Gaussian noise augmentation, on CPU, CUDA or Trainium.

This follows the paper's training protocol (configs/jobs.json): every training input gets
N(0, sigma^2 I) noise, the learning rate follows a cosine schedule (with optional warm-up), and the
checkpoint with the best smoothed validation accuracy (32 noisy votes per input) is kept.

Differences from the original GPU code, needed for a compiled Neuron graph:
* batches have a fixed size (``drop_last=True`` for training, padding for validation);
* the CIFAR-10 crop/flip augmentation and the training noise are drawn on the host.
Because random numbers are drawn differently, retrained models are statistically equivalent to
the paper's checkpoints but not bit-identical.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .audio import LogMelFrontend
from .device import compile_for
from .models import build_model
from .repro import derive_seed, seed_everything


@dataclass(frozen=True)
class Job:
    dataset: str
    architecture: str
    sigma: float
    model_seed: int
    fold: int
    train: dict

    @classmethod
    def from_dict(cls, row: dict) -> "Job":
        return cls(row["dataset"], row["architecture"], float(row["sigma"]), int(row["model_seed"]),
                   int(row["fold"]), dict(row["train"]))

    @property
    def name(self) -> str:
        fold = f"_fold{self.fold}" if self.dataset == "esc50" else ""
        return f"{self.dataset}{fold}_sigma{self.sigma:g}_seed{self.model_seed}"


def load_jobs(path: str | Path) -> list[Job]:
    return [Job.from_dict(row) for row in json.loads(Path(path).read_text())]


def build_for_job(job: Job, mean: torch.Tensor, std: torch.Tensor, neuron: bool = False) -> nn.Module:
    """``neuron=True`` swaps in the Neuron-friendly STFT (convolution) and GRU (unrolled); the
    parameters are the same, so checkpoints load either way."""
    if job.architecture == "resnet20":
        return build_model("resnet20", mean=mean, std=std)
    frontend = LogMelFrontend(mean, std, backend="conv" if neuron else "stft")
    if job.architecture == "esc50_crnn":
        return build_model("esc50_crnn", frontend=frontend, recurrent="unrolled" if neuron else "torch")
    return build_model(job.architecture, frontend=frontend)


def learning_rate(epoch: int, epochs: int, initial: float, minimum: float, warmup: int) -> float:
    if warmup and epoch < warmup:
        return initial * (epoch + 1) / warmup
    progress = (epoch - warmup + 1) / max(1, epochs - warmup) if warmup else epoch / max(1, epochs - 1)
    return minimum + 0.5 * (initial - minimum) * (1.0 + math.cos(math.pi * progress))


def cifar_augment(inputs: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Four-pixel reflection crop and horizontal flip (host side)."""
    padded = nn.functional.pad(inputs, (4, 4, 4, 4), mode="reflect")
    offsets = torch.randint(0, 9, (len(inputs), 2), generator=generator)
    flips = torch.rand(len(inputs), generator=generator) < 0.5
    out = torch.empty_like(inputs)
    for i, (r, c) in enumerate(offsets.tolist()):
        crop = padded[i, :, r:r + 32, c:c + 32]
        out[i] = crop.flip(-1) if flips[i] else crop
    return out


@torch.no_grad()
def smoothed_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, sigma: float, batch_size: int,
                      device: torch.device, draws: int = 32, seed: int = 2027) -> tuple[float, float]:
    """Majority vote over ``draws`` noisy copies; also the mean noisy cross-entropy."""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    correct, loss_sum, n = 0, 0.0, len(y)
    for start in range(0, n, batch_size):
        bx, by = x[start:start + batch_size], y[start:start + batch_size]
        real = len(by)
        if real < batch_size:  # pad to the compiled shape
            bx = torch.cat([bx, bx[:1].expand(batch_size - real, *bx.shape[1:])])
        votes = None
        for _ in range(draws):
            noisy = bx + sigma * torch.randn(bx.shape, generator=generator)
            logits = model(noisy.to(device)).float().cpu()[:real]
            loss_sum += float(nn.functional.cross_entropy(logits, by, reduction="sum"))
            pred = logits.argmax(1)
            if votes is None:
                votes = torch.zeros(real, logits.shape[1], dtype=torch.long)
            votes[torch.arange(real), pred] += 1
        correct += int((votes.argmax(1) == by).sum())
    return correct / n, loss_sum / (draws * n)


def train(job: Job, bundle_path: str | Path, output: str | Path, device: torch.device,
          epochs: int | None = None, log=print) -> Path:
    """Train one model and save the best checkpoint (same format as the paper's checkpoints)."""
    seed_everything(job.model_seed)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False, mmap=True)
    settings = dict(job.train)
    epochs = epochs or settings["epochs"]
    model = build_for_job(job, bundle["normalization_mean"], bundle["normalization_std"],
                          neuron=device.type == "neuron").to(device)
    if settings["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=settings["lr"], momentum=settings["momentum"],
                                    weight_decay=settings["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    step_model = compile_for(model, device)
    batch = settings["batch_size"]
    data = TensorDataset(bundle["train_x"], bundle["train_y"])
    history, best, best_state = [], None, None
    for epoch in range(1, epochs + 1):
        lr = learning_rate(epoch - 1, epochs, settings["lr"], settings["min_lr"], settings["warmup"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        generator = torch.Generator().manual_seed(derive_seed(job.dataset, job.fold, job.model_seed, job.sigma, epoch))
        loader = DataLoader(data, batch_size=batch, shuffle=True, drop_last=True, generator=generator, num_workers=2)
        model.train()
        t0, loss_sum, seen = time.time(), 0.0, 0
        for bx, by in loader:
            if job.dataset == "cifar10":
                bx = cifar_augment(bx, generator)
            bx = bx + job.sigma * torch.randn(bx.shape, generator=generator)
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(step_model(bx), by)
            loss.backward()
            if settings.get("grad_clip"):
                nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
            optimizer.step()
            loss_sum += loss.detach() * len(by)
            seen += len(by)
        row = {"epoch": epoch, "lr": lr, "train_loss": float(loss_sum) / seen, "seconds": time.time() - t0}
        if epoch % settings["eval_every"] == 0 or epoch == epochs:
            acc, val_loss = smoothed_accuracy(step_model, bundle["validation_x"], bundle["validation_y"], job.sigma,
                                              settings.get("validation_batch_size", batch), device)
            row.update(smoothed_accuracy=acc, noisy_cross_entropy=val_loss)
            key = (-acc, val_loss, epoch)
            if best is None or key < best:
                best, best_state = key, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(row)
        log(json.dumps(row))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema_version": 1, "job": job.__dict__, "selected_epoch": best[2], "history": history,
                "model_state": best_state,
                "preprocessing": {"mean": bundle["normalization_mean"], "std": bundle["normalization_std"]}}, output)
    return output
