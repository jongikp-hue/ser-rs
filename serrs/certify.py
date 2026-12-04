"""Sequential certification with SER-RS on any device.

Noise is drawn on the host from a per-input ``torch.Generator``, so a given seed produces the same
noisy inputs on CPU, GPU and Trainium; only the classifier runs on the accelerator. Every batch has
the same shape (the last one is padded), which Neuron needs for a single compiled graph.

``certify`` runs SER-RS and, on the same samples, any other weights (Restart ``w=0``, Pooled-only
``w=1``) and targets, and stops as soon as every (weight, target) pair has made its claim or the
budget is spent. Costs are reported in two ways:

* ``cost``  - forward passes charged to the decision, n0 + t, as in the paper;
* ``drawn`` - forward passes actually run, which also include the rest of the last batch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .evidence import CERTIFIED, UNDECIDED, log_evidence, target_tau

WEIGHTS = {"ser_rs": 0.5, "restart": 0.0, "pooled": 1.0}


class NoisyClassifier:
    """Predicted labels of Gaussian-noisy copies of an input, computed in fixed-size batches."""

    def __init__(self, model: torch.nn.Module, device: torch.device, batch_size: int):
        self.model = model
        self.device = device
        self.batch_size = batch_size

    @torch.no_grad()
    def batch(self, x: torch.Tensor, sigma: float, generator: torch.Generator) -> np.ndarray:
        noise = torch.randn((self.batch_size,) + tuple(x.shape), generator=generator, dtype=torch.float32)
        return self.model((x.unsqueeze(0) + sigma * noise).to(self.device)).argmax(1).cpu().numpy()


class LabelStream:
    """One input's noisy labels in order; batches are computed only when needed.

    The first n0 labels are the selection samples and the rest are post-selection samples, so
    the remainder of the batch that contains the selection samples is not wasted.
    """

    def __init__(self, classifier: NoisyClassifier, x: torch.Tensor, sigma: float, seed: int):
        self.classifier, self.x, self.sigma = classifier, x, sigma
        self.generator = torch.Generator().manual_seed(seed)
        self.buffer = np.zeros(0, dtype=np.int64)
        self.drawn = 0  # forward passes run so far

    def take(self, count: int) -> np.ndarray:
        while len(self.buffer) < count:
            self.buffer = np.concatenate([self.buffer, self.classifier.batch(self.x, self.sigma, self.generator)])
            self.drawn += self.classifier.batch_size
        out, self.buffer = self.buffer[:count], self.buffer[count:]
        return out


@dataclass
class Result:
    candidate: int
    selection_hits: int
    claims: dict = field(default_factory=dict)   # (method, ratio) -> claim
    stops: dict = field(default_factory=dict)    # (method, ratio) -> t or None
    drawn: int = 0                               # forward passes actually run, incl. batch remainder

    def cost(self, method: str, ratio: float, n0: int, cap: int) -> int:
        t = self.stops[(method, ratio)]
        return n0 + (cap if t is None else t)


def _log_q(selection_hits, s, t, n0, tau, num_classes, weight):
    restart_up, restart_down = log_evidence(s, t, tau)
    pooled_up, pooled_down = log_evidence(s + selection_hits, t + n0, tau)
    pooled_up = pooled_up - np.log(num_classes)
    if weight == 0.0:
        return restart_up, restart_down
    if weight == 1.0:
        return pooled_up, pooled_down
    lw, l1w = np.log(weight), np.log1p(-weight)
    return np.logaddexp(lw + pooled_up, l1w + restart_up), np.logaddexp(lw + pooled_down, l1w + restart_down)


def certify(classifier: NoisyClassifier, x: torch.Tensor, sigma: float, num_classes: int, *,
            n0: int = 100, cap: int = 100_000, alpha: float = 1e-3,
            ratios=(1.0,), methods=("ser_rs",), seed: int = 0, full_stream: bool = False) -> Result:
    """Certify one input. ``full_stream=True`` keeps sampling to the cap (needed for the CP baseline)."""
    stream = LabelStream(classifier, x, sigma, seed)
    selection = stream.take(n0)
    counts = np.bincount(selection, minlength=num_classes)
    candidate = int(counts.argmax())                     # ties broken by the lowest class index
    c = int(counts[candidate])
    result = Result(candidate, c)
    level = np.log(2.0 / alpha)
    pending = {(m, r) for m in methods for r in ratios}

    def check(s, t):
        for (m, r) in sorted(pending):
            up, down = _log_q(c, s, t, n0, target_tau(r), num_classes, WEIGHTS[m])
            hit_up, hit_down = np.flatnonzero(up >= level), np.flatnonzero(down >= level)
            first_up = hit_up[0] if len(hit_up) else None
            first_down = hit_down[0] if len(hit_down) else None
            if first_up is None and first_down is None:
                continue
            if first_down is None or (first_up is not None and first_up <= first_down):
                result.claims[(m, r)], result.stops[(m, r)] = CERTIFIED, int(t[first_up])
            else:
                result.claims[(m, r)], result.stops[(m, r)] = "Below Target", int(t[first_down])
            pending.discard((m, r))

    check(np.array([0]), np.array([0]))                  # t = 0: selection samples alone
    hits_so_far, t_so_far, post_hits = 0, 0, []
    while (pending or full_stream) and t_so_far < cap:
        # use what is already computed, otherwise one more batch
        count = min(len(stream.buffer) or classifier.batch_size, cap - t_so_far)
        hits = (stream.take(count) == candidate).astype(np.int64)
        s = hits_so_far + np.cumsum(hits)
        t = t_so_far + np.arange(1, len(hits) + 1)
        if pending:
            check(s, t)
        if full_stream:
            post_hits.append(hits)
        hits_so_far, t_so_far = int(s[-1]), int(t[-1])
    for key in pending:
        result.claims[key], result.stops[key] = UNDECIDED, None
    result.drawn = stream.drawn
    if full_stream:
        result.post_hits = np.concatenate(post_hits)
    return result
