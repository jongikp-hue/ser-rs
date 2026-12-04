"""The sequential runner must agree with the offline rule on the same label sequence."""
import numpy as np
import torch

from serrs.certify import NoisyClassifier, certify
from serrs.evidence import decide


class FakeModel(torch.nn.Module):
    """Class 3 with probability p (driven by the noise itself), otherwise class 0..K-1 at random."""

    def __init__(self, p, k=10):
        super().__init__()
        self.p, self.k = p, k

    def forward(self, x):
        u = torch.special.ndtr(x.flatten(1)[:, 0])           # uniform from the first noise coordinate
        other = (x.flatten(1)[:, 1].abs() * 1e4).long() % self.k
        labels = torch.where(u < self.p, torch.full_like(other, 3), other)
        return torch.nn.functional.one_hot(labels, self.k).float()


def test_runner_matches_offline_rule():
    for p, seed in ((0.97, 1), (0.84, 2), (0.6, 3)):
        clf = NoisyClassifier(FakeModel(p), torch.device("cpu"), batch_size=64)
        x = torch.zeros(4)
        res = certify(clf, x, 1.0, 10, n0=100, cap=3000, ratios=(0.5, 1.0, 1.5),
                      methods=("ser_rs", "restart", "pooled"), seed=seed, full_stream=True)
        for m, w in (("ser_rs", .5), ("restart", 0.), ("pooled", 1.)):
            for r in (0.5, 1.0, 1.5):
                v = decide(res.selection_hits, res.post_hits, 100, r, 10, weight=w)
                assert (v.claim, v.stop) == (res.claims[(m, r)], res.stops[(m, r)]), (p, m, r)


def test_early_stop_counts_whole_batches():
    clf = NoisyClassifier(FakeModel(0.999), torch.device("cpu"), batch_size=64)
    res = certify(clf, torch.zeros(4), 1.0, 10, n0=100, cap=3000, seed=0)
    assert res.claims[("ser_rs", 1.0)] == "Certified"
    assert res.drawn % 64 == 0 and res.drawn >= res.cost("ser_rs", 1.0, 100, 3000)
