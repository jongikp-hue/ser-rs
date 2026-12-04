"""SER-RS evidence and decision rule.

``test_reproduces_paper_verdicts`` replays 25 recorded prediction streams from the paper's
experiments and checks that SER-RS (w=1/2), Restart (w=0) and Pooled-only (w=1) give exactly the
stored claims and forward-pass counts at all three targets.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta

from serrs.evidence import (BELOW, CERTIFIED, cp_lower, decide, log_evidence, mixture_log_evidence)

FIX = Path(__file__).parent / "fixtures"
N0, CAP = 100, 100_000


def _cases():
    cases = json.loads((FIX / "paper_streams.json").read_text())
    packed = np.load(FIX / "paper_streams.npz")["packed"]
    for case, bits in zip(cases, packed):
        case["hits"] = np.unpackbits(bits, bitorder="little")[:CAP]
    return cases


@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"{c['dataset']}-{c['sigma']}-{c['example_id']}")
def test_reproduces_paper_verdicts(case):
    for name, weight in (("ser", 0.5), ("restart", 0.0), ("pooled", 1.0)):
        for ratio in (0.5, 1.0, 1.5):
            verdict = decide(case["selection_hits"], case["hits"], N0, ratio, case["K"], weight=weight)
            claim, cost = case["expected"][f"{name}_{ratio}"]
            assert (verdict.claim, verdict.cost(N0, CAP)) == (claim, cost), (name, ratio)


def test_evidence_matches_numerical_average_over_q():
    tau, s, m = 0.8, 37, 40
    q = np.linspace(0, 1, 400_001)[1:-1]
    ratio = (q / tau) ** s * ((1 - q) / (1 - tau)) ** (m - s)
    up = np.trapezoid(np.where(q >= tau, ratio, 0), q) / (1 - tau)
    down = np.trapezoid(np.where(q <= tau, ratio, 0), q) / tau
    log_up, log_down = log_evidence(s, m, tau)
    assert np.isclose(np.exp(log_up), up, rtol=1e-4) and np.isclose(np.exp(log_down), down, rtol=1e-4)


def test_evidence_starts_at_one():
    up, down = log_evidence(0, 0, 0.7)
    assert np.isclose(up, 0.0) and np.isclose(down, 0.0)


def test_weight_endpoints_are_restart_and_pooled():
    rng = np.random.default_rng(0)
    cum = np.concatenate([[0], np.cumsum(rng.random(500) < 0.9)])
    restart = log_evidence(cum, np.arange(len(cum)), 0.84)
    pooled_up, pooled_down = log_evidence(cum + 90, np.arange(len(cum)) + N0, 0.84)
    for w, (up_ref, down_ref) in ((0.0, restart), (1.0, (pooled_up - np.log(10), pooled_down))):
        up, down = mixture_log_evidence(90, cum, N0, 0.84, 10, weight=w)
        assert np.allclose(up, up_ref) and np.allclose(down, down_ref)


def test_claim_from_selection_samples_alone():
    # 100 of 100 selection hits at tau = Phi(1): SER-RS certifies at t = 0 for K = 10.
    verdict = decide(100, np.ones(10, dtype=int), N0, 1.0, 10)
    assert verdict.claim == CERTIFIED and verdict.stop == 0
    verdict = decide(20, np.zeros(10, dtype=int), N0, 1.0, 10)
    assert verdict.claim == BELOW and verdict.stop == 0


def test_cp_lower_definition():
    assert cp_lower(0, 100, 1e-3) == 0.0
    assert np.isclose(cp_lower(90, 100, 1e-3), beta.ppf(1e-3, 90, 11))
