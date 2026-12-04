"""Anytime-valid evidence and the SER-RS decision rule.

Notation follows the paper. For a target radius R0 and noise level sigma, tau = Phi(R0 / sigma).
``log_evidence(S, m, tau)`` returns log M^+_m and log M^-_m of Eq. (7): the likelihood ratio of
hit rate q against tau, averaged uniformly over q in [tau, 1] (evidence for p > tau) or over
q in [0, tau] (evidence for p < tau). In closed form this is an incomplete beta function.

SER-RS (Eq. (9)) averages two pieces of evidence for the selected class A:

* pooled evidence  M^s_{n0+t}(A) / d_s   computed from all n0 + t samples, with d_+ = K, d_- = 1;
* restart evidence M^s_{n0:n0+t}(A)      computed from the t post-selection samples only;

with weight ``w`` on the pooled part. ``w = 0`` is Restart, ``w = 1`` is Pooled-only and
``w = 1/2`` is SER-RS. A claim is made the first time the mixture reaches 2 / alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import betaln
from scipy.stats import beta as beta_dist
from scipy.stats import norm

CERTIFIED = "Certified"
BELOW = "Below Target"
UNDECIDED = "Undecided"


def target_tau(radius_ratio: float) -> float:
    """tau = Phi(R0 / sigma) for a target radius R0 = radius_ratio * sigma."""
    return float(norm.cdf(radius_ratio))


def log_evidence(successes, trials, tau: float):
    """log M^+_m and log M^-_m (Eq. (7)) for hit count S_m in m trials; vectorised."""
    s = np.asarray(successes, dtype=float)
    m = np.asarray(trials, dtype=float)
    base = betaln(s + 1, m - s + 1) - s * np.log(tau) - (m - s) * np.log1p(-tau)
    with np.errstate(divide="ignore"):
        upper = base + beta_dist.logsf(tau, s + 1, m - s + 1) - np.log1p(-tau)
        lower = base + beta_dist.logcdf(tau, s + 1, m - s + 1) - np.log(tau)
    return upper, lower


def _mix(log_pooled, log_restart, weight: float):
    if weight == 0.0:
        return log_restart
    if weight == 1.0:
        return log_pooled
    return np.logaddexp(np.log(weight) + log_pooled, np.log1p(-weight) + log_restart)


def mixture_log_evidence(selection_hits: int, post_hits_cumsum, n0: int, tau: float,
                         num_classes: int, weight: float = 0.5):
    """log Q^+_t and log Q^-_t for t = 0..len(post_hits_cumsum)-1.

    ``post_hits_cumsum[t]`` is the number of hits of A among the first t post-selection samples
    (so ``post_hits_cumsum[0] == 0``).
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must lie in [0, 1]")
    cum = np.asarray(post_hits_cumsum, dtype=np.int64)
    t = np.arange(len(cum))
    restart_up, restart_down = log_evidence(cum, t, tau)
    pooled_up, pooled_down = log_evidence(cum + selection_hits, t + n0, tau)
    pooled_up = pooled_up - np.log(num_classes)  # d_+ = K ; d_- = 1
    return _mix(pooled_up, restart_up, weight), _mix(pooled_down, restart_down, weight)


@dataclass(frozen=True)
class Verdict:
    claim: str          # CERTIFIED, BELOW or UNDECIDED
    stop: int | None    # post-selection sample index t at which the claim is made (None: no claim)

    def cost(self, n0: int, cap: int) -> int:
        """Forward passes charged to the decision: n0 + t, or n0 + cap without a claim."""
        return n0 + (cap if self.stop is None else self.stop)


def first_verdict(log_up, log_down, alpha: float, offset: int = 0) -> Verdict:
    """First index at which either evidence reaches 2 / alpha (Certified wins ties)."""
    level = np.log(2.0 / alpha)
    up = np.flatnonzero(np.asarray(log_up) >= level)
    down = np.flatnonzero(np.asarray(log_down) >= level)
    t_up = int(up[0]) if len(up) else None
    t_down = int(down[0]) if len(down) else None
    if t_up is None and t_down is None:
        return Verdict(UNDECIDED, None)
    if t_down is None or (t_up is not None and t_up <= t_down):
        return Verdict(CERTIFIED, offset + t_up)
    return Verdict(BELOW, offset + t_down)


def decide(selection_hits: int, post_hits, n0: int, radius_ratio: float, num_classes: int,
           alpha: float = 1e-3, weight: float = 0.5) -> Verdict:
    """SER-RS (weight 1/2), Restart (0) or Pooled-only (1) on a full recorded hit sequence."""
    cum = np.concatenate([[0], np.cumsum(np.asarray(post_hits, dtype=np.int64))])
    up, down = mixture_log_evidence(selection_hits, cum, n0, target_tau(radius_ratio), num_classes, weight)
    return first_verdict(up, down, alpha)


def cp_lower(successes: int, trials: int, alpha: float) -> float:
    """One-sided Clopper-Pearson lower bound: the alpha-quantile of Beta(S, n-S+1); 0 if S = 0."""
    if successes == 0:
        return 0.0
    return float(beta_dist.ppf(alpha, successes, trials - successes + 1))


def cp_decide(successes: int, trials: int, radius_ratio: float, alpha: float = 1e-3) -> str:
    """The CP procedure at a fixed target: Certified iff the CP lower bound reaches tau."""
    return CERTIFIED if cp_lower(successes, trials, alpha) >= target_tau(radius_ratio) else "Not Certified"


def anytime_lower(successes: int, trials: int, alpha: float) -> float:
    """Lower endpoint of {tau : M^+_m(tau) < 1/alpha}, the bound implied by inverting M^+ (Sec. 6)."""
    target = np.log(1.0 / alpha)
    lo, hi = 1e-12, (successes / trials if successes < trials else 1 - 1e-12)
    if log_evidence(successes, trials, lo)[0] < target:
        return 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if log_evidence(successes, trials, mid)[0] >= target:
            lo = mid
        else:
            hi = mid
    return lo
