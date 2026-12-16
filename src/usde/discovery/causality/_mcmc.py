"""Private MCMC helpers: adaptive random-walk Metropolis and convergence diagnostics.

* Random-walk Metropolis with a Gaussian proposal whose covariance is adapted during warm-up only
  (Haario et al. 2001 style, scaled by 2.38^2/d), so the post-warm-up chain is a valid
  time-homogeneous Markov chain.
* Split-R-hat with rank normalisation is not used; we compute the classic split-R-hat
  (Gelman et al., BDA3 §11.4) and the effective sample size with Geyer's initial monotone
  sequence estimator over all chains (BDA3 §11.5).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def rw_metropolis(logp: Callable[[np.ndarray], float], x0: np.ndarray, n_warmup: int, n_samples: int,
                  rng: np.random.Generator, init_scale: np.ndarray, report: Callable[[float], None] | None = None
                  ) -> tuple[np.ndarray, float]:
    d = len(x0)
    x = np.asarray(x0, float).copy()
    lp = logp(x)
    if not np.isfinite(lp):
        raise ValueError("initial point has zero posterior density")
    cov = np.diag(np.asarray(init_scale, float) ** 2)
    scale = 2.38 ** 2 / d
    chol = np.linalg.cholesky(scale * cov + 1e-12 * np.eye(d))
    out = np.empty((n_samples, d))
    hist = []
    accepted = 0
    log_s = 0.0
    total = n_warmup + n_samples
    for it in range(total):
        prop = x + np.exp(log_s) * (chol @ rng.standard_normal(d))
        lpp = logp(prop)
        acc = np.isfinite(lpp) and np.log(rng.uniform()) < lpp - lp
        if acc:
            x, lp = prop, lpp
        if it < n_warmup:
            # Robbins-Monro step on the global scale towards ~0.3 acceptance
            log_s += (float(acc) - 0.3) / np.sqrt(it + 1)
            hist.append(x.copy())
            if it >= 200 and it % 100 == 0:
                H = np.asarray(hist[len(hist) // 2:])
                c = np.cov(H, rowvar=False).reshape(d, d)
                if np.all(np.isfinite(c)) and np.all(np.diag(c) > 0):
                    chol = np.linalg.cholesky(scale * c + 1e-10 * np.eye(d))
                    log_s = 0.0
        else:
            accepted += int(acc)
            out[it - n_warmup] = x
        if report is not None and it % 500 == 0:
            report(it / total)
    return out, accepted / max(n_samples, 1)


def split_rhat(chains: np.ndarray) -> float:
    """chains: (m, n) draws of one scalar. Classic split-R-hat."""
    m, n = chains.shape
    half = n // 2
    s = np.vstack([chains[:, :half], chains[:, half: 2 * half]])
    nn = s.shape[1]
    means = s.mean(axis=1)
    W = s.var(axis=1, ddof=1).mean()
    B = nn * means.var(ddof=1)
    var_plus = (nn - 1) / nn * W + B / nn
    return float(np.sqrt(var_plus / W)) if W > 0 else float("nan")


def ess(chains: np.ndarray) -> float:
    """Effective sample size across chains with Geyer's initial monotone sequence."""
    m, n = chains.shape
    x = chains - chains.mean(axis=1, keepdims=True)
    var = chains.var(axis=1, ddof=1).mean()
    if var <= 0:
        return float("nan")
    f = np.fft.rfft(x, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    W = acov[:, 0].mean() * n / (n - 1)
    B = n * chains.mean(axis=1).var(ddof=1) if m > 1 else 0.0
    var_plus = (n - 1) / n * W + B / n
    rho = 1 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    # Geyer: sum of consecutive pairs while positive, enforced monotone
    pairs = []
    t = 0
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p <= 0:
            break
        pairs.append(p)
        t += 2
    pairs = np.minimum.accumulate(np.asarray(pairs)) if pairs else np.asarray([1.0])
    tau = -1 + 2 * float(np.sum(pairs))
    return float(m * n / max(tau, 1e-12))
