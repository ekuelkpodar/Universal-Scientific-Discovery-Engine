"""Gaussian hidden Markov model (diagonal covariances) fitted by Baum-Welch EM in numpy.

Used by the latent-structure module (3) and the regime module (31). Scaled forward-backward
recursions keep the computation numerically stable; Viterbi decoding is done in log space.
The number of states is chosen by BIC over K = 1..K_max with several EM restarts per K
(k-means and random initialisations); EM converges only to local optima, so the restart
with the highest log-likelihood is kept.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class HMMFit:
    n_states: int
    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    loglik: float
    n_params: int
    bic: float
    aic: float
    n_iter: int
    converged: bool
    states: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    posteriors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def summary(self) -> dict:
        return {
            "n_states": self.n_states,
            "loglik": self.loglik,
            "bic": self.bic,
            "aic": self.aic,
            "n_params": self.n_params,
            "n_iter": self.n_iter,
            "converged": self.converged,
            "startprob": self.startprob.tolist(),
            "transmat": self.transmat.tolist(),
            "means": self.means.tolist(),
            "variances": self.variances.tolist(),
        }


def _log_emission(X: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    # (n, K)
    diff = X[:, None, :] - means[None, :, :]
    return -0.5 * (np.sum(np.log(2 * np.pi * variances), axis=1)[None, :] + np.sum(diff**2 / variances[None], axis=2))


def _forward_backward(logB: np.ndarray, pi: np.ndarray, A: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n, K = logB.shape
    mx = logB.max(axis=1, keepdims=True)
    B = np.exp(logB - mx)
    alpha = np.empty((n, K))
    c = np.empty(n)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    beta = np.empty((n, K))
    beta[-1] = 1.0
    for t in range(n - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    c = np.maximum(c, 1e-300)
    loglik = float(np.sum(np.log(c)) + np.sum(mx))
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = np.einsum("ti,ij,tj->ij", alpha[:-1], A, (B[1:] * beta[1:]) / c[1:, None])
    return loglik, gamma, xi


def viterbi(logB: np.ndarray, pi: np.ndarray, A: np.ndarray) -> np.ndarray:
    n, K = logB.shape
    logA = np.log(np.maximum(A, 1e-300))
    delta = np.log(np.maximum(pi, 1e-300)) + logB[0]
    psi = np.zeros((n, K), dtype=int)
    for t in range(1, n):
        s = delta[:, None] + logA
        psi[t] = np.argmax(s, axis=0)
        delta = s[psi[t], np.arange(K)] + logB[t]
    path = np.empty(n, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(n - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path


def n_hmm_params(K: int, d: int) -> int:
    return (K - 1) + K * (K - 1) + 2 * K * d


def fit_hmm(X: np.ndarray, K: int, *, seed: int = 0, n_restarts: int = 3, max_iter: int = 100, tol: float = 1e-5) -> HMMFit:
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    rng = np.random.default_rng(seed)
    gvar = X.var(axis=0)
    floor = 1e-3 * np.maximum(gvar, 1e-12)
    best: HMMFit | None = None
    for r in range(n_restarts if K > 1 else 1):
        if r == 0 and K > 1:
            km = KMeans(n_clusters=K, n_init=3, random_state=seed).fit(X)
            means = km.cluster_centers_.copy()
            lab = km.labels_
        else:
            means = X[rng.choice(n, K, replace=False)].copy()
            lab = np.argmin(((X[:, None, :] - means[None]) ** 2).sum(-1), axis=1)
        variances = np.array([X[lab == k].var(axis=0) if np.sum(lab == k) > 1 else gvar for k in range(K)])
        variances = np.maximum(variances, floor)
        A = np.full((K, K), 0.1 / max(K - 1, 1)) + np.eye(K) * (0.9 - 0.1 / max(K - 1, 1)) if K > 1 else np.ones((1, 1))
        pi = np.full(K, 1.0 / K)
        prev = -np.inf
        converged = False
        it = 0
        for it in range(1, max_iter + 1):
            logB = _log_emission(X, means, variances)
            ll, gamma, xi = _forward_backward(logB, pi, A)
            Nk = gamma.sum(axis=0) + 1e-10
            pi = np.maximum(gamma[0], 1e-10)
            pi /= pi.sum()
            A = xi + 1e-10
            A /= A.sum(axis=1, keepdims=True)
            means = (gamma.T @ X) / Nk[:, None]
            variances = np.maximum((gamma.T @ (X**2)) / Nk[:, None] - means**2, floor)
            if ll - prev < tol * n and it > 2:
                converged = True
                break
            prev = ll
        logB = _log_emission(X, means, variances)
        ll, gamma, _ = _forward_backward(logB, pi, A)
        k = n_hmm_params(K, d)
        fit = HMMFit(K, pi, A, means, variances, ll, k, k * np.log(n) - 2 * ll, 2 * k - 2 * ll, it, converged)
        if best is None or fit.loglik > best.loglik:
            fit.states = viterbi(logB, pi, A)
            fit.posteriors = gamma
            best = fit
    assert best is not None
    # canonical order: states sorted by the mean of the first feature
    order = np.argsort(best.means[:, 0])
    inv = np.empty_like(order)
    inv[order] = np.arange(K)
    best.means, best.variances = best.means[order], best.variances[order]
    best.startprob = best.startprob[order]
    best.transmat = best.transmat[np.ix_(order, order)]
    best.states = inv[best.states]
    best.posteriors = best.posteriors[:, order]
    return best


def select_hmm(X: np.ndarray, k_max: int, *, seed: int = 0, n_restarts: int = 3,
               progress: Callable[[float, str], None] | None = None) -> tuple[HMMFit, list[HMMFit]]:
    fits = []
    for K in range(1, k_max + 1):
        if progress is not None:
            progress((K - 1) / k_max, f"HMM with {K} states")
        fits.append(fit_hmm(X, K, seed=seed, n_restarts=n_restarts))
    best = min(fits, key=lambda f: f.bic)
    return best, fits


def dwell_times(states: np.ndarray) -> dict[int, float]:
    out: dict[int, list[int]] = {}
    run = 1
    for i in range(1, len(states) + 1):
        if i < len(states) and states[i] == states[i - 1]:
            run += 1
        else:
            out.setdefault(int(states[i - 1]), []).append(run)
            run = 1
    return {k: float(np.mean(v)) for k, v in out.items()}
