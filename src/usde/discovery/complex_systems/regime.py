"""Module 31: Regime Discovery Engine.

Algorithms
----------
``gaussian_hmm``               Gaussian hidden Markov model (diagonal covariances, Baum-Welch EM
                               implemented in numpy, several restarts); the number of regimes is
                               chosen by BIC over K = 1..K_max. Viterbi decoding gives the regime
                               sequence; posteriors give per-time ambiguity; expected regime
                               durations are 1 / (1 - a_kk).
``change_point_segmentation``  PELT exact penalised segmentation (mean or mean+variance changes,
                               BIC-type penalty); segments are regime episodes, and episodes with
                               similar Gaussian parameters are grouped into recurring regimes by
                               a 1-D Gaussian mixture on segment means (BIC).
``rolling_gmm``                Rolling-window features (mean and standard deviation) clustered by a
                               Gaussian mixture with BIC-selected number of components.

Assumptions and limitations
---------------------------
Regimes are statistical states of a model, not established physical phases. The HMM assumes
first-order Markov switching and Gaussian emissions; heavy tails or trends can be fitted with
spurious extra states. EM reaches local optima only. Change-point segmentation assumes
independent noise within segments; autocorrelation causes over-segmentation. Rolling windows
blur regime boundaries by up to one window length.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    ResourceRequirements,
    UncertaintyEstimate,
    UncertaintyKind,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.discovery.patterns._common import (
    cap,
    claim,
    data_matrix,
    ev,
    inconclusive,
    ordered_frame,
    series,
    viz,
)
from usde.discovery.patterns._hmm import dwell_times, select_hmm
from usde.discovery.patterns.temporal import detect_change_points

_ASSUME = ["observations are evenly spaced and in time order"]


def _gmm_bic(X: np.ndarray, kmax: int, seed: int) -> tuple[int, dict[int, float], GaussianMixture]:
    fits = {}
    bics = {}
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed, reg_covar=1e-6).fit(X)
        fits[k], bics[k] = g, float(g.bic(X))
    k = min(bics, key=bics.get)
    return k, bics, fits[k]


class RegimeDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="regime_discovery",
        number=31,
        name="Regime Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Identifies distinct dynamical regimes in time series and the switches between them: hidden Markov "
                    "regimes, change-point episodes and rolling-feature clusters.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series"],
        algorithms=[
            algo("gaussian_hmm", "Gaussian hidden Markov regimes", "Baum-Welch EM, BIC over the number of regimes, Viterbi "
                 "decoding.", references=["Hamilton (1989) Econometrica 57:357", "Rabiner (1989) Proc. IEEE 77:257",
                                         "Schwarz (1978) Ann. Stat. 6:461"],
                 parameters={"max_states": {"type": "int", "default": 4}, "n_restarts": {"type": "int", "default": 3}},
                 limitations=["local optima", "diagonal Gaussian emissions", "n <= 20000"]),
            algo("change_point_segmentation", "Change-point regime episodes", "PELT segmentation; segments grouped into "
                 "recurring regimes by a Gaussian mixture on segment means.",
                 references=["Killick, Fearnhead & Eckley (2012) JASA 107:1590"],
                 parameters={"model": {"type": "str", "default": "meanvar"}, "min_size": {"type": "int", "default": "max(5, n/100)"},
                             "penalty": {"type": "float", "default": "c*log(n)"}},
                 limitations=["piecewise-constant segments", "within-segment independence"]),
            algo("rolling_gmm", "Rolling-feature Gaussian mixture", "Rolling mean/std features clustered by a BIC-selected "
                 "Gaussian mixture.", ModuleStatus.EXPERIMENTAL,
                 references=["McLachlan & Peel (2000) Finite Mixture Models"],
                 parameters={"window": {"type": "int", "default": "max(10, n/50)"}, "max_states": {"type": "int", "default": 4}},
                 limitations=["overlapping windows are strongly dependent; BIC over-selects components",
                              "boundaries blurred by the window length"]),
        ],
        input_schema={"target_variables": "series column(s)", "feature_variables": "optional additional series (HMM)",
                      "time_variable": "ordering column"},
        output_claim_types=[ClaimType.REGIME, ClaimType.NULL_RESULT],
        validation_methodology="BIC model selection against the one-regime model; persistence (dwell-time) checks; "
                               "posterior ambiguity; penalised likelihood for change points",
        limitations=["regimes are model states; physical interpretation needs domain knowledge"],
        references=["Hamilton (1994) Time Series Analysis, ch. 22"],
        resources=ResourceRequirements(typical_runtime_s=5),
        visualizations=["regime_sequence", "bic_curve"],
    )

    def _algo_gaussian_hmm(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                           result: DiscoveryResult) -> None:
        f = ordered_frame(request, frame)
        X, names = data_matrix(request, f, min_rows=50, max_rows=20000)
        kmax = config_get(request, "max_states", 4, lo=2, hi=8)
        mu, sd = X.mean(0), X.std(0, ddof=1)
        if np.any(sd == 0):
            raise InputValidationError("constant series cannot be segmented into regimes")
        Z = (X - mu) / sd
        best, fits = select_hmm(Z, kmax, seed=request.random_seed,
                                n_restarts=config_get(request, "n_restarts", 3, lo=1, hi=20),
                                progress=lambda fr, m: ctx.report(0.9 * fr, m))
        bics = {f_.n_states: f_.bic for f_ in fits}
        result.metrics.update(n=len(Z), variables=names, bic_by_states=bics, n_regimes=best.n_states, hmm=best.summary())
        result.visualizations.append(viz("line", "BIC by number of regimes", list(bics), list(bics.values()), "regimes", "BIC"))
        if best.n_states == 1:
            inconclusive(result, "BIC prefers a single regime.", f"No regime switching detected in {', '.join(names)}.",
                         variables=names, assumptions=[*_ASSUME, "Gaussian emissions"], data={"bic_by_states": bics},
                         evidence=[ev("model_selection", f"BIC by number of regimes: {bics}", bics=bics)])
            return
        K = best.n_states
        states = best.states
        means = best.means * sd + mu
        stds = np.sqrt(best.variances) * sd
        dur = 1.0 / np.maximum(1 - np.diag(best.transmat), 1e-12)
        occ = np.bincount(states, minlength=K) / len(states)
        maxpost = best.posteriors.max(axis=1)
        ambiguous = float(np.mean(maxpost < 0.9))
        dwell = dwell_times(states)
        result.metrics.update(regime_means=means, regime_stds=stds, expected_durations=dur, occupancy=occ,
                              fraction_ambiguous=ambiguous, mean_dwell_times=dwell)
        result.visualizations.append(viz("line", "Decoded regime sequence", np.arange(len(states)), states, "time index",
                                         "regime", series=cap(X[:, 0])))
        delta = bics[1] - bics[K]
        support = [ev("model_selection", f"BIC improves by {delta:.1f} from 1 to {K} regimes", supports=True, bics=bics)]
        contra = []
        if np.min(dur) < 2:
            contra.append(ev("persistence", f"shortest expected regime duration {np.min(dur):.2f} steps: switching is nearly "
                             "memoryless, a static mixture may explain the data", supports=False, durations=dur))
        else:
            support.append(ev("persistence", f"expected regime durations {np.round(dur, 1).tolist()} steps", durations=dur))
        status = EpistemicStatus.MODEL_SUPPORTED if not contra else EpistemicStatus.OBSERVED
        desc = "; ".join(f"regime {k}: mean {np.round(means[k], 3).tolist()}, sd {np.round(stds[k], 3).tolist()}, "
                         f"{100 * occ[k]:.0f}% of time" for k in range(K))
        result.summary = f"{K} regimes selected by BIC (ΔBIC={delta:.1f}); {100 * ambiguous:.1f}% of time points ambiguous."
        result.claims.append(claim(
            f"{', '.join(names)} switches between {K} regimes ({desc}).",
            ClaimType.REGIME, status, variables=names,
            assumptions=[*_ASSUME, "first-order Markov switching", "Gaussian emissions with diagonal covariance"],
            limitations=["EM optimum is local", "trends and heavy tails can create spurious regimes",
                         "regimes are statistical states; their physical meaning is not established"],
            falsification=["BIC prefers fewer regimes on new data", "regime parameters differ markedly between halves of the "
                           "record"],
            support=support, contra=contra,
            uncertainty=[UncertaintyEstimate(quantity="fraction of time points with ambiguous regime", kind=UncertaintyKind.MODEL_STRUCTURE,
                                             value=ambiguous, method="smoothed posterior state probabilities (forward-backward); "
                                             "ambiguous = max posterior < 0.9",
                                             interpretation="share of the record whose regime assignment is uncertain under "
                                                            "the fitted model; ignores parameter uncertainty")],
            data={"n_regimes": K, "states": cap(states), "means": means, "stds": stds, "transmat": best.transmat,
                  "expected_durations": dur, "occupancy": occ, "change_indices": cap(np.flatnonzero(np.diff(states)) + 1)},
        ))

    def _algo_change_point_segmentation(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                        result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=30)
        n = len(y)
        model = str(request.configuration.get("model", "meanvar"))
        if model not in ("mean", "meanvar"):
            raise InputValidationError("model must be 'mean' or 'meanvar'")
        min_size = config_get(request, "min_size", max(5, n // 100), lo=2, hi=n // 2)
        pen = request.configuration.get("penalty")
        res = detect_change_points(y, model, None if pen is None else float(pen), min_size, ctx)
        segs = res["segments"]
        cps = res["change_points"]
        result.metrics.update(n=n, change_points=cps, segments=segs, penalty=res["penalty"],
                              within_segment_lag1_acf=res["within_segment_lag1_acf"])
        if abs(res["within_segment_lag1_acf"]) > 0.3:
            result.warnings.append("within-segment autocorrelation > 0.3: episodes may be over-segmented")
        if not cps:
            inconclusive(result, "No change point: one regime.", f"No regime change detected in {name}.", variables=[name],
                         assumptions=[*_ASSUME, "independent Gaussian noise within segments"])
            return
        seg_means = np.array([s["mean"] for s in segs])[:, None]
        labels = np.zeros(len(segs), int)
        n_reg = len(segs)
        if len(segs) >= 3:
            k, _, g = _gmm_bic(seg_means, min(4, len(segs) - 1), request.random_seed)
            labels = g.predict(seg_means)
            order = np.argsort(g.means_[:, 0])
            labels = np.argsort(order)[labels]
            n_reg = k
        else:
            labels = np.arange(len(segs))
        for s, lab in zip(segs, labels, strict=True):
            s["regime"] = int(lab)
        states = np.concatenate([np.full(s["end"] - s["start"], s["regime"]) for s in segs])
        result.metrics.update(n_regimes=n_reg, states=cap(states))
        fitted = np.concatenate([np.full(s["end"] - s["start"], s["mean"]) for s in segs])
        step = max(1, n // 5000)
        result.visualizations.append(viz("line", f"{name} with regime episodes", np.arange(n)[::step], y[::step], "time index",
                                         name, fitted=cap(fitted[::step]), regime=cap(states[::step])))
        result.summary = f"{len(segs)} episodes in {n_reg} recurring regime(s); change points at {cps}."
        result.claims.append(claim(
            f"{name} passes through {len(segs)} regime episodes ({n_reg} distinct regime(s)) separated by change points at "
            f"indices {cps}.",
            ClaimType.REGIME, EpistemicStatus.STATISTICALLY_SUPPORTED if abs(res["within_segment_lag1_acf"]) <= 0.3
            else EpistemicStatus.OBSERVED,
            variables=[name],
            assumptions=[*_ASSUME, "piecewise-constant mean/variance with independent Gaussian noise"],
            limitations=["grouping of episodes into recurring regimes uses segment means only",
                         "change-point locations carry no interval estimate"],
            falsification=["replicate series do not show the same shifts", "a smooth trend model fits as well"],
            support=[ev("model_selection", f"penalised cost {res['cost']:.1f} vs {res['cost_no_change']:.1f} without change",
                        cost=res["cost"], cost_no_change=res["cost_no_change"], penalty=res["penalty"])],
            data={"change_points": cps, "segments": segs, "n_regimes": n_reg},
        ))

    def _algo_rolling_gmm(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                          result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=50)
        n = len(y)
        w = config_get(request, "window", max(10, n // 50), lo=3, hi=n // 3)
        kmax = config_get(request, "max_states", 4, lo=2, hi=8)
        s = pd.Series(y)
        feats = pd.concat([s.rolling(w).mean(), s.rolling(w).std()], axis=1).dropna().to_numpy()
        F = (feats - feats.mean(0)) / np.where(feats.std(0) > 0, feats.std(0), 1)
        # thin to (roughly) non-overlapping windows for BIC, then label every window with the chosen model
        thin = F[:: max(1, w // 2)]
        k, bics, g = _gmm_bic(thin, kmax, request.random_seed)
        result.metrics.update(n=n, window=w, bic_by_k=bics, n_regimes=k)
        result.visualizations.append(viz("line", "BIC by number of mixture components", list(bics), list(bics.values()), "k", "BIC"))
        if k == 1:
            inconclusive(result, "BIC prefers one component for the rolling features.",
                         f"No distinct regimes in the rolling mean/variability of {name}.", variables=[name],
                         assumptions=_ASSUME)
            return
        lab = g.predict(F)
        order = np.argsort(g.means_[:, 0])
        lab = np.argsort(order)[lab]
        states = np.r_[np.full(n - len(lab), -1), lab]
        means = [float(feats[lab == j, 0].mean()) for j in range(k)]
        stds = [float(feats[lab == j, 1].mean()) for j in range(k)]
        result.visualizations.append(viz("line", "Rolling-feature regime", np.arange(n), states, "time index", "regime"))
        result.summary = f"{k} regimes in rolling (window {w}) mean/std features."
        result.claims.append(claim(
            f"{name} alternates between {k} regimes of local level/variability (window {w}): "
            + "; ".join(f"mean≈{m:.3g}, sd≈{sd_:.3g}" for m, sd_ in zip(means, stds, strict=True)) + ".",
            ClaimType.REGIME, EpistemicStatus.OBSERVED, variables=[name],
            assumptions=[*_ASSUME, "regimes last longer than the window"],
            limitations=["overlapping windows are dependent: BIC is approximate even after thinning",
                         "boundaries are blurred by the window length"],
            falsification=["a single Gaussian component describes the rolling features of new data"],
            support=[ev("model_selection", f"BIC selects {k} components on thinned rolling features", bics=bics)],
            data={"n_regimes": k, "window": w, "states": cap(states), "regime_means": means, "regime_sds": stds},
        ))
