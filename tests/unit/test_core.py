"""Unit tests for core building blocks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from usde.core.contracts import (
    ClaimType,
    DiscoveryResult,
    EpistemicStatus,
    InputValidationError,
    RunStatus,
    ScientificClaim,
)
from usde.core.module import sanitize_result
from usde.discovery.mathematics._nullspace import sparse_null_vector
from usde.expressions.dimensions import check_dimensions
from usde.expressions.safe import parse_expression
from usde.inference.derivatives import auto_window, derivative
from usde.registry.modules import get_registry


def test_registry_has_forty_modules_with_honest_status():
    reg = get_registry()
    mods = reg.list()
    assert len(mods) == 40
    assert sorted(m["number"] for m in mods) == list(range(1, 41))
    for m in mods:
        assert m["status"] in {"operational", "experimental", "partial", "planned", "unavailable"}


def test_dataset_store_is_content_addressed_and_immutable(platform):
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    d1 = platform.datasets.add_frame(df, name="x")
    d2 = platform.datasets.add_frame(df, name="x")
    assert d1.content_sha256 == d2.content_sha256
    loaded = platform.datasets.load(d1.id)
    loaded.loc[0, "a"] = 99.0  # caller copies must not affect the stored version
    assert platform.datasets.load(d1.id).loc[0, "a"] == 1.0


def test_dataset_access_level_validated(platform):
    with pytest.raises(InputValidationError):
        platform.datasets.add_frame(pd.DataFrame({"a": [1.0]}), name="x", access="world")


def test_sanitize_result_makes_numpy_json_safe():
    r = DiscoveryResult(run_id="r", module_id="m", algorithm="a", status=RunStatus.SUCCEEDED,
                        metrics={"n": np.int64(3), "x": np.float64(np.nan), "arr": np.arange(3)})
    out = sanitize_result(r)
    assert out.metrics == {"n": 3, "x": None, "arr": [0, 1, 2]}
    out.model_dump_json()


def test_dimensional_analysis():
    ok = check_dimensions(parse_expression("0.5*g*t**2"), {"g": "m/s^2", "t": "s"}, "m")
    assert ok["consistent"]
    bad = check_dimensions(parse_expression("g + t"), {"g": "m/s^2", "t": "s"})
    assert not bad["consistent"]


def test_sparse_null_vector_recovers_noisy_ideal_gas():
    rng = np.random.default_rng(0)
    p, v = rng.uniform(1, 5, 300), rng.uniform(1, 5, 300)
    T = p * v / 2 * (1 + 0.01 * rng.standard_normal(300))
    cols = {"1": np.ones(300), "p": p, "v": v, "T": T, "p2": p * p, "pv": p * v, "Tp": T * p, "v2": v * v, "Tv": T * v, "T2": T * T}
    A = np.column_stack(list(cols.values()))
    A = A / np.sqrt(np.mean(A**2, axis=0))
    sol = sparse_null_vector(A)
    names = list(cols)
    assert sorted(names[i] for i in sol["support"]) == ["T", "pv"]


def test_auto_window_adapts_to_curvature_and_noise():
    t = np.linspace(0, 10, 1000)
    fast = np.sin(20 * t)
    assert auto_window(fast) < auto_window(np.sin(t))  # fast oscillation -> short window (less bias)
    noisy = fast + 0.05 * np.random.default_rng(1).standard_normal(len(t))
    assert auto_window(noisy) >= auto_window(fast)  # noise -> at least as much smoothing
    assert np.sqrt(np.mean((derivative(np.sin(t), t) - np.cos(t)) ** 2)) < 1e-3


def test_principle_checks_positivity():
    from usde.domains.principles import check_claim

    c = ScientificClaim(claim_type=ClaimType.DIFFERENTIAL_EQUATION, statement="dP/dt = 0.6P - 0.06P^2 - 0.1",
                        expression="0.6*P - 0.06*P**2 - 0.1", variables=["P"], data={"equation_for": "P"},
                        epistemic_status=EpistemicStatus.PROPOSED, generated_by_module="test")
    res = {r["principle"]: r for r in check_claim(c, ["positivity_of_populations"], {"nonnegative": ["P"]})}
    assert res["positivity_of_populations"]["satisfied"] is False


def test_cross_domain_skeleton_matches_logistic_forms():
    from usde.discovery.autonomous_science.cross_domain import skeleton

    P, inf = sp.symbols("P infected")
    a = skeleton(0.6 * P - 0.06 * P**2)
    b = skeleton(2.1 * inf - 0.003 * inf**2)
    assert a == b


def test_domain_profiles_load():
    from usde.domains.profiles import get_profile, list_profiles

    ids = {p["id"] for p in list_profiles()}
    assert {"physics", "ecology", "epidemiology", "general"} <= ids
    assert get_profile("ecology").name == "Ecology"
