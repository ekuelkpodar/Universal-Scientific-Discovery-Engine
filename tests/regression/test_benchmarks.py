"""Benchmark regression: every recovery benchmark recovers its ground truth and every negative control stays negative.

Quick mode runs one seed at the first noise level and skips benchmarks marked slow; the full matrix is
``usde benchmark run`` (recorded in docs/IMPLEMENTATION_STATUS.md).
"""

from __future__ import annotations

import pytest

from usde.benchmarks.runner import run_suite
from usde.benchmarks.suite import BENCHMARKS


def test_benchmark_catalogue_separates_truth():
    ids = [b.id for b in BENCHMARKS]
    assert len(ids) == len(set(ids)) >= 30
    assert sum(b.negative for b in BENCHMARKS) >= 8


@pytest.mark.parametrize("bid", [b.id for b in BENCHMARKS if not b.slow])
def test_benchmark_quick(bid):
    rep = run_suite([bid], quick=True, seeds=[0])
    cells = [c for c in rep["cells"] if c["outcome"] != "skipped"]
    assert cells, f"{bid}: no runnable cell (module planned/unavailable?)"
    bad = [c for c in cells if c["outcome"] != "pass"]
    assert not bad, bad
