"""Universal Scientific Discovery Engine (USDE).

A modular platform for discovering patterns, structures, governing equations,
causal mechanisms, invariants and candidate scientific principles from data.

    from usde import DiscoveryEngine
    engine = DiscoveryEngine()
"""

__version__ = "0.1.0"


def __getattr__(name: str):  # lazy import keeps `import usde` cheap
    if name == "DiscoveryEngine":
        from usde.sdk.engine import DiscoveryEngine

        return DiscoveryEngine
    raise AttributeError(name)


__all__ = ["DiscoveryEngine", "__version__"]
