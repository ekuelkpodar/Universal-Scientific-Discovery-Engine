"""Pattern-oriented modelling (POM): calibrate competing mechanisms on several patterns at once,
reject inadequate ones and test the survivors on independent validation patterns."""

from .distances import DISTANCES, distance
from .extractors import EXTRACTORS, extract
from .runner import check_independence, run_pom_experiment
from .specs import CandidateSpec, PatternSpec, POMExperimentSpec, PriorSpec

__all__ = [
    "DISTANCES", "EXTRACTORS", "CandidateSpec", "POMExperimentSpec", "PatternSpec", "PriorSpec",
    "check_independence", "distance", "extract", "run_pom_experiment",
]
