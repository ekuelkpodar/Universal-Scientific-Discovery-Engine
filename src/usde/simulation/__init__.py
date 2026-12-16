"""Local simulation backend: a registry of validated scientific models (ODE, PDE, network,
stochastic and agent-based) used by the API, pattern-oriented modelling, simulation-based
inference and mechanism discovery."""

from .base import Parameter, SimulationError, SimulationModel
from .registry import get_model, list_models, model_ids

__all__ = ["Parameter", "SimulationError", "SimulationModel", "get_model", "list_models", "model_ids"]
