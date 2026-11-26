"""SALBO: Surrogate Ask-tell Laplace Bayesian Optimizer (SMAC + Laplace-EIC + SAEA)."""

from .acquisition import ExpectedImprovement, PortfolioEI
from .batch import BatchSelector
from .encoding import MixedEncoder
from .optimizer import Optimizer
from .search import AutoSearch, CandidateSearch, ExactSearch, SAEASearch
from .space import (
    ChoiceParam,
    CompoundParam,
    Config,
    FinitePool,
    FloatParam,
    IntParam,
    Parameter,
    SearchSpace,
    canonical_key,
)
from .store import JsonlStore
from .surrogate import (
    INFEASIBLE,
    Infeasible,
    LaplaceFeasibility,
    Observation,
    RandomForestSurrogate,
)

__version__ = "0.1.0"

__all__ = [
    "AutoSearch",
    "BatchSelector",
    "CandidateSearch",
    "ChoiceParam",
    "CompoundParam",
    "Config",
    "ExactSearch",
    "ExpectedImprovement",
    "FinitePool",
    "FloatParam",
    "INFEASIBLE",
    "Infeasible",
    "IntParam",
    "JsonlStore",
    "LaplaceFeasibility",
    "MixedEncoder",
    "Observation",
    "Optimizer",
    "Parameter",
    "PortfolioEI",
    "RandomForestSurrogate",
    "SAEASearch",
    "SearchSpace",
    "__version__",
    "canonical_key",
]
