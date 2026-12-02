"""SALBO: Surrogate Ask-tell Laplace Bayesian Optimizer (RF + Laplace-EIC + Niche/MAP-Elites GA)."""

from .acquisition import ExpectedImprovement, PortfolioEI
from .batch import BatchSelector
from .encoding import MixedEncoder
from .niche import NicheArchive, discover_niche_axes, select_scbo_thompson_index
from .optimizer import Optimizer
from .search import AutoSearch, CandidateSearch, ExactSearch, NicheSearch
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

__version__ = "0.2.0"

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
    "NicheArchive",
    "NicheSearch",
    "Observation",
    "Optimizer",
    "Parameter",
    "PortfolioEI",
    "RandomForestSurrogate",
    "SearchSpace",
    "__version__",
    "canonical_key",
    "discover_niche_axes",
    "select_scbo_thompson_index",
]
