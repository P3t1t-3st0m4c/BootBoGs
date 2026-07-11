from __future__ import annotations

from .base import (BootstrapResults, CategoricalParam, FloatParam, IntParam,
                   Param, Replicate, SearchSpace)
from .bootstrap import Bootstrap, IIDBootstrap, NBBBootstrap, UnitBootstrap
from .core import BootBoGS, BootBoGsTS, BootBoGsBase
from .errors import (BootBoGsError, EmptySearchSpaceError, InvalidParamError,
                     ModelNotBuiltError)
from .filters import Filter, ICFilter, MADFilter
from .models import Model
from .preprocessing import BasePreprocessing, TSPreprocessing, Preprocessing
from .scorers import AUC, F2_Score, RMSE, S_Score, Scorer

__all__ = [
    "BootBoGsTS",
    "BootBoGS",
    "BootBoGsBase",
    "FloatParam",
    "IntParam",
    "CategoricalParam",
    "Param",
    "SearchSpace",
    "Replicate",
    "BootstrapResults",
    "Bootstrap",
    "UnitBootstrap",
    "IIDBootstrap",
    "NBBBootstrap",
    "Scorer",
    "S_Score",
    "RMSE",
    "AUC",
    "F2_Score",
    "Filter",
    "MADFilter",
    "ICFilter",
    "Preprocessing",
    "TSPreprocessing",
    "BasePreprocessing",
    "Model",
    "BootBoGsError",
    "EmptySearchSpaceError",
    "ModelNotBuiltError",
    "InvalidParamError",
]

try:
    from .models import KerasModelAdapter as KerasModelAdapter
except ImportError:
    pass
else:
    __all__.append("KerasModelAdapter")

try:
    from .models import SklearnAdapter as SklearnAdapter
except ImportError:
    pass
else:
    __all__.append("SklearnAdapter")
