from __future__ import annotations

import itertools
import logging
from typing import Callable, Dict, Generic, List, Mapping, TYPE_CHECKING

import optuna
from numpy.typing import ArrayLike
from optuna.study import StudyDirection

from .base import (BootstrapResults, CategoricalParam, D, FloatParam, IntParam,
                   Param, T, SearchSpace, objectiveInput)
from .bootstrap import Bootstrap, IIDBootstrap, UnitBootstrap
from .errors import EmptySearchSpaceError, InvalidParamError
from .filters import Filter, MADFilter
from .models import Model
from .preprocessing import BasePreprocessing, TSPreprocessing, Preprocessing
from .scorers import S_Score, Scorer

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger("bootbogs")

class BootBoGsBase(Generic[D]):
    """
    Main BootBoGs class. This is a generic class that can be used for any data type D, as long as the appropriate preprocessing and bootstrap methods are provided.   
    
    The class implements the two-phase BootBoGs algorithm:   
        - Phase 1: Bootstrap resampling and hyperparameter optimization using Optuna.  
        - Phase 2: Reduced grid search over the best configurations found in Phase 1.  
        
    The class is designed to be flexible and extensible, allowing users to plug in different models, scorers, filters, and search spaces as needed.  
    
    Args:
        model: 
            An instance of a model that implements the Model protocol.  
             
        preprocessing: 
            An instance of a preprocessing class that implements the Preprocessing protocol.  
            
        bootstrap: 
            An instance of a bootstrap class that implements the Bootstrap protocol.  
            
        scorer: 
            An instance of a scorer class that implements the Scorer protocol.  
            
        filter: 
            An instance of a filter class that implements the Filter protocol.  
            
        search_space: 
            A mapping of hyperparameter names to their corresponding Param instances.  
            
        n_bootstrap: 
            The number of bootstrap samples to generate in Phase 1.  
            
        n_trials: 
            The number of trials to run for each bootstrap sample in Phase 1.  
    
        **kwargs:
            - objective: Optional custom objective function for Optuna trials. If not provided, the default
                objective function will be used, which scores the model on the validation set using the provided scorer.
            - sampler: Optional custom Optuna sampler. If not provided, the default TPE sampler will be used.
            - callbacks: Optional list of Optuna callbacks to be called after each trial. If not provided, no callbacks will be used.
    
    Attributes:
        best_params_:
            The best hyperparameter configuration found after Phase 2.
        best_value_:
            The best score achieved by the best hyperparameter configuration after Phase 2.
        reduced_grid_size_:
            The number of unique configurations in the reduced grid after Phase 1 filtering.
    """
    
    def __init__(self, *,
                 model: Model,
                 preprocessing: Preprocessing[D],
                 bootstrap: Bootstrap[D],
                 scorer: Scorer,
                 filter: Filter,
                 search_space: SearchSpace | Mapping[str, Param],
                 n_bootstrap: int = 20,
                 n_trials: int = 10,
                 **kwargs) -> None:
        
        self.model = model
        self.preprocessing = preprocessing
        self.bootstrap = bootstrap
        self.scorer = scorer
        self.filter = filter
        self.search_space = (search_space if isinstance(search_space, SearchSpace)
                             else SearchSpace(search_space))
        self.n_bootstrap = n_bootstrap
        self.n_trials = n_trials
        self.objective = self._objective
        self.sampler = optuna.samplers.TPESampler

        if (objective := kwargs.get("objective")) is not None:
            self.objective = objective
        if (sampler := kwargs.get("sampler")) is not None:
            self.sampler = sampler
        self.callbacks = kwargs.get("callbacks")
        
    def _suggest(self, trial: optuna.Trial, name: str, spec: Param):
        """
        Suggest a hyperparameter value for the given name and specification using the provided Optuna trial.
        
        Args:
            trial: An Optuna trial object used to suggest hyperparameter values.
            name: The name of the hyperparameter to suggest.
            spec: The specification of the hyperparameter, which can be a FloatParam, IntParam, or CategoricalParam.
            
        Returns:
            The suggested hyperparameter value, which can be a float, int, or categorical choice depending on the specification.
            
        Raises:
            InvalidParamError: If the specification is not one of FloatParam, IntParam, or CategoricalParam.
        """
        
        match spec:
            case CategoricalParam(choices):
                return trial.suggest_categorical(name, choices)
            case IntParam(low, high, log):
                return trial.suggest_int(name, low, high, log=log)
            case FloatParam(low, high, log):
                return trial.suggest_float(name, low, high, log=log)
            case _:
                raise InvalidParamError(name, spec)

    def _suggest_from_space(self, trial: optuna.Trial) -> Dict[str, T]:
        """
        Suggest hyperparameter values for all parameters in the search space, including replicated parameters, using the provided Optuna trial.  
        A SearchSpace must be defined to support replication.  
        
        The method will raise a TypeError if the search_space is not an instance of SearchSpace.
        
        Args:
            trial: An Optuna trial object used to suggest hyperparameter values.
        
        Returns:
            A dictionary mapping hyperparameter names to their suggested values, including replicated parameters.
        
        Raises:
            TypeError: If the search_space is not an instance of SearchSpace, which is required to support replication of parameters.
        """
        
        if not isinstance(self.search_space, SearchSpace):
            raise TypeError("search_space must be an instance of SearchSpace to support replication")
        
        params = {name: self._suggest(trial, name, spec)
                  for name, spec in self.search_space.items()}
        for dep in self.search_space.deps:
            for i in range(int(params[dep.by])):
                key = f"{dep.child}_{i}"
                params[key] = self._suggest(trial, key, dep.param)
        return params

    def _score_config(self, params: Dict[str, T], data: objectiveInput) -> float:
        (X_train, y_train), (X_val, y_val) = data
        
        self.model.build(params)
        self.model.fit(X_train, y_train)
        
        return self.scorer.score(y_val, self.model.predict(X_val))

    def _objective(self, trial: optuna.Trial, data: objectiveInput) -> float:
        return self._score_config(self._suggest_from_space(trial), data)

    def _reduce_space(self, results: List[BootstrapResults]) -> List[Dict[str, T]]:
        """
        Phase 2 setup: shrink the searched configurations to the reduced grid.

        The filter is applied to the per-replicate best configurations; the survivors are grouped by their set of parameter names, and within each group the Cartesian product of the (canonicalised) surviving values is enumerated, de-duplicated across groups.

        Args:
            results: The per-bootstrap best configurations collected in Phase 1.

        Returns:
            The list of unique configurations forming the reduced grid.

        Raises:
            EmptySearchSpaceError: If the filter discards every configuration, or the reduced grid ends up empty.
        """

        filtered = self.filter.apply(results)
        if not filtered:
            raise EmptySearchSpaceError()

        def _canonical(key: str, val) -> T:
            spec = self.search_space.spec_of(key)
            if isinstance(spec, IntParam):
                return int(val)
            if isinstance(spec, FloatParam):
                return round(float(val), 12)
            return val

        groups: Dict[frozenset, List[Dict[str, T]]] = {}
        for res in filtered:
            groups.setdefault(frozenset(res.best_params), []).append(res.best_params)

        configs: List[Dict[str, T]] = []
        seen = set()
        for keys, members in groups.items():
            axes = {k: sorted({_canonical(k, m[k]) for m in members}) for k in keys}
            names = list(axes)
            for combo in itertools.product(*(axes[n] for n in names)):
                cfg = dict(zip(names, combo))
                sig = tuple(sorted(cfg.items()))
                if sig not in seen:
                    seen.add(sig)
                    configs.append(cfg)

        if not configs:
            raise EmptySearchSpaceError()
        return configs

    def fit(self, train: D, val: D, seed: int = 42):
        """
        Fit the BootBoGs model to the training data and evaluate on the validation data.
        
        Args:
            train: The training data of type D, which can be any data structure that the preprocessing and bootstrap methods can handle.
            val: The validation data of type D.
            seed: An integer seed for reproducibility of the bootstrap and optimization process. Default is 42.
            
        Returns:
            self: The fitted BootBoGsBase instance with the best parameters and best value attributes set.
        """
        
        results: List[BootstrapResults] = []
        bootstrap_gen = self.bootstrap(train)

        for index in range(self.n_bootstrap):
            data = self.preprocessing(*next(bootstrap_gen))
            study = optuna.create_study(
                direction=self.scorer.direction,
                sampler=self.sampler(seed=seed + index),
            )
            study.optimize(lambda t: self.objective(t, data), self.n_trials,
                           callbacks=self.callbacks)
            logger.info("phase 1: bootstrap %d/%d best=%.4f",
                        index + 1, self.n_bootstrap, study.best_value)
            results.append(BootstrapResults(index, study.best_value, study.best_params))

        bootstrap_gen.close()

        configs = self._reduce_space(results)
        self.reduced_grid_size_ = len(configs)
        logger.info("phase 2: reduced grid = %d configs", len(configs))
        grid_data = self.preprocessing(train, val)

        maximize = self.scorer.direction == StudyDirection.MAXIMIZE
        best_params, best_value = None, None
        for cfg in configs:
            score = self._score_config(cfg, grid_data)
            if best_value is None or (score > best_value if maximize else score < best_value):
                best_params, best_value = cfg, score

        self.best_params_ = best_params
        self.best_value_ = best_value
        return self


def BootBoGsTS(model: Model, feature_cols, *, y_col: str = "RUL",
               unit_col: str = "Unit", time_col: str = "Cycle", seq_len: int = 35,
               transform: Callable[[pd.DataFrame, list], list] | None = None,
               scorer: Scorer | None = None, filter: Filter | None = None,
               search_space: Mapping[str, Param] | None = None,
               n_bootstrap: int = 10, n_trials: int = 20, **kw) -> BootBoGsBase[pd.DataFrame]:
    """
    BootBoGs-TS preset: unit-level bootstrap + sliding windows.
    
    This preset is designed for time series data where the goal is to predict a target variable (e.g., RUL) based on features over time.  
    It uses a unit-level bootstrap to resample entire units (e.g., engines, machines) and applies sliding windows to create sequences of features for model training.
    
    Args:
        model: An instance of a model that implements the Model protocol.
        feature_cols: List of feature column names to be used for model training.
        y_col: 
            Name of the target variable column.  
            Default is "RUL".
        unit_col: 
            Name of the column that identifies different units.  
            Default is "Unit".
        time_col: 
            Name of the column that represents time or cycles.  
            Default is "Cycle".
        seq_len: 
            Length of the sliding window sequences.  
            Default is 35.
        transform: 
            Optional callable for custom data transformation.  
            It should take a DataFrame and a list of DataFrames and return a list of transformed DataFrames.  
            Default is None.
        scorer: An instance of a scorer class that implements the Scorer protocol. If None, defaults to S_Score.
        filter: An instance of a filter class that implements the Filter protocol. If None, defaults to MADFilter with a threshold of 0.5.
        search_space: A mapping of hyperparameter names to their corresponding Param instances. If None, defaults to an empty search space.
        n_bootstrap: 
            Number of bootstrap samples to generate in Phase 1.  
            Default is 10.
        n_trials: 
            Number of trials to run for each bootstrap sample in Phase 1.  
            Default is 20.
        **kw: Additional keyword arguments to be passed to the BootBoGsBase constructor.
    
    Returns:
        An instance of BootBoGsBase configured for unit-level bootstrap and sliding window preprocessing.
    """
    return BootBoGsBase(
        model = model,
        bootstrap = UnitBootstrap(unit_col=unit_col),
        preprocessing = TSPreprocessing(feature_cols, y_col, unit_col=unit_col,
                                             time_col=time_col, seq_len=seq_len, transform=transform),
        scorer = scorer or S_Score(),
        filter = filter or MADFilter(0.5),
        search_space = search_space or {},
        n_bootstrap = n_bootstrap, n_trials = n_trials, **kw,
    )


def BootBoGS(model: Model, *, scorer: Scorer,
             filter: Filter | None = None, search_space: Mapping[str, Param] | None = None,
             size: int | None = None, n_bootstrap: int = 10, n_trials: int = 20, **kw
             ) -> BootBoGsBase[tuple[ArrayLike, ArrayLike]]:
    
    """
    BootBoGs preset: IID bootstrap + base preprocessing.
    
    This preset is designed for tabular data where the goal is to predict a target variable based on features.
    It uses an IID bootstrap to resample individual data points and applies base preprocessing to prepare the data for model training.
    
    Args:
        model: An instance of a model that implements the Model protocol.
        scorer: An instance of a scorer class that implements the Scorer protocol.
        filter: An instance of a filter class that implements the Filter protocol. If None, defaults to MADFilter with a threshold of 0.5.
        search_space: A mapping of hyperparameter names to their corresponding Param instances. If None, defaults to an empty search space.
        size: Optional size of the bootstrap samples. If None, defaults to the size of the input data.
        n_bootstrap: 
            Number of bootstrap samples to generate in Phase 1.  
            Default is 10.
        n_trials:
            Number of trials to run for each bootstrap sample in Phase 1.  
            Default is 20.
        **kw: Additional keyword arguments to be passed to the BootBoGsBase constructor.
    
    Returns:
        An instance of BootBoGsBase configured for IID bootstrap and base preprocessing.
    """
    
    
    return BootBoGsBase(
        model = model,
        bootstrap = IIDBootstrap(size=size),
        preprocessing = BasePreprocessing(),
        scorer = scorer,
        filter = filter or MADFilter(0.5),
        search_space = search_space or {},
        n_bootstrap = n_bootstrap, n_trials = n_trials, **kw,
    )
