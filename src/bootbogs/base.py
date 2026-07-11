from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, TypeVar, Mapping

from numpy.typing import ArrayLike

T = int | float
D = TypeVar("D")
D_contra = TypeVar("D_contra", contravariant=True)
objectiveInput = Tuple[Tuple[ArrayLike, ArrayLike], Tuple[ArrayLike, ArrayLike]]

@dataclass(frozen=True)
class FloatParam:
    low: float
    high: float
    log: bool = False

@dataclass(frozen=True)
class IntParam:
    low: int
    high: int
    log: bool = False

@dataclass(frozen=True)
class CategoricalParam:
    choices: List[T]

Param = FloatParam | IntParam | CategoricalParam

@dataclass(frozen=True)
class Replicate:
    child: str
    by: str
    param: Param

class SearchSpace(Mapping[str, Param]):
    """
    A mapping of hyperparameter names to their `Param` specifications, with support for count-dependent (replicated) parameters.

    A `SearchSpace` behaves like a read-only mapping of root parameters and additionally holds replication rules (see `replicate`) that spawn one child parameter per unit of an integer count parameter, e.g. one width per layer. Replicated keys are materialised at suggestion time as `{child}_{i}`.
    """

    def __init__(self, params: Mapping[str, Param]):
        self._base: Dict[str, Param] = dict(params)
        self.deps: List[Replicate] = []

    def __getitem__(self, key: str) -> Param:
        return self._base[key]

    def __iter__(self):
        return iter(self._base)

    def __len__(self) -> int:
        return len(self._base)

    def replicate(self, child: str, by: str, param: Param) -> "SearchSpace":
        """
        Register a count-dependent parameter that is repeated once per unit of an integer parameter.

        For every `i` in `range(value of by)`, a child parameter named `{child}_{i}` with specification `param` is added at suggestion time. This expresses architectures whose size depends on another hyperparameter, e.g. one hidden width per layer when the number of layers is itself searched.

        Args:
            child: Base name of the replicated parameter; suggested keys are `{child}_0`, `{child}_1`, ...
            by: Name of an existing `IntParam` whose value gives the number of replicas.
            param: The `Param` specification shared by every replica.

        Returns:
            The `SearchSpace` itself, to allow chaining.

        Raises:
            ValueError: If `by` is not in the search space, or `child` is already a root parameter.
            TypeError: If `by` does not refer to an `IntParam` (a count).
        """

        if by not in self._base:
            raise ValueError(f"replicate: parent '{by}' is not in the search space")
        if child in self._base:
            raise ValueError(f"replicate: '{child}' is already a root parameter")
        if not isinstance(self._base[by], IntParam):
            raise TypeError(
                f"replicate: parent '{by}' must be an IntParam (a count); "
                f"got {type(self._base[by]).__name__}"
            )
        self.deps.append(Replicate(child, by, param))
        return self

    def spec_of(self, key: str) -> Param:
        """
        Return the `Param` specification for a parameter name, resolving replicated keys.

        A root name is looked up directly; a replicated key of the form `{child}_{i}` is resolved to the specification of its replication rule.

        Args:
            key: A root parameter name or a replicated key `{child}_{i}`.

        Returns:
            The `Param` specification associated with the key.

        Raises:
            KeyError: If the key matches neither a root parameter nor a replication rule.
        """

        if key in self._base:
            return self._base[key]
        base = key.rsplit("_", 1)[0]
        for dep in self.deps:
            if dep.child == base:
                return dep.param
        raise KeyError(key)

@dataclass
class BootstrapResults:
    bootstrap_idx: int
    best_score: float
    best_params: Dict[str, T]
