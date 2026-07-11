from __future__ import annotations

class BootBoGsError(Exception):
    pass

class EmptySearchSpaceError(BootBoGsError):
    def __init__(self):
        super().__init__(
            "Reduced search space is empty: the filter discarded every configuration. "
            "Increase n_bootstrap or loosen the filter."
        )

class ModelNotBuiltError(BootBoGsError):
    def __init__(self):
        super().__init__(
            "Model used before build(params) was called: call build() before fit()/predict()."
        )

class InvalidParamError(BootBoGsError):
    def __init__(self, name, spec):
        self.name = name
        self.spec = spec
        super().__init__(
            f"Unsupported search-space spec for parameter '{name}': {spec!r} "
            "(expected FloatParam, IntParam or CategoricalParam)."
        )
