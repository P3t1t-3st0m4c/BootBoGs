from __future__ import annotations

from typing import Any, Protocol

from numpy.typing import ArrayLike

from .errors import ModelNotBuiltError

class Model(Protocol):
    """
    A protocol for machine learning models that can be built, fitted, and used for predictions.
    
    Implementations of this protocol should provide methods for building the model with specific parameters, fitting the model to training data, and making predictions on new data.
    """
    
    def build(self, params: dict) -> Any: ...
    def fit(self, X, y) -> Any: ...
    def predict(self, X) -> ArrayLike: ...

try:
    import keras
except ImportError:
    pass
else:
    class KerasModelAdapter(Model):
        def __init__(self, build_fn, input_shape, *,
                     epochs: int = 15, batch_size: int = 64, patience: int = 3) -> None:
            self.build_fn = build_fn
            self.input_shape = input_shape
            self.epochs = epochs
            self.batch_size = batch_size
            self.patience = patience
            self._model = None

        def build(self, params):
            keras.backend.clear_session()
            self._model = self.build_fn(params, self.input_shape)
            return self._model

        def fit(self, X, y):
            if self._model is None:
                raise ModelNotBuiltError()
            
            cb = [
                keras.callbacks.EarlyStopping(
                    monitor="loss", patience=self.patience,
                    restore_best_weights=True
                )
            ]
            
            self._model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size,
                            verbose=0, callbacks=cb)
            return self._model

        def predict(self, X):
            if self._model is None:
                raise ModelNotBuiltError()
            return self._model.predict(X, verbose=0)

try:
    import sklearn
except ImportError:
    pass
else:
    class SklearnAdapter(Model):
        def __init__(self, estimator) -> None:
            self.estimator = estimator
            self._est = None

        def build(self, params):
            self._est = sklearn.base.clone(self.estimator).set_params(**params)
            return self._est

        def fit(self, X, y):
            if self._est is None:
                raise ModelNotBuiltError()
            self._est.fit(X, y)
            return self._est

        def predict(self, X):
            if self._est is None:
                raise ModelNotBuiltError()
            if hasattr(self._est, "predict_proba"):
                return self._est.predict_proba(X)[:, 1]
            return self._est.predict(X)
