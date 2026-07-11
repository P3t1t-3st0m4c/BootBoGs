# BootBoGs

> "Official" implementation of the **BootBoGs** algorithms.

BootBoGs is a hyperparameter optimization library **built on top of
[Optuna](https://optuna.org/)** and **framework-agnostic**, based on the
BootBoGs family of algorithms.

## Overview

It unifies, under a single modular API, the two papers of the BootBoGs family:

- **BootBOGS** (classification, MLP) - *BootBOGS: Hands-on optimizing Grid
  Search in hyperparameter tuning of MLP*, Youness, Phan & Cohen Boulakia,
  AICCSA 2023. HAL: [hal-04396690](https://cnam.hal.science/hal-04396690)
- **BootBoGs-TS** (time series, LSTM, RUL) - *BootBoGs-TS: Bootstrap-Based
  Hyperparameter Optimization for LSTM Models in Remaining Useful Life
  Prediction*, Youness & Sy, *International Journal of Computational Intelligence
  Systems*, 2026. DOI:
  [10.1007/s44196-026-01344-6](https://doi.org/10.1007/s44196-026-01344-6)

The implementation **iterates over both algorithms** to factor out a
**generalized, modular core**: every building block (resampling, scorer, filter, preprocessing, model adapter) is an interchangeable *slot*, and the two papers are just two presets (`BootBoGS`, `BootBoGsTS`) of the same orchestrator.

## How it works

The pipeline reproduces both papers in four stages:

1. **TPE** (Optuna) - exploration of the hyperparameter space,
2. **Bootstrap + OOB** - per-trajectory (unit-level, time series) or i.i.d. (classification), evaluated on the out-of-bag sample,
3. **Robust filtering** - median ± k·MAD (`MADFilter`) or confidence interval (`ICFilter`) to shrink the space,
4. **Final grid search** - refinement over the reduced space.

## Getting Started

### Requirements

Python ≥ 3.11. The core pulls only `numpy` and `optuna`; everything else is an optional dependency (see extras below).

### Installation

<!--
```bash
pip install bootbogs
```
-->

**From git (without cloning):**

```bash
pip install "git+https://github.com/P3t1t-3st0m4c/BootBoGs.git"
```

**From source (local build):**

```bash
git clone https://github.com/P3t1t-3st0m4c/BootBoGs.git
cd BootBoGs
pip install -e .
```

### Optional dependencies (extras)

| Extra | Enables | For |
|---|---|---|
| `[pandas]` | `BootBoGsTS`, unit-level bootstrap, TS preprocessing | time series |
| `[sklearn]` | `SklearnAdapter` | scikit-learn models |
| `[tensorflow]` | `KerasModelAdapter` | Keras/LSTM models |
| `[dev]` | `pytest` | tests |

To run the **examples** (`examples/`), install the required extras, e.g.:

```bash
pip install -e ".[pandas,sklearn,tensorflow]"
```

### Minimal usage

```python
import numpy as np
import bootbogs as bg
from sklearn.linear_model import LogisticRegression  # [sklearn] extra

X = np.random.default_rng(0).normal(size=(400, 8))
y = (X[:, 0] > 0).astype(int)

opt = bg.BootBoGS(
    model=bg.SklearnAdapter(LogisticRegression(max_iter=200)),
    scorer=bg.AUC(),
    filter=bg.ICFilter(0.68),
    search_space={"C": bg.FloatParam(1e-3, 1e2, log=True)},
    n_bootstrap=10, n_trials=20,
)
opt.fit((X[:300], y[:300]), (X[300:], y[300:]))
print(opt.best_params_)
```

For time series / RUL, use the `BootBoGsTS` preset (unit-level bootstrap +
sliding-window preprocessing) with a `KerasModelAdapter` - see [`examples/rul_timeseries.ipynb`](examples/rul_timeseries.ipynb)  
For tabular dataset for classification tasks with `BootBoGs` see - [`examples/classification.ipynb`](examples/classification.ipynb).

### Custom components

Every slot is injectable. Any object satisfying the matching protocol can
replace the default implementation:

- **Scorer**: `S_Score`, `RMSE`, `AUC`, `F2_Score` (or a `score(y_true, y_pred)`
  plus a `direction`),
- **Filter**: `MADFilter`, `ICFilter` (or an `apply(results)`),
- **Bootstrap**: `UnitBootstrap`, `IIDBootstrap`, `NBBBootstrap`,
- **Model**: `KerasModelAdapter`, `SklearnAdapter` (or a `build/fit/predict`).

## Citation

```bibtex
@inproceedings{youness2023bootbogs,
  title     = {BootBOGS: Hands-on optimizing Grid Search in hyperparameter tuning of MLP},
  author    = {Youness, Genane and Phan, Nu Uyen Thi and Cohen Boulakia, Benjamin},
  booktitle = {AICCSA 2023: 20th ACS/IEEE International Conference on Computer Systems and Applications},
  year      = {2023},
  url       = {https://cnam.hal.science/hal-04396690}
}

@article{youness2026bootbogsts,
  title   = {BootBoGs-TS: Bootstrap-Based Hyperparameter Optimization for LSTM Models in Remaining Useful Life Prediction},
  author  = {Youness, Genane and Sy, El Hadji Malick},
  journal = {International Journal of Computational Intelligence Systems},
  year    = {2026},
  doi     = {10.1007/s44196-026-01344-6}
}
```

## License

MIT
