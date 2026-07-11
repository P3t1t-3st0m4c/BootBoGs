from __future__ import annotations

import gc
import logging
import os
import time

import numpy as np
import optuna
import pandas as pd
from optuna.study import StudyDirection

import bootbogs as bg

optuna.logging.set_verbosity(optuna.logging.WARNING)
log = logging.getLogger("bootbogs.bench")


def trial_logger(tag: str, every: int = 1):
    """Optuna callback logging each trial (value + best-so-far) so runs can be watched."""
    def _cb(study, trial):
        if trial.number % every == 0:
            val = f"{trial.value:.4f}" if trial.value is not None else "n/a"
            log.info("[%s] trial %d val=%s best=%.4f", tag, trial.number + 1, val, study.best_value)
    return _cb

try:
    import psutil
    _PROC = psutil.Process(os.getpid())

    def _rss_mb() -> float:
        return _PROC.memory_info().rss / 1e6
except Exception:
    def _rss_mb() -> float:
        return float("nan")


def _suggest(trial, name, spec):
    if isinstance(spec, bg.CategoricalParam):
        return trial.suggest_categorical(name, spec.choices)
    if isinstance(spec, bg.IntParam):
        return trial.suggest_int(name, spec.low, spec.high, log=spec.log)
    return trial.suggest_float(name, spec.low, spec.high, log=spec.log)


def suggest_from_space(trial, space):
    params = {name: _suggest(trial, name, spec) for name, spec in space.items()}
    for dep in getattr(space, "deps", []):
        for i in range(int(params[dep.by])):
            key = f"{dep.child}_{i}"
            params[key] = _suggest(trial, key, dep.param)
    return params


def full_grid(space):
    if getattr(space, "deps", []):
        raise ValueError("full_grid: spaces with replicate/deps are not enumerable")
    axes = {}
    for name, spec in space.items():
        if isinstance(spec, bg.CategoricalParam):
            axes[name] = list(spec.choices)
        elif isinstance(spec, bg.IntParam) and not spec.log:
            axes[name] = list(range(spec.low, spec.high + 1))
        else:
            raise ValueError(f"full_grid: '{name}' ({type(spec).__name__}) is not enumerable")
    return axes


def full_grid_size(space) -> int:
    return int(np.prod([len(v) for v in full_grid(space).values()]))


def _measure(fn):
    gc.collect()
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    return out, dt, _rss_mb(), _rss_mb() - rss0


def _direction_str(scorer) -> str:
    return "maximize" if scorer.direction == StudyDirection.MAXIMIZE else "minimize"


def run_search(method, space, objective, scorer, budget, seed=42, grid_budget=None):
    if method == "grid":
        axes = full_grid(space)
        sampler = optuna.samplers.GridSampler(axes, seed=seed)
        n = grid_budget or int(np.prod([len(v) for v in axes.values()]))
    elif method == "random":
        sampler, n = optuna.samplers.RandomSampler(seed=seed), budget
    elif method == "tpe":
        sampler, n = optuna.samplers.TPESampler(seed=seed), budget
    else:
        raise ValueError(f"unknown method: {method}")

    study = optuna.create_study(direction=_direction_str(scorer), sampler=sampler)
    log.info("[%s|s%d] start (budget=%d)", method, seed, n)

    def run():
        study.optimize(lambda t: objective(suggest_from_space(t, space)), n_trials=n,
                       callbacks=[trial_logger(f"{method}|s{seed}")])
        return study

    study, dt, rss, drss = _measure(run)
    n_evals = len(study.trials)
    log.info("[%s|s%d] done: %d evals, best=%.4f, %.1fs", method, seed, n_evals, study.best_value, dt)
    return dict(method=method, best_params=study.best_params, best_val=study.best_value,
                n_evals=n_evals, seconds=dt, sec_per_eval=dt / max(n_evals, 1),
                rss_after_mb=rss, rss_delta_mb=drss, reduced_grid_size="")


def run_bootbogs(make_bogs, train, val, seed=42):
    bogs = make_bogs()
    log.info("[bootbogs|s%d] start (n_bootstrap=%d n_trials=%d)", seed, bogs.n_bootstrap, bogs.n_trials)

    def run():
        bogs.fit(train, val, seed=seed)
        return bogs

    bogs, dt, rss, drss = _measure(run)
    n_phase1 = bogs.n_bootstrap * bogs.n_trials
    n_phase2 = int(getattr(bogs, "reduced_grid_size_", 0))
    n_evals = n_phase1 + n_phase2
    log.info("[bootbogs|s%d] done: %d evals (phase1=%d grid=%d), best=%.4f, %.1fs",
             seed, n_evals, n_phase1, n_phase2, bogs.best_value_, dt)
    return dict(method="bootbogs", best_params=bogs.best_params_, best_val=bogs.best_value_,
                n_evals=n_evals, seconds=dt, sec_per_eval=dt / max(n_evals, 1),
                rss_after_mb=rss, rss_delta_mb=drss, reduced_grid_size=n_phase2)


def keras_objective(build_fn, input_shape, train_xy, val_xy, scorer, *, epochs, batch_size):
    (X_tr, y_tr), (X_val, y_val) = train_xy, val_xy

    def objective(params):
        model = bg.KerasModelAdapter(build_fn, input_shape, epochs=epochs, batch_size=batch_size)
        model.build(params)
        model.fit(X_tr, y_tr)
        return scorer.score(y_val, model.predict(X_val))

    return objective


def save_csv(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df
