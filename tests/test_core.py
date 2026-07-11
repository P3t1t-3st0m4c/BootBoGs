from __future__ import annotations

from dataclasses import dataclass

import optuna
import pytest

import bootbogs as bg

optuna.logging.set_verbosity(optuna.logging.WARNING)

def _base(search_space, **kw):
    return bg.BootBoGsBase(
        model=kw.pop("model", None),
        preprocessing=bg.BasePreprocessing(),
        bootstrap=bg.IIDBootstrap(),
        scorer=bg.S_Score(),
        filter=bg.MADFilter(),
        search_space=search_space,
        **kw,
    )

def test_suggest_invalid_param_raises():
    @dataclass
    class Bogus:
        x: int = 1

    base = _base({"p": Bogus()})
    study = optuna.create_study()
    with pytest.raises(bg.InvalidParamError):
        study.optimize(lambda t: (base._suggest_from_space(t), 0.0)[1], n_trials=1)

def test_reduce_space_dedup_and_product(bootstrap_results):
    base = _base({"scale": bg.FloatParam(0.0, 2.0), "k": bg.IntParam(1, 3)})
    base.filter = bg.MADFilter(k=50.0)
    configs = base._reduce_space(bootstrap_results)
    # flat space -> single signature -> full cartesian of distinct surviving values
    scales = sorted({c["scale"] for c in configs})
    ks = sorted({c["k"] for c in configs})
    assert all(set(c) == {"scale", "k"} for c in configs)
    assert len(configs) == len(scales) * len(ks)
    assert len({tuple(sorted(c.items())) for c in configs}) == len(configs)  # deduped

def test_reduce_space_empty_raises():
    base = _base({})
    with pytest.raises(bg.EmptySearchSpaceError):
        base._reduce_space([])

def test_replicate_suggest_and_reduce_no_impossible_combos():
    space = bg.SearchSpace({"nb_layer": bg.IntParam(1, 3)})
    space.replicate("hidden_size", by="nb_layer", param=bg.CategoricalParam([4, 16, 32]))
    base = _base(space)
    base.filter = bg.MADFilter(50.0)

    # suggestion: exactly nb_layer replicated keys, indices 0..n-1
    def objective(trial):
        p = base._suggest_from_space(trial)
        hs = sorted(int(k.rsplit("_", 1)[1]) for k in p if k.startswith("hidden_size_"))
        assert hs == list(range(int(p["nb_layer"])))
        return 0.0
    optuna.create_study().optimize(objective, n_trials=40)

    # reduction: every config carries exactly its own layers, no phantom hidden_size_i
    results = [
        bg.BootstrapResults(0, 1.0, {"nb_layer": 1, "hidden_size_0": 4}),
        bg.BootstrapResults(1, 1.0, {"nb_layer": 3, "hidden_size_0": 16, "hidden_size_1": 4, "hidden_size_2": 32}),
    ]
    for cfg in base._reduce_space(results):
        hs = sorted(int(k.rsplit("_", 1)[1]) for k in cfg if k.startswith("hidden_size_"))
        assert hs == list(range(int(cfg["nb_layer"])))


def test_replicate_rejects_non_int_parent():
    with pytest.raises(TypeError):
        bg.SearchSpace({"c": bg.CategoricalParam([1, 2])}).replicate("h", "c", bg.CategoricalParam([1]))


def test_fit_end_to_end_ts(ts_frame, dummy_model):
    train = ts_frame[ts_frame.Unit <= 9].copy()
    val = ts_frame[ts_frame.Unit > 9].copy()
    opt = bg.BootBoGsTS(dummy_model, ["s1", "s2"], seq_len=20,
                        search_space={"scale": bg.FloatParam(0.5, 1.5),
                                      "k": bg.IntParam(1, 3)},
                        filter=bg.MADFilter(5.0), n_bootstrap=3, n_trials=3)
    opt.fit(train, val)
    assert opt.best_params_ is not None
    assert "scale" in opt.best_params_
    assert "k" in opt.best_params_


def test_fit_end_to_end_classif(xy_classif, dummy_model):
    X, y = xy_classif
    opt = bg.BootBoGS(dummy_model, scorer=bg.RMSE(),
                      search_space={"scale": bg.FloatParam(0.5, 1.5)},
                      filter=bg.MADFilter(5.0), n_bootstrap=3, n_trials=3)
    opt.fit((X[:150], y[:150]), (X[150:], y[150:]))
    assert opt.best_params_ is not None
    assert "scale" in opt.best_params_
