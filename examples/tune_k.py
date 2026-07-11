from __future__ import annotations

from typing import Callable, List

def tune_mad_k(make_optimizer: Callable[[float], object], train, val,
               evaluate: Callable[[dict], float], *,
               k_values=(0.5, 1.0, 1.5, 2.0, 2.5),
               direction: str = "minimize") -> tuple[dict, List[dict]]:
    
    rows: List[dict] = []
    for k in k_values:
        opt = make_optimizer(k)
        opt.fit(train, val)
        best_params = opt.best_params_
        assert best_params is not None, "fit() did not set best_params_"
        rows.append({
            "k": k,
            "grid_size": opt.reduced_grid_size_,
            "test_score": evaluate(best_params),
            "best_params": best_params,
        })
    if direction == "minimize":
        best = min(rows, key=lambda r: (r["test_score"], r["grid_size"]))
    else:
        best = max(rows, key=lambda r: (r["test_score"], -r["grid_size"]))
    return best, rows


if __name__ == "__main__":
    class _Stub:
        def __init__(self, params, grid):
            self.best_params_, self.reduced_grid_size_ = params, grid
        def fit(self, train, val):
            pass

    spec = {0.5: (16.6, 4), 1.0: (29.3, 12), 2.0: (21.9, 27)}
    best, rows = tune_mad_k(lambda k: _Stub({"k": k}, spec[k][1]), None, None,
                            lambda bp: spec[bp["k"]][0], k_values=tuple(spec))
    assert best["k"] == 0.5, best

    tie = {0.5: (10.0, 27), 1.0: (10.0, 4)}
    best_t, _ = tune_mad_k(lambda k: _Stub({"k": k}, tie[k][1]), None, None,
                           lambda bp: tie[bp["k"]][0], k_values=tuple(tie))
    assert best_t["k"] == 1.0, best_t

    auc = {0.5: (0.80, 4), 1.0: (0.88, 12)}
    best_m, _ = tune_mad_k(lambda k: _Stub({"k": k}, auc[k][1]), None, None,
                           lambda bp: auc[bp["k"]][0], k_values=tuple(auc),
                           direction="maximize")
    assert best_m["k"] == 1.0, best_m
    print("tune_k self-check OK")
