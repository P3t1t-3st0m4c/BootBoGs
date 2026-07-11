from __future__ import annotations

import bootbogs as bg

def test_mad_keeps_central_drops_outlier(bootstrap_results):
    kept = bg.MADFilter(k=1.0).apply(bootstrap_results)
    scores = [r.best_score for r in kept]
    assert 100.0 not in scores
    assert len(kept) >= 1

def test_mad_wider_k_keeps_more(bootstrap_results):
    narrow = bg.MADFilter(k=0.5).apply(bootstrap_results)
    wide = bg.MADFilter(k=5.0).apply(bootstrap_results)
    assert len(wide) >= len(narrow)

def test_ic_filter_runs(bootstrap_results):
    kept = bg.ICFilter(confidence=0.68).apply(bootstrap_results)
    assert isinstance(kept, list)
    assert all(isinstance(r, bg.BootstrapResults) for r in kept)
