import numpy as np
import pytest

from experiments.qrl_exact_hinge.path_length.middle_report import expected_keys, tables
from experiments.qrl_exact_hinge.path_length.middle_train import TASK
from experiments.qrl_exact_hinge.path_length.qrl_assess import Evaluation
from experiments.qrl_exact_hinge.path_length.train import prepare_cases
from mechanism_suite.io import read_json


def test_midpoint_evaluation_uses_the_logged_fork_and_cheap_weights(tmp_path):
    prepare_cases(tmp_path, read_json(TASK), .5)
    ev = Evaluation(tmp_path / "cases/mu", tmp_path / "cases/nu")
    assert (ev.data.n, ev.data.e, ev.covered.sum(), ev.remaining.sum()) == (128, 129, 127, 125)
    np.testing.assert_array_equal(ev.truth[ev.children], [62., 64.])
    np.testing.assert_array_equal(ev.costs, [63., 65.])
    np.testing.assert_allclose(ev.original.mu[0, ev.children], 1 / 1260)
    np.testing.assert_allclose(ev.data.mu[0, ev.children], .25 + 1 / 2520)
    row = ev.measure("qrl", 2001, ev.truth, ev.data.costs, None, 1.)
    assert row["gap"] == 2. and row["gap_error"] == 0. and row["route_cost"] == 63.


def test_pairing_preserves_missing_long_qrl_and_averages_absolute_errors():
    rows = []
    for n, base, arm, seed in expected_keys():
        gap = 1.5 if seed == 2001 else 2.5
        rows.append(dict(nodes=n, length=f"{n // 2 - 1}/{n // 2 + 1}", method=base, arm=arm,
                         seed=seed, gap=gap, gap_error=abs(gap - 2),
                         d_short=20., d_long=20. + gap, route="short", origin="new", mu_mae=.1,
                         nu_mae=.2, max_query_error=.4, remaining_mae=.3))
    summary, by_seed = tables(rows)
    assert len(rows) == 80 and len(by_seed) == 30
    wide = next(r for r in by_seed if (r["method"], r["arm"], r["seed"]) == ("qrl", "nu", 2001))
    assert wide["gap_128"] == 1.5 and wide["origin_256"] == "not_run" and wide["gap_256"] is None
    result = next(r for r in summary if (r["nodes"], r["method"], r["arm"]) == (128, "qrl", "nu"))
    assert result["gap"] == pytest.approx(2.3) and result["gap_error"] == .5
    with pytest.raises(ValueError):
        tables(rows[:-1])
    with pytest.raises(ValueError):
        tables(rows + rows[:1])
