import json

from mechanism_suite.cli import main, run_matrix
from mechanism_suite.report import collect


def configuration():
    return dict(tasks=dict(nodes=[128], families=["shared_suffix"], arms=["cheap", "expensive"], seeds=[3]),
                train_seeds=[7], sampler_seed=8, matrix_wall_seconds=60,
                training=dict(steps=2, batch_size=16, checkpoint_every=1, threads=1, wall_seconds=30),
                methods=[dict(label="qrl", name="qrl", config=dict(hidden_dims=[8], latent_dim=16, component_dim=4)),
                         dict(label="local_complementarity", name="local_complementarity",
                              config=dict(hidden_dims=[8], latent_dim=16, component_dim=4))])


def test_shared_suffix_matrix_and_report_preserve_all_pairs(tmp_path):
    result = run_matrix(configuration(), tmp_path / "matrix")
    assert result["status"] == "completed"
    assert len(result["runs"]) == 4
    rows = collect(tmp_path / "matrix")
    assert len(rows) == 4
    summary = json.loads((tmp_path / "matrix/paired.json").read_text())["local_complementarity"]
    assert summary["planned"] == summary["paired_evaluated"] == 2
    assert all(pair["same_edge_stream"] and pair["same_query_stream"] for pair in summary["pairs"])
    assert (tmp_path / "matrix/report.md").exists()
    assert (tmp_path / "matrix/decisions.png").exists()


def test_matrix_budget_keeps_unstarted_slots(tmp_path):
    config = configuration()
    config["matrix_wall_seconds"] = 1e-12
    result = run_matrix(config, tmp_path / "matrix")
    assert result["status"] == "incomplete"
    assert all(slot["status"] == "not_started_budget_exhausted" for slot in result["runs"])
    assert len(collect(tmp_path / "matrix")) == 4


def test_cli_reports_budget_exhaustion_as_incomplete(tmp_path):
    case = tmp_path / "case"
    assert main(["prepare", "--out", str(case), "--nodes", "128"]) == 0
    assert main(["train", "--task", str(case), "--out", str(tmp_path / "run"),
                 "--wall-seconds", "0.000000000001", "--steps", "3"]) == 1
