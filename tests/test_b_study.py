import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from scripts import run_b_study as study
from factor_repair.config import Config


def test_decisions_keep_each_original_factor_and_share_only_the_condition():
    operations = pd.DataFrame({
        "quarter": ["2020Q1", "2020Q2"],
        "candidate": ["liquidity_high_soft", "original"],
    })
    decisions = study.b_decisions(operations, ["A", "B"], "sp500", "us")
    assert list(decisions.expression) == [
        "(A) * (1 + 0.5 * gt(liquidity, 0))",
        "(B) * (1 + 0.5 * gt(liquidity, 0))", "A", "B",
    ]
    assert set(decisions.policy) == {"market_state"}
    assert len(decisions.drop_duplicates(["quarter", "factor"])) == 4
    with pytest.raises(ValueError, match="unsupported"):
        study.b_decisions(operations.assign(candidate="unknown"), ["A"], "sp500", "us")


def test_saved_directions_are_reused_without_recalibration(tmp_path):
    saved = {"source": "sp500", "period": ["2018-01-01", "2018-12-31"], "directions": {"A": -1}}
    (tmp_path / "factor_directions.json").write_text(json.dumps(saved))
    plan = {"direction_calibration": saved["period"]}
    with patch.object(study, "configuration", return_value=SimpleNamespace(factors={"A": {}})), \
            patch.object(study, "freeze_directions", side_effect=AssertionError("recalibrated")):
        assert study.directions_for_run(plan, tmp_path) == {"A": -1}
        saved["directions"] = {"wrong": 1}
        (tmp_path / "factor_directions.json").write_text(json.dumps(saved))
        with pytest.raises(ValueError, match="factor set"):
            study.directions_for_run(plan, tmp_path)


def _cache(path):
    path.mkdir()
    (path / "protocol.json").write_text(json.dumps({
        "input_fingerprint": "same", "continuous_replay_verified": True,
        "config": {"factors": {"A": {}}},
    }))
    pd.DataFrame({"quarter": ["2020Q1"], "candidate": ["original"]}).to_csv(path / "base_operations.csv", index=False)
    pd.DataFrame({"quarter": ["2019Q4"], "candidate": ["original"], "return": [0.]}).to_csv(path / "candidate_history.csv", index=False)
    study.b_decisions(pd.DataFrame({"quarter": ["2020Q1"], "candidate": ["original"]}), ["A"], "sp500", "us").to_csv(path / "decisions.csv", index=False)
    for name in study.TABLES:
        pd.DataFrame([
            {"market": "sp500", "policy": policy, "date": "2020-01-02", "quarter": "2020Q1", "factor": "A"}
            for policy in [*study.POLICIES, "residual_typed_gp"]
        ]).to_csv(path / f"{name}.csv", index=False)


def test_resume_needs_no_gp_records_and_does_not_recompute(tmp_path):
    dest = tmp_path / "sp500"
    _cache(dest)
    assert study.complete_b_cache(dest, "same", {"A": {}})
    with patch.object(study, "configuration", return_value=SimpleNamespace(factors={"A": {}})), \
            patch.object(study, "input_fingerprint", return_value="same"), \
            patch.object(study, "load", side_effect=AssertionError("loaded panel")), \
            patch.object(study, "candidate_evidence", side_effect=AssertionError("ran shadows")), \
            patch("scripts.run_unified_study.run_country_online", side_effect=AssertionError("ran GP")):
        assert study.run_market({}, "sp500", {"A": 1}, tmp_path, resume=True) == "reused"
    assert not study.complete_b_cache(dest, "changed", {"A": {}})
    (dest / "decisions.csv").unlink()
    assert not study.complete_b_cache(dest, "same", {"A": {}})


def test_aggregation_projects_old_complete_results_to_a_and_b(tmp_path):
    _cache(tmp_path / "sp500")
    study.aggregate_results(tmp_path, ["sp500"])
    for name in study.TABLES:
        result = pd.read_csv(tmp_path / f"{name}.csv")
        assert set(result.policy) == set(study.POLICIES)
        assert len(result) == 2


def test_new_replay_executes_only_a_and_b_without_gp(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    quality = tmp_path / "data/panels/sp500/quality.json"
    quality.parent.mkdir(parents=True)
    quality.write_text("{}")
    plan = {
        "data_root": "data", "end": "2020-03-31",
        "markets": {"sp500": {"start": "2020-01-01", "country": "us"}},
    }
    cfg = Config(factors={"A": "original"}, features={"liquidity": "condition"})
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2019-07-01", "2019-10-01", "2020-01-02"]),
        "label_end": pd.to_datetime(["2019-07-02", "2019-10-02", "2020-01-03"]),
    })
    history = pd.DataFrame([
        {"quarter": quarter, "candidate": candidate,
         "return": 0.01 if candidate == "original" else 0.02}
        for quarter in ["2019Q3", "2019Q4", "2020Q1"]
        for candidate in ["original", *study.CANDIDATES]
    ])
    daily = pd.DataFrame([
        {"market": "sp500", "policy": policy, "date": "2020-01-02", "net_return": .01}
        for policy in study.POLICIES
    ])
    factors = pd.DataFrame([
        {"market": "sp500", "policy": policy, "quarter": "2020Q1", "factor": "A", "return": .01}
        for policy in study.POLICIES
    ])
    with patch.object(study, "configuration", return_value=cfg), \
            patch.object(study, "input_fingerprint", return_value="same"), \
            patch.object(study, "load", return_value=frame), \
            patch.object(study, "Evaluator"), \
            patch.object(study, "candidate_evidence", return_value=history), \
            patch.object(study, "continuous_accounts", return_value=(daily, factors)) as replay, \
            patch.object(study, "account_performance", return_value={"annual_return": .1}), \
            patch("scripts.run_unified_study.run_country_online", side_effect=AssertionError("ran GP")):
        assert study.run_market(plan, "sp500", {"A": 1}, tmp_path / "runs") == "computed"
    args = replay.call_args.args
    assert args[-1] == ["original", "market_state"]
    assert set(args[0].date.dt.year) == {2020}
    assert args[3].iloc[0].expression.startswith("(A) * (1 + 0.5 * ")
    protocol = json.loads((tmp_path / "runs/sp500/protocol.json").read_text())
    assert "gp_config" not in protocol
    assert protocol["b_method"]["selection"] == "last_two_completed_quarters"
