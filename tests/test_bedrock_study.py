import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.schemas import Generation, ProviderError, ProviderFailure, Usage
from evals import bedrock_pilot as pilot
from evals import bedrock_study as study
from evals.prompts import prompt_digest, render_prompt
from evals.runner import RateLimits
from evals.store import read_matrix

LIVE = ["run", "--live", "--budget-usd", "2"]


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for module, name in (
        (pilot.boto3, "client"),
        (pilot, "create_client"),
        (study, "preflight"),
    ):
        monkeypatch.setattr(
            module, name, Mock(side_effect=AssertionError("unexpected AWS"))
        )


@pytest.fixture
def splits(monkeypatch, make_row):
    data = {}
    for split, start, count in [("train", 0, 250), ("validation", 250, 80)]:
        data[split] = []
        for i in range(start, start + count):
            q = make_row(i, True, split=split).question
            updates = {}
            if i % 2:
                choices = ("one", "two", "three", "four")
                updates = {
                    "dataset": "mmlu",
                    "source_split": "validation",
                    "source_config": "all",
                    "choices": choices,
                    "ground_truth": "A",
                    "rendered_prompt_digest": prompt_digest(
                        render_prompt(q.question, choices, version="v2")
                    ),
                }
            dataset = updates.get("dataset", "gsm8k")
            updates["source_revision"] = pilot.SOURCE_REVISIONS[dataset]
            data[split].append(q.model_copy(update=updates))

    def load(manifest, split, *, expected_digest, experiment):
        assert manifest == pilot.MANIFEST
        assert expected_digest == pilot.MANIFEST_DIGEST == experiment.manifest_digest
        return data[split]

    monkeypatch.setattr(study, "load_split", load)
    monkeypatch.setattr("evals.runner.load_split", load)
    return data


def test_estimate_and_preflight(splits, capsys):
    study.main(["estimate"])
    result = json.loads(capsys.readouterr().out)
    assert result["planned_calls"] == 660
    assert result["max_attempts"] == 1980
    assert Decimal(result["planned_usd"]) == Decimal("1.5003648")
    assert Decimal(result["with_retries_usd"]) == Decimal("4.5010944")
    assert result["calls_by_split"] == {"train": 500, "validation": 160}
    assert set(result["per_model_usd"]) == {
        pilot.MODELS[1].model_id,
        pilot.MODELS[2].model_id,
    }
    study.main(["status"])
    assert json.loads(capsys.readouterr().out)["state"] == "not_started"
    study.preflight.assert_not_called()
    study.preflight.side_effect = None
    study.main(["preflight"])
    assert study.preflight.call_args.kwargs["models"] == (
        pilot.MODELS[2],
        pilot.MODELS[1],
    )
    pilot.create_client.assert_not_called()
    assert not Path("data").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["run"],
        ["run", "--live"],
        ["run", "--budget-usd", "2"],
        ["run", "--live", "--budget-usd", "-1"],
        LIVE + ["--split", "test"],
    ],
)
def test_requires_live_budget_and_no_test_option(args):
    with pytest.raises(SystemExit):
        study.main(args)
    study.preflight.assert_not_called()


def test_reject_modified_pilot(monkeypatch, splits):
    path = Path("changed.json")
    path.write_text("{}")
    monkeypatch.setattr(study, "PILOT_REPORT", path)
    with pytest.raises(SystemExit, match="pilot"):
        study.main(LIVE)
    study.preflight.assert_not_called()


def test_reject_invalid_validation_before_starting_train(splits):
    splits["validation"].pop()
    with pytest.raises(SystemExit, match="validation"):
        study.main(LIVE)
    study.preflight.assert_not_called()


@pytest.fixture
def live(splits, monkeypatch):
    calls = []
    pilot.create_client.side_effect = None
    study.preflight.side_effect = None
    study.preflight.return_value = {
        (m.provider, m.model_id): RateLimits(
            requests_per_minute=10**7, tokens_per_minute=10**10
        )
        for m in pilot.MODELS[1:]
    }

    async def complete(self, request, model, timeout_s, *, request_id):
        assert request.max_tokens == 2048 and request.temperature == 0
        calls.append((model.model_id, request.routing_text))
        if len(calls) == 1:
            raise ProviderError(
                ProviderFailure(model=model, category="invalid_response", latency_ms=10)
            )
        return Generation(
            model=model,
            request_id=request_id,
            upstream_request_id=request_id,
            text="private text",
            finish_reason="stop",
            latency_ms=1,
            usage=Usage(input_tokens=10, output_tokens=5),
        )

    monkeypatch.setattr(pilot.BedrockProvider, "complete", complete)
    return calls


def test_resume_and_report(live, monkeypatch, capsys):
    original = pilot.collect

    async def pause(run, rows, *args, **kwargs):
        if rows[0].split == "validation":
            raise RuntimeError("paused")
        await original(run, rows, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pilot, "collect", pause)
        with pytest.raises(SystemExit, match="paused"):
            study.main(LIVE)
    assert len(live) == 500
    pilot.create_client.return_value.close.assert_called_once()
    study.main(["status"])
    status = json.loads(capsys.readouterr().out)
    assert status["terminal_rows"] == 500
    assert status["state"] == "incomplete"
    with pytest.raises(SystemExit, match="incomplete"):
        study.main(["report"])
    with pytest.raises(SystemExit, match="budget"):
        study.main(LIVE[:-1] + ["3"])
    study.main(LIVE)
    assert len(live) == len(set(live)) == 660
    result = json.loads(capsys.readouterr().out)
    assert result["collection"]["terminal_rows"] == 660
    assert result["collection"]["outcomes"] == {"success": 659, "failed": 1}
    assert result["splits"]["train"]["priced_pairs"] == 249
    assert result["splits"]["validation"]["priced_pairs"] == 80
    assert "private text" not in str(result)
    assert {r.question.split for r in read_matrix(study.RUN_ID)} == {
        "train",
        "validation",
    }
    study.preflight.reset_mock()
    study.main(LIVE)
    study.preflight.assert_not_called()
    assert len(live) == 660
    pilot.boto3.client.side_effect = None
    pilot.boto3.client.return_value.get_metric_statistics.return_value = {
        "Datapoints": []
    }
    study.main(["verify"])
    assert pilot.boto3.client.return_value.get_metric_statistics.call_count == 2


def test_pending_attempt_blocks_restart(live, monkeypatch):
    async def crash(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(pilot.BedrockProvider, "complete", crash)
    with pytest.raises(SystemExit, match="interrupted"):
        study.main(LIVE)
    with pytest.raises(SystemExit, match="pending"):
        study.main(LIVE)
    study.preflight.assert_called_once()


def test_budget_is_shared_across_splits(live, splits, monkeypatch):
    # Qwen reserves $0.00270336. First dispatch has unknown cost, retaining
    # its reservation. The next three cost a few microdollars total.
    # A fresh $0.005416 balance would allow another Qwen request in validation.
    monkeypatch.setattr(study, "SIZES", {"train": 2, "validation": 2})
    for rows in splits.values():
        del rows[2:]
    with pytest.raises(SystemExit, match="Insufficient budget"):
        study.main(LIVE[:-1] + ["0.005416"])
    assert len(live) == 4
    saved, progress = study.snapshot(study.experiment())
    assert saved.pilot_report_digest == study.PILOT_DIGEST
    assert progress["unknown_cost_attempts"] == 1
    assert progress["committed_usd"] < Decimal("0.005416")
    assert {r.question.split for r in read_matrix(study.RUN_ID)} == {"train"}


def test_reject_changed_prices(splits, monkeypatch):
    monkeypatch.setattr(study, "PRICE_DIGEST", "0" * 64)
    with pytest.raises(SystemExit, match="prices"):
        study.main(LIVE)
    study.preflight.assert_not_called()


def test_reject_wrong_split_or_duplicate(splits):
    splits["validation"][0] = splits["train"][0]
    with pytest.raises(SystemExit, match="Unexpected"):
        study.main(LIVE)
    study.preflight.assert_not_called()


def test_reject_oversized_prompt_before_dispatch(monkeypatch, splits):
    monkeypatch.setattr(study, "INPUT_ALLOWANCE", 10)
    with pytest.raises(SystemExit, match="allowance"):
        study.main(LIVE)
    study.preflight.assert_not_called()


def test_report_checks_provenance_and_matrix(splits, monkeypatch):
    run = study.experiment()
    progress = {"state": "complete", "pending": 0}
    saved = run.model_copy()
    monkeypatch.setattr(study, "snapshot", lambda run: (saved, progress))
    saved.pilot_report_digest = None
    with pytest.raises(ValueError, match="provenance"):
        study.report(run, splits)

    saved.pilot_report_digest = study.PILOT_DIGEST
    monkeypatch.setattr(study, "read_matrix", lambda _: [])
    with pytest.raises(ValueError, match="Missing study"):
        study.report(run, splits)


def test_cannot_run_without_explicit_opt_in(splits):
    with pytest.raises(ValueError, match="opt-in"):
        study.execute(Mock(command="run", live=False))
    study.preflight.assert_not_called()
