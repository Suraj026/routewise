import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.schemas import Generation, ProviderError, ProviderFailure, Usage
from evals import bedrock_pilot as pilot
from evals import bedrock_study as study
from evals import heldout, manifest
from evals.prompts import prompt_digest, render_prompt
from evals.replay import PolicyConfig, replay
from evals.runner import RateLimits
from evals.tuning import tune
from training.train import fit

LIVE = ["run", "--live", "--budget-usd", "2"]


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for module, attr in [
        (pilot.boto3, "client"),
        (pilot, "create_client"),
        (heldout, "preflight"),
    ]:
        monkeypatch.setattr(
            module, attr, Mock(side_effect=AssertionError("unexpected AWS"))
        )


@pytest.fixture
def locked(monkeypatch, training_rows, make_row):
    questions = []
    for i in range(120):
        q = make_row(i + 200, True, split="test").question
        if i % 2:
            choices = ("one", "two", "three", "four")
            q = q.model_copy(
                update={
                    "dataset": "mmlu",
                    "source_config": "all",
                    "choices": choices,
                    "ground_truth": "A",
                    "rendered_prompt_digest": prompt_digest(
                        render_prompt(q.question, choices, version="v2")
                    ),
                }
            )
        questions.append(
            q.model_copy(update={"source_revision": pilot.SOURCE_REVISIONS[q.dataset]})
        )
    builder = Mock(return_value=questions)
    monkeypatch.setattr(manifest, "build_manifest", builder)
    digest = manifest.freeze_manifest(pilot.MANIFEST, template_version="v2")
    builder.reset_mock()
    monkeypatch.setattr(pilot, "MANIFEST_DIGEST", digest)
    run = study.experiment()
    pipeline = fit(training_rows)
    pipeline.training_metadata_["small"] = run.models[0].model_dump()
    policy = PolicyConfig(*run.models, pipeline, 0.75, 94)
    monkeypatch.setattr(heldout, "locked_policy", lambda: policy)
    return builder, policy


def test_offline_commands_and_budget_gate(locked, capsys):
    builder, _ = locked
    heldout.main(["estimate"])
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["planned_calls"] == 240
    assert Decimal(estimate["planned_usd"]) == Decimal("0.5455872")
    assert Decimal(estimate["with_retries_usd"]) == Decimal("1.6367616")
    heldout.main(["status"])
    assert json.loads(capsys.readouterr().out)["state"] == "not_started"
    for args in (
        ["run", "--live"],
        ["run", "--budget-usd", "1"],
        LIVE[:-1] + ["0"],
        LIVE + ["--threshold", ".6"],
    ):
        with pytest.raises(SystemExit):
            heldout.main(args)
    with pytest.raises(SystemExit, match="incomplete"):
        heldout.main(["report"])
    heldout.preflight.assert_not_called()
    heldout.preflight.side_effect = None
    heldout.main(["preflight"])
    builder.assert_not_called()
    pilot.create_client.assert_not_called()


def test_policy_integrity(monkeypatch):
    path = Path("policy.json")
    path.write_text("{}")
    monkeypatch.setattr(heldout, "POLICY_DIR", Path("."))
    with pytest.raises(SystemExit, match="digest"):
        heldout.main(LIVE)
    heldout.preflight.assert_not_called()


def test_no_test_data_in_development(locked):
    builder, _ = locked
    with pytest.raises(ValueError, match="split"):
        manifest.load_split(
            pilot.MANIFEST, "test", expected_digest=pilot.MANIFEST_DIGEST
        )
    with pytest.raises(ValueError, match="policy"):
        manifest.verify_heldout(
            pilot.MANIFEST, study.experiment(), builder.return_value
        )


def test_changed_question_rejected_before_spending(locked):
    builder, _ = locked
    q = builder.return_value[0]
    builder.return_value[0] = q.model_copy(update={"ground_truth": "999"})
    with pytest.raises(SystemExit, match="checksum"):
        heldout.main(LIVE)
    heldout.preflight.assert_not_called()
    pilot.create_client.assert_not_called()


@pytest.fixture
def collector(locked, monkeypatch):
    calls = []
    pilot.create_client.side_effect = None
    heldout.preflight.side_effect = None
    heldout.preflight.return_value = {
        (m.provider, m.model_id): RateLimits(
            requests_per_minute=10**7, tokens_per_minute=10**10
        )
        for m in study.experiment().models
    }

    async def complete(self, request, model, timeout_s, *, request_id):
        calls.append((model.model_id, request.routing_text))
        if len(calls) == 1:
            raise ProviderError(
                ProviderFailure(model=model, category="invalid_response", latency_ms=1)
            )
        text = "Answer: A" if "Answer: A" in request.routing_text else "#### 0"
        return Generation(
            model=model,
            request_id=request_id,
            upstream_request_id=request_id,
            text=text,
            finish_reason="stop",
            latency_ms=2,
            usage=Usage(input_tokens=20, output_tokens=4),
        )

    monkeypatch.setattr(pilot.BedrockProvider, "complete", complete)
    return calls


def test_end_to_end_locked_replay(collector, locked, monkeypatch, capsys):
    builder, policy = locked
    monkeypatch.setattr(
        policy.pipeline, "fit", Mock(side_effect=AssertionError("refit"))
    )
    heldout.main(LIVE)
    assert len(collector) == len(set(collector)) == 240
    assert not Path("data/manifests/benchmark-500-v2/test.jsonl").exists()
    report_file = Path("results/heldout/report.json")
    before = report_file.read_bytes()
    summary = json.loads(before)
    assert summary["policy_sha256"] == heldout.POLICY_DIGEST
    assert summary["threshold"] == 0.75 and summary["word_limit"] == 94
    assert summary["collection"]["terminal_rows"] == 240
    assert summary["coverage"]["priced_pairs"] == 119
    assert len(summary["random_seeds"]) == 100
    assert len(summary["strategies"]) == 6
    assert {v["count"] for v in summary["strategies"].values()} == {119}
    assert len(Path("results/heldout/comparison.csv").read_text().splitlines()) == 7
    assert "What is" not in str(summary)
    builder.reset_mock()
    heldout.main(["report"])
    heldout.main(LIVE)
    builder.assert_not_called()
    assert report_file.read_bytes() == before
    heldout.preflight.assert_called_once()
    assert len(collector) == 240
    rows = heldout.read_matrix(heldout.RUN_ID)
    with pytest.raises(ValueError, match="validation"):
        replay(rows, policy)
    with pytest.raises(ValueError, match="validation"):
        tune(rows, policy)
    assert "What is" not in capsys.readouterr().out


def test_blocks_uncertain_restart(collector, monkeypatch):
    async def crash(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(pilot.BedrockProvider, "complete", crash)
    with pytest.raises(SystemExit, match="interrupted"):
        heldout.main(LIVE)
    with pytest.raises(SystemExit, match="pending"):
        heldout.main(LIVE)
    heldout.preflight.assert_called_once()


def test_unpriced_rows_keep_accuracy_but_never_impute_cost(collector, locked):
    heldout.main(LIVE)
    _, policy = locked
    run = study.experiment().model_copy(
        update={"run_id": heldout.RUN_ID, "policy_digest": heldout.POLICY_DIGEST}
    )
    rows = heldout.read_matrix(heldout.RUN_ID)
    unpriced = [
        r.model_copy(update={"attempt": r.attempt.model_copy(update={"price": None})})
        for r in rows
    ]
    partial = heldout.evaluation(unpriced[:4] + rows[4:], run, policy)
    assert partial["coverage"]["scored_pairs"] == 119
    assert partial["coverage"]["priced_pairs"] == 118
    assert partial["strategies"]["ml"]["count"] == 118
    assert partial["all_scored_accuracy"]["ml"] == pytest.approx(60 / 119)
    unavailable = heldout.evaluation(unpriced, run, policy)
    assert "strategies" not in unavailable
    assert len(unavailable["all_scored_accuracy"]) == 6
    with pytest.raises(ValueError, match="duplicate"):
        heldout.evaluation(rows + [rows[0]], run, policy)
    with pytest.raises(ValueError, match="Missing"):
        heldout.evaluation(rows[:-1], run, policy)


def test_existing_results_block_new_collection(locked):
    heldout.OUTPUT.mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exist"):
        heldout.main(LIVE)
    heldout.preflight.assert_not_called()
