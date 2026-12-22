import json
import runpy
import sys
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from app.schemas import Generation, Usage
from evals import bedrock_pilot as cli
from evals.contracts import Question
from evals.prompts import build_request, prompt_digest, render_prompt
from evals.runner import RateLimits


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "preflight", Mock(side_effect=AssertionError("unexpected preflight"))
    )
    monkeypatch.setattr(
        cli, "create_client", Mock(side_effect=AssertionError("unexpected inference"))
    )
    monkeypatch.setattr(
        cli.boto3, "client", Mock(side_effect=AssertionError("unexpected AWS"))
    )


@pytest.fixture
def pilot(monkeypatch):
    rows = []
    for i in range(50):
        mmlu = i < 25
        dataset = "mmlu" if mmlu else "gsm8k"
        stem = f"private question {i}"
        choices = ("one", "two", "three", "four") if mmlu else None
        rows.append(
            Question(
                dataset=dataset,
                source_config="all" if mmlu else "main",
                source_revision=cli.SOURCE_REVISIONS[dataset],
                source_split="validation" if mmlu else "train",
                source_index=i,
                split="pilot",
                question=stem,
                choices=choices,
                ground_truth="A" if mmlu else "1",
                content_digest=prompt_digest(stem),
                rendered_prompt_digest=prompt_digest(
                    render_prompt(stem, choices, version="v2")
                ),
            )
        )
    monkeypatch.setattr(cli, "load_split", Mock(return_value=rows))
    monkeypatch.setattr("evals.runner.load_split", Mock(return_value=rows))
    return rows


def test_revised_pilot_configuration():
    run = cli.experiment()
    assert run.run_id == "pilot-oregon-v2"
    assert cli.MANIFEST == "benchmark-500-v2"
    assert cli.REPORT == Path("results/pilot-v2.json")
    assert run.max_tokens == {"mmlu": 2048, "gsm8k": 2048}
    assert run.template_version == "v2"
    assert run.extractor_version == "v1"


def test_revised_answer_instructions(pilot):
    run = cli.experiment()
    mmlu = build_request(pilot[0], run).routing_text
    gsm8k = build_request(pilot[-1], run).routing_text
    for letter in "ABCD":
        assert f"Answer: {letter}" in mmlu
    assert "option text" in mmlu
    assert "#### " in gsm8k and "four hash" in gsm8k
    for prompt in (mmlu, gsm8k):
        assert "exactly one line" in prompt
    with pytest.raises(ValueError, match="version"):
        render_prompt("question", None, version="unknown")


def test_offline_actions(pilot, capsys):
    cli.main(["estimate"])
    assert "0.272384" in capsys.readouterr().out
    cli.main(["status"])
    assert "not_started" in capsys.readouterr().out
    assert not Path("data").exists()
    with pytest.raises(SystemExit, match="No local attempts"):
        cli.main(["verify"])


@pytest.mark.parametrize(
    "args",
    [
        ["run"],
        ["run", "--live"],
        ["run", "--budget-usd", "1"],
        ["run", "--live", "--budget-usd", "0"],
        ["run", "--live", "--budget-usd", "NaN"],
        ["run", "--live", "--budget-usd", "oops"],
        ["status", "--live"],
    ],
)
def test_no_accidental_live_calls(args):
    with pytest.raises(SystemExit):
        cli.main(args)
    cli.preflight.assert_not_called()
    cli.create_client.assert_not_called()


def test_preflight_only(pilot):
    cli.preflight.side_effect = None
    cli.main(["preflight"])
    cli.preflight.assert_called_once()
    cli.create_client.assert_not_called()
    assert not Path("data/runs").exists()


def test_reject_incomplete_pilot(pilot):
    pilot.pop()
    with pytest.raises(SystemExit, match="50"):
        cli.main(["estimate"])


def test_reject_large_prompt(pilot):
    pilot[0] = pilot[0].model_copy(update={"question": "x" * 4096})
    with pytest.raises(SystemExit, match="allowance"):
        cli.main(["estimate"])


def test_error_does_not_leak_aws_payload(pilot):
    cli.preflight.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "private detail"}},
        "ListServiceQuotas",
    )
    with pytest.raises(SystemExit, match="AccessDenied") as exc:
        cli.main(["preflight"])
    assert "private detail" not in str(exc.value)
    cli.preflight.side_effect = NoCredentialsError()
    with pytest.raises(SystemExit, match="NoCredentialsError"):
        cli.main(["preflight"])


def test_existing_report_blocks_new_run(pilot):
    cli.REPORT.parent.mkdir()
    cli.REPORT.write_text("existing report")
    with pytest.raises(SystemExit, match="already exists"):
        cli.main(["run", "--live", "--budget-usd", "1"])
    cli.preflight.assert_not_called()


def test_live_path_with_fake_provider(pilot, monkeypatch, capsys):
    cli.preflight.side_effect = None
    cli.preflight.return_value = {
        (m.provider, m.model_id): RateLimits(
            requests_per_minute=1000000, tokens_per_minute=1000000000
        )
        for m in cli.MODELS
    }
    cli.create_client.side_effect = None
    calls = []

    class Stub:
        def __init__(self, client):
            pass

        async def count_tokens(self, *args):
            raise AssertionError("CountTokens is unavailable")

        async def complete(self, request, model, timeout_s, *, request_id):
            assert request.max_tokens == 2048
            calls.append(request_id)
            return Generation(
                request_id=request_id,
                upstream_request_id="mock-" + request_id,
                model=model,
                text="private response",
                finish_reason="stop",
                latency_ms=5,
                usage=Usage(input_tokens=10, output_tokens=3),
            )

    monkeypatch.setattr(cli, "BedrockProvider", Stub)
    original = Path("results/pilot.json")
    original.parent.mkdir()
    original.write_text("preserve me")
    args = ["run", "--live", "--budget-usd", "0.60"]
    cli.main(args)
    assert len(calls) == 150
    cli.main(args)
    assert len(calls) == 150
    cli.main(["status"])
    output = capsys.readouterr().out
    assert "private" not in output
    assert '"upstream_ids": 150' in output
    path = Path("results/pilot-v2.json")
    assert original.read_text() == "preserve me"
    report = json.loads(path.read_text())
    assert len(report["decision"]["comparisons"]) == 3
    assert report["decision"]["common_count"] == 50
    assert report["decision"]["selected"] is None
    assert "private" not in path.read_text()
    assert Decimal(report["collection"]["estimated_usd"]) > 0
    cli.main(["report"])
    cli.boto3.client.side_effect = None
    cw = cli.boto3.client.return_value
    cw.get_metric_statistics.return_value = {"Datapoints": [{"Sum": 50}]}
    cli.main(["verify"])
    assert cw.get_metric_statistics.call_count == 3
    assert '"Invocations": 50' in capsys.readouterr().out
    path.write_text("previous")
    with pytest.raises(SystemExit, match="overwrite"):
        cli.main(["report"])
    with monkeypatch.context() as patch:
        patch.setattr(cli, "read_matrix", lambda run_id: [])
        with pytest.raises(SystemExit, match="mismatched"):
            cli.main(["report"])
    monkeypatch.setattr(cli, "REGION", "other")
    with pytest.raises(SystemExit, match="Unexpected pilot"):
        cli.main(["status"])


def test_unresolved_attempt_does_not_generate_report(pilot, monkeypatch, capsys):
    cli.preflight.side_effect = None
    cli.preflight.return_value = {
        (m.provider, m.model_id): RateLimits(
            requests_per_minute=10, tokens_per_minute=100000
        )
        for m in cli.MODELS
    }
    cli.create_client.side_effect = None

    async def crash(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(cli.BedrockProvider, "complete", crash)
    args = ["run", "--live", "--budget-usd", "1"]
    with pytest.raises(SystemExit, match="interrupted"):
        cli.main(args)
    cli.main(["status"])
    assert '"pending": 1' in capsys.readouterr().out
    with pytest.raises(SystemExit, match="incomplete"):
        cli.main(["report"])
    with pytest.raises(SystemExit, match="pending"):
        cli.main(args)
    cli.preflight.assert_called_once()
    assert not Path("results/pilot-v2.json").exists()


def test_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bedrock_pilot", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(cli.__file__, run_name="__main__")
    assert exc.value.code == 0
    assert "preflight" in capsys.readouterr().out
