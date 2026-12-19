import os

import pytest
from pydantic import ValidationError

from app.config import Settings, load_settings


@pytest.fixture(autouse=True)
def clean_config_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    for key in list(os.environ):
        if key.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(key, raising=False)


def test_offline_default():
    settings = load_settings()

    assert settings.mode == "fixture"
    assert settings.aws_region == "us-east-1"
    assert settings.request_timeout_s == 24.0
    assert settings.primary_timeout_s == 14.0
    assert settings.fallback_timeout_s == 8.0
    assert settings.max_retries == 0
    assert settings.cache_enabled is True
    assert settings.cache_ttl_s == 900
    assert settings.log_level == "INFO"


@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.5, 0.95, 1.0])
def test_threshold_validation(threshold):
    settings = Settings(routing_threshold=threshold)

    assert settings.routing_threshold == threshold


@pytest.mark.parametrize("threshold", [-0.1, 1.1, -1.0, 2.0])
def test_invalid_threshold(threshold):
    with pytest.raises(ValidationError, match="routing_threshold"):
        Settings(routing_threshold=threshold)


def test_environment_override(monkeypatch):
    monkeypatch.setenv("ROUTEWISE_ROUTING_THRESHOLD", "0.8")

    settings = load_settings()

    assert settings.routing_threshold == 0.8


@pytest.mark.parametrize("mode", ["fixture", "local", "aws"])
def test_valid_mode(mode):
    assert Settings(mode=mode).mode == mode


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mode", "online"),
        ("aws_region", ""),
        ("aws_region", "   "),
        ("max_retries", -1),
        ("max_retries", 3),
        ("cache_enabled", "maybe"),
        ("cache_ttl_s", 0),
        ("cache_ttl_s", -1),
        ("cache_ttl_s", float("inf")),
        ("cache_ttl_s", float("nan")),
        ("log_level", "VERBOSE"),
    ],
)
def test_invalid_settings(field, value):
    with pytest.raises(ValidationError) as exc:
        Settings(**{field: value})

    assert (field,) in [error["loc"] for error in exc.value.errors()]


@pytest.mark.parametrize(
    "field",
    [
        "request_timeout_s",
        "primary_timeout_s",
        "fallback_timeout_s",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_timeout(field, value):
    with pytest.raises(ValidationError) as exc:
        Settings(**{field: value})

    assert (field,) in [error["loc"] for error in exc.value.errors()]


@pytest.mark.parametrize("budget", [21, 22])
def test_invalid_timeout_budget(budget):
    with pytest.raises(ValidationError, match="request_timeout_s") as exc:
        Settings(
            request_timeout_s=budget,
            primary_timeout_s=14.0,
            fallback_timeout_s=8.0,
        )

    assert exc.value.errors()[0]["loc"] == ()


def test_valid_timeout_budget():
    settings = Settings(
        request_timeout_s=23,
        primary_timeout_s=14,
        fallback_timeout_s=8,
    )

    assert settings.request_timeout_s == 23


def test_settings_precedence(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        "ROUTEWISE_ROUTING_THRESHOLD=0.3\nROUTEWISE_CACHE_ENABLED=false\n",
        encoding="utf-8",
    )

    assert load_settings().routing_threshold == 0.3
    assert load_settings().cache_enabled is False

    monkeypatch.setenv("ROUTEWISE_ROUTING_THRESHOLD", "0.7")

    assert load_settings().routing_threshold == 0.7
    assert Settings(routing_threshold=0.9).routing_threshold == 0.9
