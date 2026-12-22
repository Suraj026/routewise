import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, load_settings
from app.schemas import ModelRef


@pytest.fixture(autouse=True)
def clean_config_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    for key in list(os.environ):
        if key.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(key, raising=False)


def test_offline_default():
    settings = load_settings()

    assert settings.mode == "fixture"
    assert settings.routing_threshold == 0.5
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


def test_gateway_token_stays_out_of_config_output(monkeypatch):
    token = "example-test-token-1234567890-abcdef"
    monkeypatch.setenv("ROUTEWISE_GATEWAY_TOKEN", token)
    settings = load_settings()
    assert settings.gateway_token.get_secret_value() == token
    assert token not in repr(settings)
    assert "gateway_token" not in settings.model_dump()
    assert token not in settings.model_dump_json()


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


def test_default_pilot_models():
    settings = Settings()

    assert [(model.provider, model.model_id) for model in settings.pilot_models] == [
        ("bedrock", "openai.gpt-oss-20b-1:0"),
        ("bedrock", "openai.gpt-oss-120b-1:0"),
        ("bedrock", "qwen.qwen3-235b-a22b-2507-v1:0"),
    ]


def test_duplicate_pilot_models():
    model_a = ModelRef(provider="bedrock", model_id="model_a")
    model_b = ModelRef(provider="bedrock", model_id="  model_a  ")
    with pytest.raises(ValidationError, match="Duplicate"):
        Settings(pilot_models=[model_a, model_b])


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_pilot_models(count):
    with pytest.raises(ValidationError, match="pilot_models"):
        Settings(pilot_models=Settings().pilot_models[:count])


def test_default_serving_models():
    settings = Settings()

    assert settings.small_model is None
    assert settings.strong_model is None
    assert settings.fallback_model is None
    assert settings.fallback_enabled is False


@pytest.mark.parametrize(
    "field",
    ["small_model", "strong_model"],
)
def test_incomplete_serving_pair(field):
    model = ModelRef(provider="fixture", model_id="a")

    with pytest.raises(ValidationError, match="together"):
        Settings(**{field: model})


def test_identical_serving_models():
    model = ModelRef(provider="fixture", model_id="a")

    with pytest.raises(ValidationError, match="different"):
        Settings(small_model=model, strong_model=model)


def test_fallback_requires_model():
    with pytest.raises(ValidationError, match="fallback_model"):
        Settings(fallback_enabled=True)


def test_model_overrides(monkeypatch):
    monkeypatch.setenv(
        "ROUTEWISE_SMALL_MODEL",
        '{"provider":"groq","model_id":"a"}',
    )

    monkeypatch.setenv(
        "ROUTEWISE_STRONG_MODEL",
        '{"provider":"bedrock","model_id":"a"}',
    )

    monkeypatch.setenv(
        "ROUTEWISE_FALLBACK_MODEL",
        '{"provider":"openrouter","model_id":"b"}',
    )

    monkeypatch.setenv(
        "ROUTEWISE_FALLBACK_ENABLED",
        "true",
    )

    settings = load_settings()

    assert settings.small_model.provider == "groq"
    assert settings.strong_model.provider == "bedrock"
    assert settings.fallback_enabled is True
    assert settings.fallback_model.model_id == "b"


def test_fixture_without_prices():
    settings = load_settings()

    assert settings.prices_for([]) == {}


@pytest.mark.parametrize("mode", ["local", "aws"])
def test_live_requires_prices(mode):
    settings = Settings(mode=mode)

    with pytest.raises(ValueError, match="pricing_file"):
        settings.prices_for(settings.pilot_models)


def test_blank_service_tier():
    with pytest.raises(ValidationError, match="service_tier"):
        Settings(service_tier="   ")


def test_live_checks_requested_models(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text("[]", encoding="utf-8")

    settings = Settings(mode="local", pricing_file=path)

    with pytest.raises(ValueError, match="Missing price"):
        settings.prices_for(settings.pilot_models)


def test_env_example_loads_offline(tmp_path):
    example = Path(__file__).resolve().parents[1] / ".env.example"
    (tmp_path / ".env").write_bytes(example.read_bytes())

    settings = load_settings()

    assert settings.mode == "fixture"
    assert settings.fallback_enabled is False
    assert settings.pricing_file is None
    assert settings.prices_for(settings.pilot_models) == {}


def test_fixture_catalog_covers_requested_model():
    catalog = Path(__file__).resolve().parents[1] / "config" / "pricing.example.json"
    settings = Settings(pricing_file=catalog)
    model = ModelRef(provider="fixture", model_id="small")

    prices = settings.prices_for([model])

    assert (
        prices[("fixture", "small", "us-east-1", "standard")].price_id
        == "fixture-small-v1"
    )
