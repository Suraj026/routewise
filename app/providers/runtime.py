from contextlib import closing
from decimal import Decimal

import boto3
import httpx
from botocore.config import Config
from pydantic import SecretStr

from app.config import Settings
from app.providers.bedrock import BedrockProvider, create_client
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider
from app.providers.pricing import estimate, get_price
from app.schemas import ModelRef, Usage


def aws_client(service: str, region: str):
    return boto3.client(
        service,
        region_name=region,
        config=Config(
            connect_timeout=1, read_timeout=1, retries={"total_max_attempts": 1}
        ),
    )


def secure_parameter(ssm, name: str) -> SecretStr:
    value = ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]
    if value["Type"] != "SecureString":
        raise ValueError("Expected an encrypted parameter")
    return SecretStr(value["Value"])


def runtime_settings(settings: Settings) -> Settings:
    """Resolve configured AWS SecureStrings once on first use."""
    if settings.mode != "aws" or not settings.live_enabled:
        return settings
    names = {"gateway_token": settings.gateway_token_parameter}
    if settings.fallback_enabled and settings.fallback_model:
        provider = settings.fallback_model.provider
        if provider == "groq":
            names["groq_api_key"] = settings.groq_api_key_parameter
        elif provider == "openrouter":
            names["openrouter_api_key"] = settings.openrouter_api_key_parameter
    if not any(names.values()):
        return settings
    secrets = {}
    with closing(aws_client("ssm", settings.aws_region)) as ssm:
        for field, name in names.items():
            if name:
                secrets[field] = secure_parameter(ssm, name)
    return settings.model_copy(update=secrets)


class LiveProviders:
    def __init__(self, settings: Settings, pair: tuple[ModelRef, ModelRef]):
        self.settings = settings
        models = list(pair)
        if settings.fallback_enabled and settings.fallback_model:
            models.append(settings.fallback_model)
        self.prices = settings.prices_for(models)
        providers = {m.provider for m in models}
        if "fixture" in providers:
            raise ValueError("Live serving requires real models")
        if settings.mode == "aws" and any(m.provider != "bedrock" for m in pair):
            raise ValueError("AWS serving requires a Bedrock pair")
        self.clients = {}
        self.endpoints = {}
        self.http = None
        if "bedrock" in providers:
            endpoint = settings.bedrock_endpoint
            if endpoint:
                url = httpx.URL(endpoint)
                if url.scheme != "https" or not url.host or url.userinfo or url.query:
                    raise ValueError("Expected a trusted HTTPS Bedrock endpoint")
            client = create_client(
                settings.aws_region,
                timeout_s=settings.primary_timeout_s,
                endpoint_url=endpoint,
            )
            self.clients["bedrock"] = BedrockProvider(client)
            self.endpoints["bedrock"] = (
                endpoint or f"bedrock-runtime.{settings.aws_region}"
            )

        if providers & {"groq", "openrouter"}:
            self.http = httpx.AsyncClient(trust_env=False)
        if "groq" in providers:
            if not settings.groq_api_key:
                raise ValueError("Missing Groq key")
            self.clients["groq"] = GroqProvider(
                self.http,
                api_key=settings.groq_api_key.get_secret_value(),
                endpoint=settings.groq_endpoint,
            )
            self.endpoints["groq"] = settings.groq_endpoint
        if "openrouter" in providers:
            if not settings.openrouter_api_key or not settings.openrouter_upstream:
                raise ValueError("Missing OpenRouter key or upstream")
            self.clients["openrouter"] = OpenRouterProvider(
                self.http,
                api_key=settings.openrouter_api_key.get_secret_value(),
                upstream=settings.openrouter_upstream,
                endpoint=settings.openrouter_endpoint,
            )
            self.endpoints["openrouter"] = (
                f"{settings.openrouter_endpoint}#{settings.openrouter_upstream}"
            )

    def cost(self, model: ModelRef, usage: Usage) -> Decimal | None:
        price = get_price(
            self.prices, model, self.settings.aws_region, self.settings.service_tier
        )
        return estimate(usage, price)

    async def close(self):
        if self.http is not None:
            await self.http.aclose()
        if "bedrock" in self.clients:
            self.clients["bedrock"].client.close()
