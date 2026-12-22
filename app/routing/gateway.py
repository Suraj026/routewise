import asyncio
import json
import logging
import random
from collections.abc import Callable
from decimal import Decimal
from hashlib import sha256
from time import perf_counter, time

from botocore.exceptions import BotoCoreError, ClientError

from app.cache.dynamodb import DynamoDBCache
from app.cache.keys import cache_key
from app.cache.memory import MemoryCache
from app.config import Settings
from app.observability.tracing import record
from app.providers.runtime import LiveProviders, aws_client
from app.routing.artifacts import PolicyConfig, load_policy
from app.routing.fallback import generate_with_fallback
from app.routing.policies import choose_small, rule_small
from app.schemas import (
    CacheStatus,
    ChatRequest,
    ChatResponse,
    Decision,
    Generation,
    ModelRef,
    Usage,
)

logger = logging.getLogger(__name__)
CACHE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    LookupError,
    RuntimeError,
    BotoCoreError,
    ClientError,
)


PROBE_USAGE = Usage(input_tokens=4096, output_tokens=256)


def probe_reservation(
    primaries, backup: ModelRef | None, cost: Callable
) -> Decimal | None:
    """Keep the offline estimate and the authenticated gateway quote identical."""
    reservation = Decimal(0)
    for primary in primaries:
        models = [primary]
        if backup and backup != primary:
            models.append(backup)
        costs = [cost(model, PROBE_USAGE) for model in models]
        if any(value is None or value <= 0 for value in costs):
            return None
        reservation = max(reservation, sum(costs))
    return reservation


class RoutingUnavailable(Exception):
    """The requested strategy has no usable model or policy."""


class Gateway:
    def __init__(self, settings: Settings, *, clock: Callable[[], float] = time):
        self.settings = settings
        self.clock = clock
        self.cache = None
        self.live = None
        self.endpoint_id = "fixture-v1"
        pair = None
        if settings.small_model and settings.strong_model:
            pair = (settings.small_model, settings.strong_model)

        self.policy: PolicyConfig | None = None
        try:
            self.policy = load_policy(
                settings.router_path,
                settings.policy_dir,
                settings.policy_digest,
                expected_pair=pair,
            )
        except (OSError, ImportError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Automatic routing unavailable (%s)", type(exc).__name__)

        if self.policy:
            pair = (self.policy.small, self.policy.strong)
        self.word_limit = self.policy.word_limit if self.policy else 94
        self.models = {}
        if settings.mode == "fixture":
            for i, role in enumerate(("small", "strong")):
                model_id = pair[i].model_id if pair else role
                self.models[role] = ModelRef(provider="fixture", model_id=model_id)
        elif settings.live_enabled:
            if not pair or (settings.mode == "local" and settings.small_model is None):
                raise ValueError("Configure a model pair for live serving")
            self.live = LiveProviders(settings, pair)
            self.models = {"small": pair[0], "strong": pair[1]}
            self.endpoint_id = json.dumps(self.live.endpoints, sort_keys=True)

        if settings.cache_enabled and self.models:
            if settings.mode != "aws":
                self.cache = MemoryCache(clock=clock)
            elif settings.cache_table:
                try:
                    self.cache = DynamoDBCache(
                        aws_client("dynamodb", settings.aws_region),
                        settings.cache_table,
                        clock=clock,
                    )
                except CACHE_ERRORS as exc:
                    logger.warning(
                        "DynamoDB cache unavailable (%s)", type(exc).__name__
                    )

    async def close(self):
        if self.live is not None:
            await self.live.close()
        if isinstance(self.cache, DynamoDBCache):
            self.cache.client.close()

    async def _cache_call(self, operation, *args, deadline: float):
        if not isinstance(self.cache, DynamoDBCache):
            return operation(*args)
        # Bound each optional network operation and preserve the request budget.
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.1:
            raise TimeoutError
        async with asyncio.timeout(min(0.5, remaining / 4)):
            return await asyncio.to_thread(operation, *args)

    @property
    def aliases(self) -> list[str]:
        if not self.models:
            return []
        names = [
            "routewise-small",
            "routewise-strong",
            "routewise-random",
            "routewise-rule",
        ]
        if self.policy and self.policy.threshold is not None:
            names.append("routewise-auto")
        return names

    def probe_profile(self) -> dict:
        """Reserve the more expensive possible route, including one distinct backup."""
        backup = (
            self.settings.fallback_model if self.settings.fallback_enabled else None
        )
        reservation = (
            probe_reservation(self.models.values(), backup, self.live.cost)
            if self.live is not None
            else Decimal(0)
        )
        profile = {
            "mode": self.settings.mode,
            "models": {k: m.model_dump() for k, m in self.models.items()},
            "fallback": backup.model_dump() if backup else None,
            "policy": self.settings.policy_digest if self.policy else None,
            "cache_enabled": self.cache is not None,
            "tracing_enabled": self.settings.langfuse_enabled,
            "input_allowance": PROBE_USAGE.input_tokens,
            "max_tokens": PROBE_USAGE.output_tokens,
            "reservation_usd": str(reservation) if reservation is not None else None,
        }
        fingerprint = sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
        return {**profile, "id": fingerprint}

    def decide(self, request: ChatRequest) -> Decision:
        start = perf_counter()
        if request.model not in self.aliases:
            raise RoutingUnavailable
        strategy = request.model.removeprefix("routewise-")
        confidence = threshold = None
        if strategy == "auto":
            strategy = "intelligent"
            if self.policy is None or self.policy.threshold is None:
                raise RoutingUnavailable
            threshold = self.policy.threshold
            try:
                probabilities = self.policy.pipeline.predict_proba(
                    [request.routing_text]
                )
                confidence = float(probabilities[0, 1])
                small = choose_small(confidence, threshold)
            except (ValueError, IndexError, TypeError) as exc:
                raise RoutingUnavailable from exc
        elif strategy == "rule":
            small = rule_small(request.routing_text, self.word_limit)
        elif strategy == "random":
            small = random.random() < self.settings.random_small_rate
        else:
            small = strategy == "small"

        role = "small" if small else "strong"
        return Decision(
            strategy=strategy,
            selected_role=role,
            selected_model=self.models[role],
            confidence=confidence,
            threshold=threshold,
            router_version=self.settings.policy_digest
            if self.policy
            else "baseline-v1",
            routing_ms=(perf_counter() - start) * 1000,
        )

    async def _generate(
        self,
        request: ChatRequest,
        model: ModelRef,
        timeout_s: float,
        *,
        request_id: str,
    ) -> Generation:
        if self.live is not None:
            adapter = self.live.clients[model.provider]
            answer = await adapter.complete(
                request, model, timeout_s, request_id=request_id
            )
            answer.estimated_cost_usd = self.live.cost(model, answer.usage)
            return answer
        return Generation(
            request_id=request_id,
            model=model,
            text=f"Synthetic fixture response from {model.model_id}.",
            finish_reason="stop",
            latency_ms=0,
            estimated_cost_usd=Decimal(0),
        )

    async def dispatch(
        self,
        request: ChatRequest,
        request_id: str,
        *,
        deadline: float | None = None,
        bypass_cache: bool = False,
    ) -> ChatResponse:
        loop = asyncio.get_running_loop()
        limit = loop.time() + self.settings.request_timeout_s
        deadline = limit if deadline is None else min(limit, deadline)
        if loop.time() >= deadline:
            raise TimeoutError
        async with asyncio.timeout_at(deadline):
            response = await self._dispatch(request, request_id, deadline, bypass_cache)
        if loop.time() >= deadline:
            raise TimeoutError
        return response

    async def _dispatch(
        self, request: ChatRequest, request_id: str, deadline: float, bypass_cache: bool
    ) -> ChatResponse:
        decision = self.decide(request)
        record(
            self.settings,
            request_id,
            "routing",
            strategy=decision.strategy,
            selected_role=decision.selected_role,
            provider=decision.selected_model.provider,
            model_id=decision.selected_model.model_id,
            confidence=decision.confidence,
            threshold=decision.threshold,
            duration_ms=decision.routing_ms,
        )
        status: CacheStatus = "bypass"
        if self.cache is not None and not bypass_cache:
            try:
                key = cache_key(
                    request,
                    decision,
                    self.settings,
                    endpoint_id=self.endpoint_id,
                    prompt_version=self.policy.version if self.policy else "v2",
                    word_limit=self.word_limit,
                )
                cached = await self._cache_call(self.cache.get, key, deadline=deadline)
                if cached is not None:
                    response = ChatResponse.from_generation(
                        decision, cached, request_id=request_id, cache_status="hit"
                    )
                    record(self.settings, request_id, "cache", cache_status="hit")
                    return response
                status = "miss"
            except CACHE_ERRORS as exc:
                logger.warning("Cache lookup bypassed (%s)", type(exc).__name__)

        record(self.settings, request_id, "cache", cache_status=status)

        answer, failed_primary = await generate_with_fallback(
            self._generate,
            request,
            decision.selected_model,
            settings=self.settings,
            request_id=request_id,
            deadline=deadline,
        )
        if (
            self.cache is not None
            and status == "miss"
            and failed_primary is None
            and answer.finish_reason == "stop"
            and answer.model == decision.selected_model
        ):
            try:
                await self._cache_call(
                    self.cache.put,
                    key,
                    answer,
                    self.clock() + self.settings.cache_ttl_s,
                    deadline=deadline,
                )
            except CACHE_ERRORS as exc:
                logger.warning("Cache write bypassed (%s)", type(exc).__name__)
                status = "bypass"
        primary_cost = None
        if self.live is not None and failed_primary is not None:
            primary_cost = self.live.cost(decision.selected_model, failed_primary.usage)
        return ChatResponse.from_generation(
            decision,
            answer,
            request_id=request_id,
            cache_status=status,
            fallback_used=failed_primary is not None,
            failed_primary=failed_primary,
            failed_primary_cost=primary_cost,
        )
