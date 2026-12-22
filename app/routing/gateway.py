import asyncio
import logging
import random
from collections.abc import Callable
from decimal import Decimal
from time import perf_counter, time

from app.cache.keys import cache_key
from app.cache.memory import MemoryCache
from app.config import Settings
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
)

logger = logging.getLogger(__name__)


class RoutingUnavailable(Exception):
    """The requested strategy has no usable model or policy."""


class Gateway:
    def __init__(self, settings: Settings, *, clock: Callable[[], float] = time):
        self.settings = settings
        self.clock = clock
        self.cache = MemoryCache(clock=clock) if settings.cache_enabled else None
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
        return Generation(
            request_id=request_id,
            model=model,
            text=f"Synthetic fixture response from {model.model_id}.",
            finish_reason="stop",
            latency_ms=0,
            estimated_cost_usd=Decimal(0),
        )

    async def dispatch(
        self, request: ChatRequest, request_id: str, *, deadline: float | None = None
    ) -> ChatResponse:
        loop = asyncio.get_running_loop()
        limit = loop.time() + self.settings.request_timeout_s
        deadline = limit if deadline is None else min(limit, deadline)
        if loop.time() >= deadline:
            raise TimeoutError
        async with asyncio.timeout_at(deadline):
            response = await self._dispatch(request, request_id, deadline)
        if loop.time() >= deadline:
            raise TimeoutError
        return response

    async def _dispatch(
        self, request: ChatRequest, request_id: str, deadline: float
    ) -> ChatResponse:
        decision = self.decide(request)
        status: CacheStatus = "bypass"
        if self.cache is not None:
            try:
                key = cache_key(
                    request,
                    decision,
                    self.settings,
                    endpoint_id="fixture-v1",
                    prompt_version=self.policy.version if self.policy else "v2",
                    word_limit=self.word_limit,
                )
                cached = self.cache.get(key)
                if cached is not None:
                    return ChatResponse.from_generation(
                        decision, cached, request_id=request_id, cache_status="hit"
                    )
                status = "miss"
            except Exception as exc: 
                logger.warning("Cache lookup bypassed (%s)", type(exc).__name__)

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
                self.cache.put(
                    key, answer, expires_at=self.clock() + self.settings.cache_ttl_s
                )
            except Exception as exc:  
                logger.warning("Cache write bypassed (%s)", type(exc).__name__)
                status = "bypass"
        return ChatResponse.from_generation(
            decision,
            answer,
            request_id=request_id,
            cache_status=status,
            fallback_used=failed_primary is not None,
            failed_primary=failed_primary,
        )
