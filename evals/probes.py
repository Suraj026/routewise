import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from math import ceil
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field, computed_field

from app.config import Settings
from app.schemas import CacheStatus, ChatResponse, ChatUsage, FailureCategory, ModelRef

PROMPTS = (
    "Name the capital of Portugal in one word.",
    "Write a one-sentence definition of evaporation.",
    "Translate 'good evening' into Italian.",
    "List the first five positive multiples of seven.",
    "What is the next term in 4, 9, 16, 25? Explain briefly.",
    "Sort pear, lime, mango and apple alphabetically.",
    "Explain the difference between a byte and a bit.",
    "Give an example of a reversible physical change.",
    "Describe the purpose of an index in a database in two sentences.",
    "Suggest a title for a short article about migrating birds.",
    "A bus departs at 18:45 and travels for 105 minutes. When does it arrive?",
    "How many 12 cm squares fit on a 60 cm by 84 cm board without overlap?",
    "A price rises by 20 percent then falls by 20 percent. Explain the net change.",
    "If every glint is a pebble and no pebble floats, can a glint float? Why?",
    "Compare a median and a mean for the values 1, 2, 3, 4, 100.",
    "Three independent fair coins are tossed. What is the probability of two heads?",
    "Explain why shadows change length during the day in two sentences.",
    "Two cyclists start 75 km apart and ride toward each other at 12 and 13 km/h. When do they meet?",
    "A recipe uses 350 grams of flour for 14 rolls. How much is needed for 22 rolls?",
    "Compare queue and stack removal order using a three-item example.",
)


@dataclass(frozen=True)
class Case:
    scenario: str
    strategy: str
    pair_id: int
    prompt: str


class ProbeProfile(BaseModel, allow_inf_nan=False):
    """Only retain known fields from the authenticated readiness response."""

    id: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: Literal["fixture", "local", "aws"]
    cache_enabled: bool = Field(strict=True)
    tracing_enabled: bool = False
    models: dict[Literal["small", "strong"], ModelRef] | None = None
    fallback: ModelRef | None = None
    policy: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    input_allowance: int = Field(default=4096, gt=0)
    max_tokens: int = Field(strict=True, gt=0, le=256)
    reservation_usd: Decimal = Field(ge=0)


def workload(seed: int, namespace: str) -> list[Case]:
    cases = [
        Case("latency", strategy, i, text)
        for i, text in enumerate(PROMPTS)
        for strategy in ("strong", "intelligent")
    ]
    Random(seed).shuffle(cases)
    for scenario in ("first", "repeat"):
        for i in range(10):
            text = f"Return only the last two characters of ticket {namespace}-{i:02}."
            cases.append(Case(scenario, "intelligent", i, text))
    return cases


class LiveProbe(BaseModel, extra="forbid", allow_inf_nan=False):
    probe_id: str
    pair_id: int
    scenario: Literal["latency", "first", "repeat"]
    environment: Literal["fixture", "local", "aws"]
    strategy: Literal["strong", "intelligent"]
    wall_ms: float = Field(ge=0)
    request_id: str | None = None
    trace_id: str | None = None
    http_status: int | None = None
    error: Literal["timeout", "transport", "http", "invalid_response"] | None = None
    selected_model: ModelRef | None = None
    served_model: ModelRef | None = None
    routing_ms: float | None = None
    cache_status: CacheStatus | None = None
    attempts: list[FailureCategory | Literal["success", "cancelled"]] | None = None
    usage: ChatUsage | None = None
    failed_primary_usage: ChatUsage | None = None
    estimated_cost_usd: Decimal | None = None
    cost_complete: bool = False

    @computed_field
    @property
    def fallback_attempted(self) -> bool | None:
        return None if self.attempts is None else len(self.attempts) == 2

    @computed_field
    @property
    def fallback_succeeded(self) -> bool | None:
        return self.fallback_attempted and self.attempts[-1] == "success"


async def _measure(client, case, profile, mode):
    params = {
        "model": "routewise-strong" if case.strategy == "strong" else "routewise-auto",
        "messages": [{"role": "user", "content": case.prompt}],
        "max_tokens": profile.max_tokens,
        "temperature": 0.0,
    }
    headers = {"X-RouteWise-Probe": profile.id}
    if case.scenario == "latency":
        headers["Cache-Control"] = "no-store"
    info = {
        "probe_id": f"{case.scenario}-{case.strategy}-{case.pair_id}",
        "pair_id": case.pair_id,
        "scenario": case.scenario,
        "strategy": case.strategy,
        "environment": mode,
    }
    start = perf_counter()
    try:
        response = await client.post(
            "v1/chat/completions", json=params, headers=headers
        )
    except httpx.TransportError as exc:
        error = "timeout" if isinstance(exc, httpx.TimeoutException) else "transport"
        return LiveProbe(**info, wall_ms=(perf_counter() - start) * 1000, error=error)
    info.update(
        wall_ms=(perf_counter() - start) * 1000, http_status=response.status_code
    )
    rid = response.headers.get("x-request-id", "")
    if re.fullmatch("[a-f0-9]{32}", rid):
        info["request_id"] = rid
        if profile.tracing_enabled:
            info["trace_id"] = rid
    try:
        attempts = response.headers.get("x-routewise-attempts")
        statuses = attempts.split(",") if attempts else []
        if not response.is_success:
            return LiveProbe(
                **info,
                error="http",
                attempts=statuses if attempts is not None else None,
                cache_status=response.headers.get("x-routewise-cache"),
            )
        result = ChatResponse.model_validate_json(response.content)
        route = result.routing
        if (
            route.request_id != info.get("request_id")
            or route.strategy != case.strategy
            or route.synthetic != (mode == "fixture")
            or (case.scenario == "latency" and route.cache_status != "bypass")
        ):
            return LiveProbe(**info, error="invalid_response")
        expected = [] if route.cache_status == "hit" else ["success"]
        if route.fallback_used:
            expected.insert(0, route.fallback_reason)
        if statuses != expected:
            return LiveProbe(**info, error="invalid_response")
        return LiveProbe(
            **info,
            selected_model=route.selected_model,
            served_model=ModelRef(
                provider=route.served_provider, model_id=route.served_model
            ),
            routing_ms=route.routing_ms,
            cache_status=route.cache_status,
            attempts=statuses,
            usage=result.usage,
            failed_primary_usage=route.failed_primary_usage,
            estimated_cost_usd=route.estimated_cost_usd,
            cost_complete=route.cost_complete,
        )
    except ValueError:
        return LiveProbe(**info, error="invalid_response")


def summarize(rows: list[LiveProbe]) -> dict:
    successful = [r for r in rows if r.error is None and r.http_status == 200]
    timings = {}
    paired = {}
    for strategy in ("strong", "intelligent"):
        paired[strategy] = {
            r.pair_id: r
            for r in successful
            if r.scenario == "latency" and r.strategy == strategy
        }
    common = paired["strong"].keys() & paired["intelligent"].keys()
    for strategy, group in paired.items():
        times = sorted(group[i].wall_ms for i in common)
        overhead = [
            group[i].routing_ms for i in common if group[i].routing_ms is not None
        ]
        timings[strategy] = {
            "count": len(times),
            "mean_ms": fmean(times) if times else None,
            "p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
            "mean_routing_ms": fmean(overhead) if overhead else None,
        }
    lookups = [
        r for r in rows if r.scenario != "latency" and r.cache_status in {"hit", "miss"}
    ]
    hits = sum(r.cache_status == "hit" for r in lookups)
    recoveries = [r for r in rows if r.fallback_attempted]
    recovered = sum(r.fallback_succeeded for r in recoveries)
    return {
        "attempted": len(rows),
        "successful": len(successful),
        "failed": len(rows) - len(successful),
        "success_rate": len(successful) / len(rows) if rows else None,
        "timeouts": sum(r.error == "timeout" or r.http_status == 504 for r in rows),
        "matched_pairs": len(common),
        "latency": timings,
        "fallback_attempts": len(recoveries),
        "fallback_successes": recovered,
        "fallback_success_rate": recovered / len(recoveries) if recoveries else None,
        "unknown_attempts": sum(r.attempts is None for r in rows),
        "cache_lookups": len(lookups),
        "cache_hits": hits,
        "cache_hit_rate": hits / len(lookups) if lookups else None,
        "first_misses": sum(
            r.scenario == "first" and r.cache_status == "miss" for r in rows
        ),
        "repeat_hits": sum(
            r.scenario == "repeat" and r.cache_status == "hit" for r in successful
        ),
        "trace_ids": sum(r.trace_id is not None for r in rows),
        "known_cost_usd": str(sum((r.estimated_cost_usd or Decimal(0)) for r in rows)),
        "incomplete_costs": sum(not r.cost_complete for r in rows),
    }


async def probe(
    base_url: str,
    seed: int,
    *,
    settings: Settings | None = None,
    live: bool = False,
    budget_usd: Decimal | None = None,
    output: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    interval_s: float = 0,
) -> list[LiveProbe]:
    """Run once. Only explicit live mode plus a full reservation permits paid inference."""
    settings = settings or Settings()
    url = httpx.URL(base_url)
    if (
        not url.host
        or url.userinfo
        or url.query
        or url.fragment
        or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.host in {"127.0.0.1", "::1", "localhost"})
        )
    ):
        raise ValueError(
            "Use HTTPS or a loopback URL without credentials, query or fragment"
        )
    if not settings.gateway_token:
        raise ValueError("Set ROUTEWISE_GATEWAY_TOKEN")
    if live and (budget_usd is None or not budget_usd.is_finite() or budget_usd <= 0):
        raise ValueError("Live probes require a positive --budget-usd")
    run_id = uuid4().hex
    cases = workload(seed, run_id)
    output = output or Path("data/probes") / run_id
    async with httpx.AsyncClient(
        base_url=url,
        headers={
            "Authorization": "Bearer " + settings.gateway_token.get_secret_value()
        },
        timeout=settings.request_timeout_s + 5,
        trust_env=False,
        follow_redirects=False,
        transport=transport,
    ) as client:
        health = await client.get("health", headers={"X-RouteWise-Probe": "inspect"})
        if health.status_code != 200:
            raise ValueError(f"Gateway health check failed (HTTP {health.status_code})")
        data = health.json()
        mode = data.get("mode") if isinstance(data, dict) else None
        if mode not in ("fixture", "local", "aws") or (mode != "fixture") != live:
            raise ValueError("Gateway mode does not match the explicit probe mode")
        if not data.get("router_available"):
            raise ValueError("Load the frozen router before probing")
        try:
            profile = ProbeProfile.model_validate(data.get("probe"))
        except ValueError:
            raise ValueError(
                "Invalid probe configuration or missing reference price"
            ) from None
        if mode != profile.mode:
            raise ValueError("Gateway and probe modes disagree")
        if not profile.cache_enabled:
            raise ValueError("Enable the gateway cache before probing")
        reserve = profile.reservation_usd
        total = len(cases) * reserve
        if live and (reserve <= 0 or total > budget_usd):
            raise ValueError(
                f"Need an estimated USD reservation of {total} for {len(cases)} requests"
            )
        output.mkdir(parents=True, exist_ok=False)
        rows = []
        metadata = {
            "run_id": run_id,
            "started_at": datetime.now(UTC).isoformat(),
            "interval_s": interval_s,
            "seed": seed,
            "environment": mode,
            "profile": profile.model_dump(mode="json"),
            "budget_usd": str(budget_usd) if live else None,
            "planned": len(cases),
            "reserved_usd": str(total),
        }
        with (output / "ledger.jsonl").open("x", encoding="utf-8") as ledger:
            print(json.dumps(metadata), file=ledger, flush=True)
            ready = perf_counter()
            for i, case in enumerate(cases, 1):
                if ready > perf_counter():
                    await asyncio.sleep(ready - perf_counter())
                print(
                    json.dumps({"dispatch": i, "reserved_usd": str(reserve * i)}),
                    file=ledger,
                    flush=True,
                )
                ready = perf_counter() + interval_s
                row = await _measure(client, case, profile, mode)
                rows.append(row)
                print(row.model_dump_json(), file=ledger, flush=True)
                if (
                    row.http_status in {400, 401, 403}
                    or (row.estimated_cost_usd or 0) > reserve
                ):
                    break
    report = {
        **metadata,
        **summarize(rows),
        "skipped": len(cases) - len(rows),
        "finished_at": datetime.now(UTC).isoformat(),
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--budget-usd")
    parser.add_argument(
        "--output", type=Path, default=Path("data/probes") / uuid4().hex
    )
    args = parser.parse_args()
    try:
        if args.budget_usd is not None:
            args.budget_usd = Decimal(args.budget_usd)
        asyncio.run(probe(**vars(args)))
    except InvalidOperation:
        parser.error("Expected a decimal --budget-usd")
    except (ValueError, FileExistsError, httpx.HTTPError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
    print("Probe results", args.output)
    print((args.output / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
