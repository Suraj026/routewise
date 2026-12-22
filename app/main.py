import asyncio
import re
from contextlib import asynccontextmanager
from secrets import compare_digest
from uuid import uuid4

import httpx
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mangum import Mangum

from app.config import Settings, load_settings
from app.providers.runtime import runtime_settings
from app.routing.gateway import Gateway, RoutingUnavailable
from app.schemas import ChatRequest, ChatResponse, ErrorResponse, ProviderError

MAX_BODY_BYTES = 32 * 1024
SETUP_ERRORS = (
    ValueError,
    OSError,
    KeyError,
    BotoCoreError,
    ClientError,
    httpx.InvalidURL,
)


def _error(request: Request, status: int) -> JSONResponse:
    request_id = request.state.request_id
    body = ErrorResponse.for_status(status, request_id=request_id)
    headers = {"X-Request-ID": request_id}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        body.model_dump(mode="json"), status_code=status, headers=headers
    )


def _authorized(request: Request, token: str) -> bool:
    headers = request.headers.getlist("authorization")
    if len(headers) != 1:
        return False
    scheme, _, credential = headers[0].partition(" ")
    return (
        scheme.lower() == "bearer"
        and credential.isascii()
        and compare_digest(credential.lstrip(" "), token)
    )


def create_app(settings: Settings) -> FastAPI:
    live = settings.live_enabled and settings.mode != "fixture"
    resolved = None if live and settings.mode == "aws" else settings
    gateway = None if live else Gateway(settings)
    startup = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            if gateway is not None:
                await gateway.close()

    app = FastAPI(title="RouteWise", lifespan=lifespan)

    async def authorize(request: Request) -> int | None:
        nonlocal resolved, gateway
        if resolved is None:
            async with startup:
                if resolved is None:
                    resolved = await asyncio.to_thread(runtime_settings, settings)
        secret = resolved.gateway_token
        token = secret.get_secret_value() if secret else ""
        if not re.fullmatch(r"[A-Za-z0-9._~+/-]{32,}=*", token):
            return 503
        if not _authorized(request, token):
            return 401
        if gateway is None:
            async with startup:
                if gateway is None:
                    gateway = await asyncio.to_thread(Gateway, resolved)
        return None

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        # Authenticate before FastAPI reads or validates a chat body.
        deadline = asyncio.get_running_loop().time() + settings.request_timeout_s
        request.state.deadline = deadline
        request.state.request_id = uuid4().hex
        if request.scope["scheme"] != "https" and (
            request.client is None or request.client.host not in {"127.0.0.1", "::1"}
        ):
            return _error(request, 400)
        try:
            async with asyncio.timeout_at(deadline):
                try:
                    error = await authorize(request)
                except SETUP_ERRORS:
                    return _error(request, 503)
                if error:
                    return _error(request, error)
                if request.method == "POST":
                    size = request.headers.get("content-length", "0")
                    if not size.isascii() or not size.isdecimal() or len(size) > 10:
                        return _error(request, 400)
                    if (
                        int(size) > MAX_BODY_BYTES
                        or len(await request.body()) > MAX_BODY_BYTES
                    ):
                        return _error(request, 413)
                response = await call_next(request)
        except TimeoutError:
            return _error(request, 504)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return _error(request, 400)

    @app.get("/health")
    async def health(request: Request):
        if not gateway.aliases:
            return _error(request, 503)
        return {
            "status": "ok",
            "mode": settings.mode,
            "router_available": "routewise-auto" in gateway.aliases,
        }

    @app.get("/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": name, "object": "model"} for name in gateway.aliases],
        }

    @app.post("/v1/chat/completions", response_model=ChatResponse)
    async def chat(request: Request, body: ChatRequest):
        try:
            return await gateway.dispatch(
                body, request.state.request_id, deadline=request.state.deadline
            )
        except RoutingUnavailable:
            return _error(request, 503)
        except TimeoutError:
            return _error(request, 504)
        except ProviderError as exc:
            status = {
                "invalid_request": 400,
                "policy": 400,
                "refusal": 400,
                "rate_limit": 429,
                "quota": 429,
                "invalid_response": 502,
                "timeout": 504,
            }.get(exc.failure.category, 503)
            return _error(request, status)

    return app


app = create_app(load_settings())


def handler(event, context):
    """Initialize Mangum only when invoked by Lambda. Keep the app warm."""
    return Mangum(app, lifespan="off")(event, context)
