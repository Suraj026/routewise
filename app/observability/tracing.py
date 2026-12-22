import logging
from contextvars import ContextVar
from queue import Full, Queue
from threading import Lock, Thread

from app.config import Settings
from app.observability.events import EventName, TraceEvent

_pending: Queue[TraceEvent] = Queue(maxsize=512)
_start = Lock()
_worker: Thread | None = None
# FastAPI copies the request context into its endpoint task. Both tasks append
# to this one request's list, independently of the console logging threshold.
trace_events: ContextVar[list[TraceEvent] | None] = ContextVar(
    "trace_events", default=None
)


def _write(line: str) -> None:
    print(line, flush=True)


def _drain() -> None:
    while True:
        event = _pending.get()
        try:
            _write(event.model_dump_json(exclude_none=True))
        except Exception:  # noqa: BLE001, S112 - never log a writer's own errors
            continue
        finally:
            _pending.task_done()


def emit(event: TraceEvent) -> None:
    global _worker
    with _start:
        if _worker is None or not _worker.is_alive():
            _worker = Thread(target=_drain, name="routewise-events", daemon=True)
            _worker.start()
    try:
        _pending.put_nowait(event)
    except Full:
        pass


def record(settings: Settings, request_id: str, event: EventName, **fields) -> None:
    """Validate at the logging boundary, before queuing any data."""
    try:
        status = fields.get("status_code", 0)
        level = "INFO"
        if status >= 500:
            level = "ERROR"
        elif (
            status >= 400
            or fields.get("failure")
            or fields.get("export_status") not in (None, "accepted")
        ):
            level = "WARNING"
        item = TraceEvent(
            event=event,
            request_id=request_id,
            mode=settings.mode,
            level=level,
            **fields,
        )
        batch = trace_events.get()
        if batch is not None:
            batch.append(item)
        if logging.getLevelName(level) >= logging.getLevelName(settings.log_level):
            emit(item)
    except Exception:  # noqa: BLE001 - telemetry must not break inference
        return
