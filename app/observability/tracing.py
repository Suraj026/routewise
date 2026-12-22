import logging
from queue import Full, Queue
from threading import Lock, Thread

from app.config import Settings
from app.observability.events import EventName, TraceEvent

_pending: Queue[TraceEvent] = Queue(maxsize=512)
_start = Lock()
_worker: Thread | None = None


def _write(line: str) -> None:
    print(line, flush=True)


def _drain() -> None:
    while True:
        event = _pending.get()
        try:
            _write(event.model_dump_json(exclude_none=True))
        except Exception: 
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
        elif status >= 400 or fields.get("failure"):
            level = "WARNING"
        if logging.getLevelName(level) >= logging.getLevelName(settings.log_level):
            emit(
                TraceEvent(
                    event=event,
                    request_id=request_id,
                    mode=settings.mode,
                    level=level,
                    **fields,
                )
            )
    except Exception:  
        return
