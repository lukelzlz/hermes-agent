"""Task registry + wake spool for ``hermes_delegate_subagent`` async delegation.

The ``hermes-bridge`` MCP server runs as a child of ``agy acp`` and cannot speak
ACP back into agy, so it records delegated tasks here as plain JSON files (one
per task, atomic writes, ``fcntl``-locked read-modify-write).  The agy-acp
backend in the Hermes gateway watches the same directory and, when a task that
was returned to agy as ``running_async`` finishes, injects a ``session/prompt``
into the live agy session to wake it up.

Layout::

    $HERMES_HOME/delegate_tasks/
        .lock
        dl-20261208-101500-a1b2c3.json

Task fields (all optional unless noted)::

    task_id, goal, model, wait_seconds, cwd, created_at, started_at,
    finished_at, status ("running" | "done" | "error"), result, error,
    result_chars, hermes_session_id, platform, chat_id, thread_id,
    deliver_target, sync_returned (bool: caller got "running_async"),
    wake_status ("none" | "pending" | "in_progress" | "delivered" |
                 "delivered_direct" | "failed"),
    wake_attempts, wake_updated_at, wake_response, wake_error
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{5,63}$")

#: Hard cap on what we keep on disk / hand back through the status tool.
MAX_RESULT_CHARS = 400_000
MAX_STATUS_RESULT_CHARS = 120_000
#: Finished tasks older than this are pruned when a new task is created.
TASK_RETENTION_SECONDS = 7 * 24 * 3600
#: A wake left ``in_progress`` for longer than this is re-queued (gateway died mid-wake).
WAKE_STALE_SECONDS = 600

_LOCAL_LOCK = threading.Lock()

#: Pass as a field value to :func:`update_task` to set that field back to
#: ``None``.  Plain ``None`` means "leave this field alone" (a sparse patch),
#: so a caller that recovers from an earlier error could otherwise never clear
#: the stale error text it wrote on the failed attempt.
CLEAR = object()


def hermes_home() -> Path:
    raw = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
    return Path(raw).expanduser()


def tasks_dir() -> Path:
    path = hermes_home() / "delegate_tasks"
    path.mkdir(parents=True, exist_ok=True)
    return path


def task_path(task_id: str) -> Path:
    return tasks_dir() / f"{task_id}.json"


def is_valid_task_id(task_id: str) -> bool:
    return bool(TASK_ID_RE.match(task_id or ""))


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """Serialise read-modify-write across processes (MCP server vs gateway)."""
    with _LOCAL_LOCK:
        lock_path = tasks_dir() / ".lock"
        fh = open(lock_path, "a+b")
        try:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            except Exception:
                pass
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            fh.close()


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def new_task_id() -> str:
    return f"dl-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def read_task(task_id: str) -> dict[str, Any] | None:
    if not is_valid_task_id(task_id):
        return None
    path = task_path(task_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _prune_locked() -> None:
    cutoff = time.time() - TASK_RETENTION_SECONDS
    for path in tasks_dir().glob("*.json"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def create_task(**fields: Any) -> dict[str, Any]:
    task_id = str(fields.pop("task_id", "") or new_task_id())
    if not is_valid_task_id(task_id):
        task_id = new_task_id()
    now = time.time()
    task: dict[str, Any] = {
        "task_id": task_id,
        "goal": "",
        "model": "",
        "wait_seconds": 0,
        "cwd": "",
        "created_at": now,
        "started_at": now,
        "finished_at": None,
        "status": "running",
        "result": "",
        "error": None,
        "result_chars": 0,
        "hermes_session_id": "",
        "platform": "",
        "chat_id": "",
        "thread_id": "",
        "deliver_target": "",
        "sync_returned": False,
        "wake_status": "none",
        "wake_attempts": 0,
        "wake_updated_at": None,
        "wake_response": "",
        "wake_error": "",
    }
    task.update({k: v for k, v in fields.items() if v is not None})
    with _locked():
        _prune_locked()
        _write_atomic(task_path(task_id), task)
    return task


def update_task(
    task_id: str,
    *,
    expect_status: str | None = None,
    expect_wake_status: str | None = None,
    expect_wake_updated_at: float | None = None,
    **fields: Any,
) -> dict[str, Any] | None:
    """Patch a task. Returns the updated record, or ``None`` when it is gone or
    the ``expect_*`` precondition no longer holds (lost race).

    ``expect_wake_updated_at`` acts as a wake generation: claiming a stale
    ``in_progress`` wake must present the exact ``wake_updated_at`` it saw, so
    only one watcher can re-claim it even though the status stays
    ``in_progress``.

    ``None`` field values are ignored (sparse patch); pass :data:`CLEAR` to set
    a field back to ``None``.
    """
    if not is_valid_task_id(task_id):
        return None
    patch: dict[str, Any] = {}
    for key, value in fields.items():
        if value is CLEAR:
            patch[key] = None
        elif value is not None:
            patch[key] = value
    with _locked():
        task = read_task(task_id)
        if task is None:
            return None
        if expect_status is not None and task.get("status") != expect_status:
            return None
        if expect_wake_status is not None and task.get("wake_status") != expect_wake_status:
            return None
        if expect_wake_updated_at is not None:
            seen = task.get("wake_updated_at")
            if not isinstance(seen, (int, float)) or abs(float(seen) - float(expect_wake_updated_at)) > 1e-6:
                return None
        task.update(patch)
        task["updated_at"] = time.time()
        _write_atomic(task_path(task_id), task)
        return task


def finish_task(task_id: str, *, status: str, result: str = "", error: str = "") -> dict[str, Any] | None:
    result = result or ""
    if len(result) > MAX_RESULT_CHARS:
        result = result[:MAX_RESULT_CHARS] + "\n...[truncated by hermes-bridge delegate store]"
    return update_task(
        task_id,
        status=status,
        result=result,
        error=(error or None),
        result_chars=len(result),
        finished_at=time.time(),
    )


def list_tasks(limit: int = 20) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        paths = sorted(tasks_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return rows
    for path in paths[: max(1, limit)]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            rows.append(data)
    return rows


def pending_wakes(limit: int = 10) -> list[dict[str, Any]]:
    """Finished tasks whose result still has to be pushed back into agy.

    Tasks stuck in ``in_progress`` (gateway died mid-wake) are re-queued after
    ``WAKE_STALE_SECONDS`` so a restart does not strand a result.
    """
    out: list[dict[str, Any]] = []
    now = time.time()
    for task in list_tasks(limit=200):
        if task.get("status") not in ("done", "error"):
            continue
        wake_status = task.get("wake_status")
        if wake_status == "pending":
            out.append(task)
        elif wake_status == "in_progress":
            updated = task.get("wake_updated_at") or 0
            if isinstance(updated, (int, float)) and now - updated > WAKE_STALE_SECONDS:
                out.append(task)
        if len(out) >= limit:
            break
    return out


def public_view(task: dict[str, Any], *, include_result: bool = True) -> dict[str, Any]:
    """Compact JSON-safe view for the ``hermes_delegate_status`` tool."""
    result = str(task.get("result") or "")
    if include_result and len(result) > MAX_STATUS_RESULT_CHARS:
        result = result[:MAX_STATUS_RESULT_CHARS] + (
            f"\n...[truncated for tool output; {len(result)} chars stored]"
        )
    view: dict[str, Any] = {
        "task_id": task.get("task_id"),
        "status": task.get("status"),
        "goal": task.get("goal"),
        "model": task.get("model") or None,
        "created_at": _iso(task.get("created_at")),
        "finished_at": _iso(task.get("finished_at")),
        "elapsed_seconds": _elapsed(task),
        "wake_status": task.get("wake_status"),
        "result_chars": task.get("result_chars") or len(result),
    }
    if include_result and result:
        view["result"] = result
    if task.get("error"):
        view["error"] = task.get("error")
    if task.get("wake_response"):
        view["wake_response_preview"] = str(task["wake_response"])[:600]
    if task.get("wake_error"):
        view["wake_error"] = task.get("wake_error")
    return view


def _iso(ts: Any) -> str | None:
    if not isinstance(ts, (int, float)):
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts))


def _elapsed(task: dict[str, Any]) -> float | None:
    start = task.get("started_at")
    if not isinstance(start, (int, float)):
        return None
    end = task.get("finished_at")
    if not isinstance(end, (int, float)):
        end = time.time()
    return round(end - start, 1)
