"""Competition WebSocket protocol v1 bridge for Physical-Engineering's Last Exam."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
import uuid
from concurrent.futures import Future
from typing import Any, Callable

import websockets


class Cancelled(Exception):
    """Raised when the evaluator cancels the task (e.g. agent timeout)."""


class ProtocolError(Exception):
    """Raised when a protocol request fails."""


class Session:
    """Thread-safe synchronous client for interacting with the PLE task container."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        ws: Any,
        task_msg: dict[str, Any],
    ) -> None:
        self._loop = loop
        self._ws = ws
        self._send_lock = threading.Lock()
        self._pending: dict[str, Future[dict[str, Any]]] = {}
        self._pending_lock = threading.Lock()
        self._cancelled = threading.Event()
        self._start_mono = time.monotonic()

        self.session_id: str = str(task_msg.get("session", ""))
        self.instruction: str = str(task_msg.get("instruction", ""))
        self.workdir: str = str(task_msg.get("workdir", "/app"))
        self.limits: dict[str, Any] = dict(task_msg.get("limits") or {})
        self.mcp_servers: list[dict[str, Any]] = list(task_msg.get("mcp_servers") or [])
        self.final_message: str = "Task terminated before completion; partial files may exist on disk."

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def time_left(self) -> float | None:
        budget = self.limits.get("agent_timeout_sec")
        if budget is None:
            return None
        elapsed = time.monotonic() - self._start_mono
        return max(0.0, float(budget) - elapsed)

    def check_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise Cancelled("Task cancelled by evaluator.")

    def _send_raw(self, payload: dict[str, Any]) -> None:
        frame = json.dumps(payload, ensure_ascii=False)
        fut = asyncio.run_coroutine_threadsafe(self._ws.send(frame), self._loop)
        fut.result(timeout=30)

    def _request(self, payload: dict[str, Any], timeout: float = 660.0) -> dict[str, Any]:
        self.check_cancelled()
        req_id = uuid.uuid4().hex[:12]
        payload = {**payload, "id": req_id}
        fut: Future[dict[str, Any]] = Future()
        with self._pending_lock:
            self._pending[req_id] = fut
        try:
            self._send_raw(payload)
            return fut.result(timeout=timeout)
        except Cancelled:
            raise
        except Exception as exc:
            if self._cancelled.is_set():
                raise Cancelled("Task cancelled while awaiting response.") from exc
            raise
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

    def _resolve_incoming(self, msg: dict[str, Any]) -> None:
        msg_type = msg.get("type")
        if msg_type == "cancel":
            self._cancelled.set()
            with self._pending_lock:
                for fut in self._pending.values():
                    if not fut.done():
                        fut.set_exception(Cancelled(msg.get("reason", "cancelled")))
            return

        if msg_type == "result":
            req_id = str(msg.get("id", ""))
            with self._pending_lock:
                fut = self._pending.get(req_id)
            if fut is not None and not fut.done():
                fut.set_result(msg)
            return

        if msg_type == "error":
            req_id = msg.get("id")
            if req_id is not None:
                with self._pending_lock:
                    fut = self._pending.get(str(req_id))
                if fut is not None and not fut.done():
                    fut.set_exception(ProtocolError(str(msg.get("message", "Unknown protocol error"))))

    def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        """Run bash -c <command> inside the task container in workdir."""
        max_exec = int(self.limits.get("exec_timeout_sec") or 600)
        eff_timeout = max(1, min(int(timeout_sec), max_exec))
        res = self._request(
            {"type": "exec", "command": command, "timeout_sec": eff_timeout},
            timeout=float(eff_timeout) + 60.0,
        )
        return {
            "exit_code": int(res.get("exit_code", -1)),
            "output": str(res.get("output", "")),
            "truncated": bool(res.get("truncated", False)),
            "timed_out": bool(res.get("timed_out", False)),
        }

    def read_file(self, path: str) -> bytes:
        """Read up to 10 MB from a file in the task container."""
        res = self._request({"type": "read_file", "path": path}, timeout=120.0)
        if not res.get("ok", False):
            raise FileNotFoundError(res.get("error", f"Failed to read {path}"))
        b64 = res.get("content_b64", "")
        return base64.b64decode(b64) if b64 else b""

    def write_file(self, path: str, data: str | bytes, append: bool = False) -> int:
        """Write str or bytes to a file in the task container, chunking past 10 MB."""
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        max_chunk = min(int(self.limits.get("max_write_bytes") or 10_000_000), 7_000_000)
        if len(raw) == 0:
            res = self._request(
                {
                    "type": "write_file",
                    "path": path,
                    "content_b64": "",
                    "append": append,
                },
                timeout=120.0,
            )
            if not res.get("ok", False):
                raise OSError(res.get("error", f"Failed to write {path}"))
            return int(res.get("size", 0))

        total_size = 0
        offset = 0
        first = True
        while offset < len(raw):
            chunk = raw[offset : offset + max_chunk]
            b64 = base64.b64encode(chunk).decode("ascii")
            res = self._request(
                {
                    "type": "write_file",
                    "path": path,
                    "content_b64": b64,
                    "append": append if first else True,
                },
                timeout=120.0,
            )
            if not res.get("ok", False):
                raise OSError(res.get("error", f"Failed to write {path}"))
            total_size = int(res.get("size", total_size + len(chunk)))
            offset += len(chunk)
            first = False
        return total_size

    def http(
        self,
        url: str,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        body: str | bytes | None = None,
        timeout_sec: float = 120.0,
    ) -> dict[str, Any]:
        """Send an HTTP request from inside the task container to an MCP server."""
        if body is None:
            body_b64 = ""
        elif isinstance(body, str):
            body_b64 = base64.b64encode(body.encode("utf-8")).decode("ascii")
        else:
            body_b64 = base64.b64encode(body).decode("ascii")

        res = self._request(
            {
                "type": "http",
                "method": method.upper(),
                "url": url,
                "headers": headers or {},
                "body_b64": body_b64,
            },
            timeout=timeout_sec,
        )
        raw_body = base64.b64decode(res.get("body_b64", "") or "")
        return {
            "ok": bool(res.get("ok", False)),
            "status": int(res.get("status", 0)),
            "headers": dict(res.get("headers") or {}),
            "body": raw_body,
            "truncated": bool(res.get("truncated", False)),
            "error": res.get("error"),
        }

    def log(self, text: str) -> None:
        """Send a one-way log line to the evaluator."""
        try:
            self._send_raw({"type": "log", "text": str(text)})
        except Exception:
            pass

    def usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
    ) -> None:
        """Report token usage for a model call."""
        try:
            self._send_raw(
                {
                    "type": "usage",
                    "model": model,
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                    "cache_read_tokens": int(cache_read_tokens),
                }
            )
        except Exception:
            pass


async def _handle_connection(ws: Any, solve: Callable[[Session], str]) -> None:
    loop = asyncio.get_running_loop()
    first_raw = await ws.recv()
    task_msg = json.loads(first_raw)
    if task_msg.get("type") != "task":
        await ws.send(json.dumps({"type": "error", "message": "Expected opening task frame"}))
        return

    session = Session(loop=loop, ws=ws, task_msg=task_msg)

    async def _reader() -> None:
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                session._resolve_incoming(msg)
        except websockets.ConnectionClosed:
            session._cancelled.set()

    reader_task = asyncio.create_task(_reader())
    try:
        final_message = await asyncio.to_thread(solve, session)
        await ws.send(json.dumps({"type": "done", "final_message": str(final_message or session.final_message)}))
    except Cancelled:
        await ws.send(json.dumps({"type": "done", "final_message": session.final_message}))
    except Exception as exc:
        err_msg = f"Harness error: {type(exc).__name__}: {exc}"
        session.log(err_msg)
        try:
            await ws.send(json.dumps({"type": "error", "message": err_msg}))
        except Exception:
            pass
    finally:
        reader_task.cancel()
        try:
            await reader_task
        except BaseException:
            pass


async def _serve_forever(solve: Callable[[Session], str]) -> None:
    port = int(os.environ.get("PORT", "8080"))
    async with websockets.serve(
        lambda ws: _handle_connection(ws, solve),
        host="0.0.0.0",
        port=port,
        ping_interval=None,
        max_size=16 * 1024 * 1024,
    ):
        await asyncio.Future()


def run(solve: Callable[[Session], str]) -> None:
    """Start the WebSocket server on 0.0.0.0:$PORT."""
    asyncio.run(_serve_forever(solve))
