"""Streamable HTTP MCP client for PLE task container MCP servers."""

from __future__ import annotations

import json
from typing import Any

from taskbridge import Session


class MCPClient:
    """Lightweight Streamable HTTP MCP client over Session.http()."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._servers: dict[str, dict[str, Any]] = {}
        self._mcp_session_ids: dict[str, str] = {}
        self._tools_cache: dict[str, list[dict[str, Any]]] = {}
        self._req_seq = 0

        for srv in session.mcp_servers:
            name = str(srv.get("name", "")).strip()
            url = str(srv.get("url", "")).strip()
            if name and url:
                self._servers[name] = srv

    @property
    def server_names(self) -> list[str]:
        return list(self._servers.keys())

    def _next_id(self) -> int:
        self._req_seq += 1
        return self._req_seq

    def _parse_mcp_body(self, body: bytes) -> dict[str, Any]:
        text = body.decode("utf-8", errors="replace").strip()
        if not text:
            return {}
        if text.startswith("{"):
            return json.loads(text)
        # Handle Server-Sent Events (text/event-stream)
        last_json: dict[str, Any] = {}
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    try:
                        parsed = json.loads(payload)
                        if isinstance(parsed, dict):
                            last_json = parsed
                    except json.JSONDecodeError:
                        continue
        return last_json

    def _rpc(self, server_name: str, method: str, params: dict[str, Any] | None = None, is_notif: bool = False) -> dict[str, Any]:
        srv = self._servers.get(server_name)
        if not srv:
            raise ValueError(f"Unknown MCP server: {server_name}. Available: {self.server_names}")

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        sid = self._mcp_session_ids.get(server_name)
        if sid:
            headers["Mcp-Session-Id"] = sid

        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not is_notif:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params

        resp = self._session.http(
            url=srv["url"],
            method="POST",
            headers=headers,
            body=json.dumps(payload),
        )
        if not resp["ok"]:
            raise RuntimeError(f"MCP HTTP error on {server_name}.{method}: {resp.get('error')}")

        # Capture Mcp-Session-Id case-insensitively
        for k, v in resp.get("headers", {}).items():
            if k.lower() == "mcp-session-id" and v:
                self._mcp_session_ids[server_name] = str(v)

        if is_notif:
            return {}

        parsed = self._parse_mcp_body(resp["body"])
        if "error" in parsed:
            raise RuntimeError(f"MCP RPC error on {server_name}.{method}: {parsed['error']}")
        return parsed.get("result", parsed)

    def ensure_initialized(self, server_name: str) -> None:
        if server_name in self._mcp_session_ids:
            return
        self._rpc(
            server_name,
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "apex-eng-harness", "version": "1.0.0"},
            },
        )
        try:
            self._rpc(server_name, "notifications/initialized", {}, is_notif=True)
        except Exception:
            pass

    def list_tools(self, server_name: str, query: str = "", limit: int = 40) -> list[dict[str, Any]]:
        """List tools on an MCP server, optionally filtered by keyword."""
        if server_name not in self._tools_cache:
            self.ensure_initialized(server_name)
            res = self._rpc(server_name, "tools/list", {})
            self._tools_cache[server_name] = list(res.get("tools") or [])

        tools = self._tools_cache[server_name]
        if query:
            q = query.lower()
            tools = [
                t
                for t in tools
                if q in str(t.get("name", "")).lower() or q in str(t.get("description", "")).lower()
            ]
        return tools[:limit]

    def call_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
        self.ensure_initialized(server_name)
        return self._rpc(
            server_name,
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
        )
