"""PLE Apex Engineering Harness: multi-phase agent loop with prompt caching,
deterministic verification, context compaction, and hard-constraint auditing."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import anthropic
import httpx
import openai

from mcp_client import MCPClient
from prompts import SYSTEM_PROMPT, TIME_WRAPUP_PROMPT, VERIFICATION_AUDIT_PROMPT
from taskbridge import Cancelled, Session

MAX_TOOL_OUTPUT_CHARS = 24000


def _truncate_text(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2 - 120
    omitted = len(text) - (half * 2)
    return (
        text[:half]
        + f"\n\n... [TRUNCATED {omitted} chars; redirect output to a file or use head/tail/grep in bash] ...\n\n"
        + text[-half:]
    )


def _tool_definitions(has_mcp: bool) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "name": "bash",
            "description": (
                "Execute a bash command inside the task container in workdir. "
                "Filesystem changes persist across calls; cd and env vars do not. "
                "Use Python scripts for calculations, PDF/CAD/XLSX parsing, and optimization."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run."},
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Timeout in seconds (1-600, default 120).",
                    },
                },
                "required": ["command"],
            },
        },
        {
            "name": "read_file",
            "description": (
                "Read a slice of a UTF-8 text file from the task container. "
                "For PDFs, XLSX, DXF, IFC, or binary files, use bash with Python instead."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to workdir or absolute)."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "max_lines": {"type": "integer", "description": "Max lines to read (default 250)."},
                },
                "required": ["path"],
            },
        },
        {
            "name": "write_file",
            "description": "Write or overwrite a UTF-8 text file in the task container (creates parent dirs).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
        {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a text file.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to edit."},
                    "old_text": {"type": "string", "description": "Exact existing text (must match once)."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
        {
            "name": "verify_deliverables",
            "description": (
                "Verify that all required deliverable files exist on disk, are non-empty, "
                "and pass structural/formula sanity checks (.xlsx, .docx, .pdf, .json, .csv, .dxf, .ifc)."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of required deliverable file paths.",
                    }
                },
                "required": ["paths"],
            },
        },
        {
            "name": "finish_task",
            "description": (
                "Call ONLY when all deliverables are written to their exact target paths, "
                "verified via verify_deliverables, and audited against all hard constraints."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": (
                            "Concise engineering summary listing every deliverable path, "
                            "key calculated values, and verified governing code clauses."
                        ),
                    },
                    "deliverables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact paths of produced deliverable files.",
                    },
                },
                "required": ["summary", "deliverables"],
            },
        },
    ]

    if has_mcp:
        tools.extend(
            [
                {
                    "name": "mcp_list_tools",
                    "description": "List available tools on one of the task container's MCP servers, optionally filtered by keyword.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "server_name": {"type": "string", "description": "MCP server name."},
                            "query": {"type": "string", "description": "Optional keyword filter."},
                            "limit": {"type": "integer", "description": "Max tools to return (default 30)."},
                        },
                        "required": ["server_name"],
                    },
                },
                {
                    "name": "mcp_call",
                    "description": "Invoke a tool on a task container MCP server.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "server_name": {"type": "string", "description": "MCP server name."},
                            "tool_name": {"type": "string", "description": "MCP tool name."},
                            "arguments": {"type": "object", "description": "JSON arguments object."},
                        },
                        "required": ["server_name", "tool_name"],
                    },
                },
            ]
        )
    return tools


def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


class ModelClient:
    """Unified streaming client supporting Anthropic Messages API (with caching) and OpenAI Chat Completions."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.model_name = os.environ.get("MODEL_NAME", "claude-opus-5-5")
        self.max_tokens = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))

        anthropic_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        self.use_anthropic = bool(anthropic_url and anthropic_key and "claude" in self.model_name.lower())

        http_timeout = httpx.Timeout(1800.0, connect=30.0)
        if self.use_anthropic:
            self._anth = anthropic.Anthropic(
                base_url=anthropic_url,
                api_key=anthropic_key,
                timeout=http_timeout,
                max_retries=0,
            )
            self._oai = None
        else:
            oai_url = os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
            oai_key = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "dummy"
            self._oai = openai.OpenAI(
                base_url=oai_url,
                api_key=oai_key,
                timeout=http_timeout,
                max_retries=0,
            )
            self._anth = None

    def call(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]], int]:
        """Call model with retries. Returns (assistant_text, tool_calls, input_tokens)."""
        if self.use_anthropic:
            return self._call_anthropic(system_prompt, messages, tools)
        return self._call_openai(system_prompt, messages, tools)

    def _retry_sleep(self, attempt: int, exc: Exception) -> None:
        self.session.check_cancelled()
        delay = min(60.0, (2.0 ** attempt) + 1.0)
        left = self.session.time_left()
        if left is not None and left < delay + 5:
            raise Cancelled("Insufficient time left during retry backoff.") from exc
        self.session.log(f"Retrying model call (attempt {attempt + 1}) after {type(exc).__name__}: {exc}")
        time.sleep(delay)

    def _call_anthropic(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]], int]:
        assert self._anth is not None

        # Mark system prompt & final tool with ephemeral cache breakpoints
        system_blocks = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
        cached_tools = [dict(t) for t in tools]
        if cached_tools:
            cached_tools[-1] = {**cached_tools[-1], "cache_control": {"type": "ephemeral"}}

        # Copy messages and place ephemeral cache breakpoint on the latest user turn
        anth_msgs = json.loads(json.dumps(messages))
        for idx in range(len(anth_msgs) - 1, -1, -1):
            if anth_msgs[idx].get("role") == "user":
                content = anth_msgs[idx].get("content")
                if isinstance(content, list) and content:
                    content[-1]["cache_control"] = {"type": "ephemeral"}
                elif isinstance(content, str):
                    anth_msgs[idx]["content"] = [
                        {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
                    ]
                break

        max_attempts = 6
        for attempt in range(max_attempts):
            self.session.check_cancelled()
            try:
                with self._anth.messages.stream(
                    model=self.model_name,
                    max_tokens=self.max_tokens,
                    system=system_blocks,
                    tools=cached_tools,
                    messages=anth_msgs,
                ) as stream:
                    final = stream.get_final_message()

                usage = getattr(final, "usage", None)
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
                cache_create = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
                self.session.usage(self.model_name, in_tok + cache_create, out_tok, cache_read)

                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for block in final.content:
                    btype = getattr(block, "type", "")
                    if btype == "text":
                        text_parts.append(block.text)
                    elif btype == "tool_use":
                        tool_calls.append(
                            {
                                "id": block.id,
                                "name": block.name,
                                "input": dict(block.input or {}),
                            }
                        )
                return "\n".join(text_parts).strip(), tool_calls, in_tok + cache_read + cache_create

            except anthropic.BadRequestError as exc:
                raise RuntimeError(f"Anthropic 400 BadRequest: {exc}") from exc
            except (
                anthropic.RateLimitError,
                anthropic.InternalServerError,
                anthropic.APITimeoutError,
                anthropic.APIConnectionError,
            ) as exc:
                if attempt + 1 >= max_attempts:
                    raise
                self._retry_sleep(attempt, exc)

        raise RuntimeError("Exhausted Anthropic retries.")

    def _call_openai(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]], int]:
        assert self._oai is not None
        oai_msgs = self._convert_to_openai_messages(system_prompt, messages)
        oai_tools = _to_openai_tools(tools)

        max_tokens = min(self.max_tokens, 65536)
        max_attempts = 6
        for attempt in range(max_attempts):
            self.session.check_cancelled()
            try:
                stream = self._oai.chat.completions.create(
                    model=self.model_name,
                    messages=oai_msgs,
                    tools=oai_tools,
                    max_tokens=max_tokens,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                text_parts: list[str] = []
                tc_acc: dict[int, dict[str, str]] = {}
                in_tok = 0
                out_tok = 0
                cache_read = 0

                for chunk in stream:
                    self.session.check_cancelled()
                    if getattr(chunk, "usage", None):
                        in_tok = int(getattr(chunk.usage, "prompt_tokens", 0) or 0)
                        out_tok = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                        details = getattr(chunk.usage, "prompt_tokens_details", None)
                        if details:
                            cache_read = int(getattr(details, "cached_tokens", 0) or 0)

                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = choices[0].delta
                    if getattr(delta, "content", None):
                        text_parts.append(delta.content)
                    for tc in getattr(delta, "tool_calls", None) or []:
                        idx = int(getattr(tc, "index", 0))
                        slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if getattr(tc, "id", None):
                            slot["id"] = tc.id
                        fn = getattr(tc, "function", None)
                        if fn:
                            if getattr(fn, "name", None):
                                slot["name"] += fn.name
                            if getattr(fn, "arguments", None):
                                slot["arguments"] += fn.arguments

                self.session.usage(self.model_name, in_tok, out_tok, cache_read)

                tool_calls: list[dict[str, Any]] = []
                for idx in sorted(tc_acc.keys()):
                    slot = tc_acc[idx]
                    raw_args = slot["arguments"].strip() or "{}"
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {"_raw_invalid_json": raw_args}
                    tool_calls.append(
                        {
                            "id": slot["id"] or f"call_{idx}",
                            "name": slot["name"],
                            "input": parsed_args,
                        }
                    )
                return "".join(text_parts).strip(), tool_calls, in_tok

            except openai.BadRequestError as exc:
                raise RuntimeError(f"OpenAI 400 BadRequest: {exc}") from exc
            except (
                openai.RateLimitError,
                openai.InternalServerError,
                openai.APITimeoutError,
                openai.APIConnectionError,
            ) as exc:
                if attempt + 1 >= max_attempts:
                    raise
                self._retry_sleep(attempt, exc)

        raise RuntimeError("Exhausted OpenAI retries.")

    @staticmethod
    def _convert_to_openai_messages(system_prompt: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue

            if role == "assistant":
                texts = [b["text"] for b in content if b.get("type") == "text"]
                tcs = [
                    {
                        "id": b["id"],
                        "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))},
                    }
                    for b in content
                    if b.get("type") == "tool_use"
                ]
                entry: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts) or None}
                if tcs:
                    entry["tool_calls"] = tcs
                out.append(entry)
            elif role == "user":
                tool_results = [b for b in content if b.get("type") == "tool_result"]
                other_texts = [b["text"] for b in content if b.get("type") == "text"]
                for tr in tool_results:
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr["tool_use_id"],
                            "content": str(tr.get("content", "")),
                        }
                    )
                if other_texts:
                    out.append({"role": "user", "content": "\n".join(other_texts)})
        return out


def _run_recon(session: Session, mcp: MCPClient) -> str:
    """Fast workspace reconnaissance to save initial exploration turns."""
    recon_cmd = (
        "python3 -c \""
        "import os, collections; "
        "root = os.getcwd(); "
        "files = []; ext_cnt = collections.Counter(); "
        "[ (files.append(os.path.relpath(os.path.join(dp, f), root)), ext_cnt.update([os.path.splitext(f)[1].lower() or '<noext>'])) "
        "  for dp, dn, fn in os.walk(root) for f in fn if not os.path.basename(dp).startswith('.') ]; "
        "files.sort(); "
        "print(f'WORKDIR={root} TOTAL_FILES={len(files)}'); "
        "print('EXTENSIONS:', dict(ext_cnt.most_common(15))); "
        "print('FILES_SAMPLE (up to 150):'); "
        "[print('  ' + p) for p in files[:150]]; "
        "\" && python3 -c \""
        "mods = ['numpy','scipy','pandas','openpyxl','pdfplumber','pypdf','ezdxf','ifcopenshell','docx','fitz','shapely']; "
        "avail = [m for m in mods if __import__('importlib').util.find_spec(m) is not None]; "
        "print('PYTHON_LIBS:', avail); "
        "\" && which libreoffice pdftoppm pdftotext 2>/dev/null || true"
    )
    try:
        res = session.exec(recon_cmd, timeout_sec=30)
        recon_out = res.get("output", "").strip()
    except Exception as exc:
        recon_out = f"(Recon failed: {exc})"

    mcp_info = ""
    if mcp.server_names:
        mcp_info = f"\nMCP_SERVERS_AVAILABLE: {mcp.server_names} (use mcp_list_tools / mcp_call)"
    return f"## Workspace Snapshot\n```\n{recon_out}{mcp_info}\n```"


def _verify_deliverables_in_container(session: Session, paths: list[str]) -> str:
    if not paths:
        return json.dumps({"ok": False, "error": "No deliverable paths provided."})

    script = r"""
import json, os, sys
paths = json.loads(sys.argv[1])
results = []
all_ok = True
for p in paths:
    item = {"path": p, "exists": os.path.exists(p)}
    if not item["exists"]:
        all_ok = False
        results.append(item)
        continue
    size = os.path.getsize(p)
    item["size_bytes"] = size
    if size == 0:
        item["error"] = "File is empty (0 bytes)"
        all_ok = False
        results.append(item)
        continue
    ext = os.path.splitext(p)[1].lower()
    try:
        if ext == ".json":
            with open(p, "r", encoding="utf-8") as f:
                json.load(f)
            item["format_check"] = "valid_json"
        elif ext == ".xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(p, data_only=False)
            errs = []
            for name in wb.sheetnames:
                ws = wb[name]
                for row in ws.iter_rows(values_only=True):
                    for val in row:
                        if isinstance(val, str) and any(e in val for e in ("#REF!", "#NAME?", "#VALUE!", "#DIV/0!", "#N/A")):
                            errs.append(f"{name}:{val}")
            item["sheets"] = wb.sheetnames
            item["formula_errors"] = errs[:10]
            if errs:
                all_ok = False
        elif ext == ".docx":
            import docx
            d = docx.Document(p)
            item["paragraphs"] = len(d.paragraphs)
            item["tables"] = len(d.tables)
        elif ext == ".pdf":
            import pypdf
            r = pypdf.PdfReader(p)
            item["pages"] = len(r.pages)
        elif ext == ".dxf":
            import ezdxf
            doc = ezdxf.readfile(p)
            item["dxf_entities"] = len(doc.modelspace())
        elif ext == ".ifc":
            import ifcopenshell
            m = ifcopenshell.open(p)
            item["ifc_schema"] = m.schema
            item["ifc_elements"] = len(m.by_type("IfcProduct"))
    except Exception as exc:
        item["format_error"] = f"{type(exc).__name__}: {exc}"
        all_ok = False
    results.append(item)
print(json.dumps({"all_ok": all_ok, "results": results}, indent=2))
"""
    cmd = f"python3 -c {json.dumps(script)} {json.dumps(json.dumps(paths))}"
    res = session.exec(cmd, timeout_sec=60)
    return res.get("output", "")


def _execute_tool(
    session: Session,
    mcp: MCPClient,
    name: str,
    args: dict[str, Any],
) -> str:
    if name == "bash":
        res = session.exec(str(args.get("command", "")), timeout_sec=int(args.get("timeout_sec", 120)))
        out = _truncate_text(res["output"])
        return json.dumps(
            {
                "exit_code": res["exit_code"],
                "timed_out": res["timed_out"],
                "truncated": res["truncated"],
                "output": out,
            },
            ensure_ascii=False,
        )

    if name == "read_file":
        path = str(args["path"])
        raw = session.read_file(path)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"Binary file ({len(raw)} bytes). Use bash with Python to inspect {path}."
        lines = text.splitlines()
        start = max(1, int(args.get("start_line", 1)))
        max_lines = max(1, min(600, int(args.get("max_lines", 250))))
        slice_lines = lines[start - 1 : start - 1 + max_lines]
        numbered = "\n".join(f"{start + i}: {ln}" for i, ln in enumerate(slice_lines))
        header = f"File: {path} (lines {start}-{start + len(slice_lines) - 1} of {len(lines)})"
        return _truncate_text(f"{header}\n{numbered}")

    if name == "write_file":
        path = str(args["path"])
        content = str(args["content"])
        size = session.write_file(path, content)
        return json.dumps({"ok": True, "path": path, "bytes_written": size})

    if name == "edit_file":
        path = str(args["path"])
        old_text = str(args["old_text"])
        new_text = str(args["new_text"])
        text = session.read_file(path).decode("utf-8")
        cnt = text.count(old_text)
        if cnt != 1:
            return json.dumps({"ok": False, "error": f"Expected 1 occurrence of old_text, found {cnt}."})
        updated = text.replace(old_text, new_text, 1)
        size = session.write_file(path, updated)
        return json.dumps({"ok": True, "path": path, "bytes_written": size})

    if name == "mcp_list_tools":
        tools = mcp.list_tools(
            str(args["server_name"]),
            query=str(args.get("query", "")),
            limit=int(args.get("limit", 30)),
        )
        return _truncate_text(json.dumps(tools, ensure_ascii=False, indent=2))

    if name == "mcp_call":
        res = mcp.call_tool(
            str(args["server_name"]),
            str(args["tool_name"]),
            dict(args.get("arguments") or {}),
        )
        return _truncate_text(json.dumps(res, ensure_ascii=False, indent=2))

    if name == "verify_deliverables":
        return _verify_deliverables_in_container(session, list(args.get("paths") or []))

    return json.dumps({"error": f"Unknown tool: {name}"})


def _is_tool_result_turn(msg: dict[str, Any]) -> bool:
    content = msg.get("content")
    return (
        msg.get("role") == "user"
        and isinstance(content, list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    )


def _compact_history(
    messages: list[dict[str, Any]], session: Session | None = None, keep_tail: int = 8
) -> list[dict[str, Any]]:
    """Keep the opening task message and recent turns; drop the middle.

    The tail boundary is aligned so it never starts with an orphaned
    tool_result turn (its matching assistant tool_use was compacted away),
    which providers reject with HTTP 400. The engineering register, which
    holds the governing constraints outside the compressible history, is
    re-injected verbatim so compaction cannot silently drop hard rules.
    """
    if len(messages) <= keep_tail + 2:
        return messages
    head = messages[:1]
    start = len(messages) - keep_tail
    # Walk back to the assistant turn that issued the tool calls whose
    # results open the tail, so tool_use/tool_result pairs stay intact.
    while start > 1 and _is_tool_result_turn(messages[start]):
        start -= 1
    tail = messages[start:]
    middle = messages[1:start]
    summary_note = (
        f"[Context compacted: {len(middle)} earlier turns omitted to preserve token budget. "
        "Your verified state is in /tmp/eng_register.md (reproduced below) and in the "
        "files already written in the workdir. Do not redo completed work.]"
    )
    if session is not None:
        try:
            register = session.read_file("/tmp/eng_register.md").decode("utf-8", "replace")
            if register.strip():
                summary_note += "\n\n## /tmp/eng_register.md\n" + register[:12000]
        except Exception:
            pass
    return head + [{"role": "user", "content": [{"type": "text", "text": summary_note}]}] + tail


def _parse_all_ok(check_json: str) -> bool:
    """True only if verify_deliverables JSON explicitly reports all_ok."""
    try:
        # The container script prints pure JSON, but tolerate leading noise.
        start = check_json.find("{")
        data = json.loads(check_json[start:]) if start >= 0 else {}
    except (json.JSONDecodeError, ValueError):
        return False
    return data.get("all_ok") is True


def _is_context_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "400",
            "context",
            "too long",
            "too many tokens",
            "max_tokens",
            "prompt is too",
            "input length",
        )
    )


def _status_text(step: int, max_steps: int, left: float | None, budget: float | None) -> str:
    parts = [f"step {step + 1}/{max_steps}"]
    if left is not None:
        parts.append(f"{int(left // 60)}m{int(left % 60):02d}s left")
        if budget:
            parts.append(f"{100.0 * max(0.0, budget - left) / budget:.0f}% of time used")
    return "[STATUS: " + ", ".join(parts) + "]"


def _append_status(messages: list[dict[str, Any]], text: str) -> None:
    """Attach a status note to the trailing user turn (keeps turn pairing)."""
    if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), list):
        messages[-1]["content"].append({"type": "text", "text": text})
    else:
        messages.append({"role": "user", "content": [{"type": "text", "text": text}]})


def solve(session: Session) -> str:
    """Main agent loop for a single PLE task."""
    mcp = MCPClient(session)
    client = ModelClient(session)
    tools = _tool_definitions(has_mcp=bool(mcp.server_names))

    max_steps = int(os.environ.get("MAX_STEPS", "220"))
    compact_thresh = int(os.environ.get("COMPACT_THRESHOLD_TOKENS", "110000"))
    verify_pass_enabled = os.environ.get("VERIFY_PASS", "true").lower() == "true"

    recon = _run_recon(session, mcp)
    initial_prompt = (
        f"# Engineering Task\n\n{session.instruction}\n\n"
        f"Working directory: `{session.workdir}`\n\n{recon}\n\n"
        "Begin by locking the governing documents and deliverable contract in `/tmp/eng_register.md`, "
        "then model and verify everything in Python."
    )
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": initial_prompt}]}
    ]

    audited = False
    audit_rounds = 0
    max_audit_rounds = int(os.environ.get("AUDIT_MAX_ROUNDS", "4"))
    wrapup_sent = False
    last_summary = ""
    budget = session.time_left()
    milestones_sent: set[int] = set()

    for step in range(max_steps):
        session.check_cancelled()

        left = session.time_left()
        if left is not None and left < 240 and not wrapup_sent:
            wrapup_sent = True
            _append_status(messages, TIME_WRAPUP_PROMPT)
        elif left is not None and budget:
            used_pct = 100.0 * max(0.0, budget - left) / budget
            for milestone, guidance in (
                (50, "Half the time is used: a complete skeleton of every deliverable must exist on disk by now; optimize only after that."),
                (75, "75% of time used: stop exploring, finish and verify deliverables, run the hard-constraint audit."),
                (90, "90% of time used: write final files, verify_deliverables, and call finish_task."),
            ):
                if used_pct >= milestone and milestone not in milestones_sent:
                    milestones_sent.add(milestone)
                    _append_status(
                        messages,
                        _status_text(step, max_steps, left, budget) + " " + guidance,
                    )
        if step > 0 and step % 10 == 0:
            _append_status(messages, _status_text(step, max_steps, left, budget))

        # A 400 (context too long / malformed history) must not kill the
        # task: compact aggressively and retry, twice at most.
        for context_attempt in range(3):
            try:
                asst_text, tool_calls, input_tokens = client.call(SYSTEM_PROMPT, messages, tools)
                break
            except RuntimeError as exc:
                if context_attempt >= 2 or not _is_context_error(exc):
                    raise
                session.log(f"Step {step}: model 400/context error, compacting and retrying: {exc}")
                messages = _compact_history(messages, session, keep_tail=4 - context_attempt * 2)
                _append_status(
                    messages,
                    "[Context was compacted after a provider error. Re-read "
                    "/tmp/eng_register.md and the deliverables on disk, then continue.]",
                )
        if asst_text:
            last_summary = asst_text
            session.final_message = last_summary[:4000]

        assistant_blocks: list[dict[str, Any]] = []
        if asst_text:
            assistant_blocks.append({"type": "text", "text": asst_text})
        for tc in tool_calls:
            assistant_blocks.append(
                {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]}
            )
        if not assistant_blocks:
            assistant_blocks.append({"type": "text", "text": "(no output)"})
        messages.append({"role": "assistant", "content": assistant_blocks})

        if not tool_calls:
            if verify_pass_enabled and not audited and not wrapup_sent:
                audited = True
                messages.append(
                    {"role": "user", "content": [{"type": "text", "text": VERIFICATION_AUDIT_PROMPT}]}
                )
                continue
            return last_summary or session.final_message

        tool_results: list[dict[str, Any]] = []
        finish_requested: dict[str, Any] | None = None

        for tc in tool_calls:
            session.check_cancelled()
            if tc["name"] == "finish_task":
                finish_requested = tc
                continue
            try:
                out_str = _execute_tool(session, mcp, tc["name"], tc["input"])
            except Cancelled:
                raise
            except Exception as exc:
                out_str = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            tool_results.append({"type": "tool_result", "tool_use_id": tc["id"], "content": out_str})

        if finish_requested is not None:
            summary = str(finish_requested["input"].get("summary", "") or last_summary)
            deliverables = list(finish_requested["input"].get("deliverables") or [])
            session.final_message = summary

            if verify_pass_enabled and not wrapup_sent:
                # Blocking audit gate: finish_task is rejected until
                # verify_deliverables reports all_ok AND one independent
                # audit round has run. Bounded rounds so a genuinely
                # impossible check cannot burn the whole time budget;
                # after the bound, the best-effort summary is returned
                # with the defects logged.
                check_json = _verify_deliverables_in_container(session, deliverables)
                all_ok = _parse_all_ok(check_json)
                if (not all_ok or not audited) and audit_rounds < max_audit_rounds:
                    audit_rounds += 1
                    audited = True
                    verdict = (
                        "REJECTED: deliverable verification FAILED. Fix every "
                        "defect below, re-run verify_deliverables, and only "
                        "then call finish_task again."
                        if not all_ok
                        else "Verification passed. Run the independent audit "
                        "below; if it finds any defect, fix it before "
                        "calling finish_task again."
                    )
                    session.log(
                        f"Step {step}: finish_task blocked (round {audit_rounds}, all_ok={all_ok})."
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": finish_requested["id"],
                            "content": (
                                f"{verdict}\nPre-exit verification check:\n{check_json}"
                                f"\n\n{VERIFICATION_AUDIT_PROMPT}"
                            ),
                        }
                    )
                    messages.append({"role": "user", "content": tool_results})
                    continue
                if not all_ok:
                    session.log(
                        f"Step {step}: audit rounds exhausted ({max_audit_rounds}); "
                        f"returning best-effort summary. Last check: {check_json[:500]}"
                    )

            return summary

        messages.append({"role": "user", "content": tool_results})

        if input_tokens > compact_thresh:
            session.log(f"Step {step}: compacting history at {input_tokens} input tokens.")
            messages = _compact_history(messages, session)

    return last_summary or session.final_message
