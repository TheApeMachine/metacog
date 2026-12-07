from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request
import uuid

from jev import _extract_json_obj
from prompts import PromptStore, get_default_prompts


DEFAULT_HINDSIGHT_TOOLS: List[str] = [
    "recall",
    "reflect",
    "retain",
    "sync_retain",
    "list_mental_models",
    "get_mental_model",
    "create_mental_model",
    "update_mental_model",
    "refresh_mental_model",
    "list_directives",
    "create_directive",
    "list_memories",
    "get_memory",
    "list_documents",
    "get_document",
    "list_tags",
    "get_bank",
    "get_bank_stats",
    "list_banks",
    "list_operations",
    "get_operation",
]

_EMPTY_PAYLOADS = {"", "{}", "[]", "null", "none", '{"items": []}', '{"results": []}', '{"memories": []}', '{"mental_models": []}'}


def _looks_like_error_payload(text: str) -> bool:
    low = text.strip().lower()
    if not low:
        return True
    if low.startswith(("memory_error", "error:", "validation error")):
        return True
    # Catch server-side Hindsight error responses returned with isError=False
    if any(tok in low for tok in ("not found", "validation error", "traceback (most recent", "internal server error", "connection refused")):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and any(k in obj for k in ("error", "detail", "errors", "message")):
                return True
        except json.JSONDecodeError:
            if len(low) < 400:
                return True
    return False


def _looks_empty_payload(text: str) -> bool:
    cleaned = text.strip()
    if cleaned.lower() in _EMPTY_PAYLOADS:
        return True
    try:
        obj = json.loads(cleaned)
        if obj in (None, [], {}):
            return True
        if isinstance(obj, dict):
            # e.g. {"results": [], "total": 0} or {"items": [], "count": 0}
            list_keys = [k for k in ("results", "items", "memories", "mental_models", "documents", "facts", "directives") if k in obj]
            if list_keys and all(isinstance(obj[k], list) and len(obj[k]) == 0 for k in list_keys):
                return True
    except json.JSONDecodeError:
        pass
    return False


class HindsightMCPTool:
    """
    Streamable HTTP MCP client for a Hindsight memory server (e.g. http://localhost:8888/mcp).

    Supports:
      - Automatic MCP session initialization, bank bootstrapping & tool discovery (`tools/list`)
      - Pre-turn context collection (`collect_context`: recall + mental models)
      - Interactive agentic exploration (`execute_json`: all Hindsight MCP tools)
      - End-of-turn write-back (`retain_turn`: structured conversation + artifact retain)
    """

    def __init__(
        self,
        url: str = "http://localhost:8888/mcp",
        bank_id: Optional[str] = "metacog",
        api_token: Optional[str] = None,
        timeout: float = 12.0,
        prompts: Optional[PromptStore] = None,
    ) -> None:
        self.prompts = prompts or get_default_prompts()
        base = url.rstrip("/")
        self.base_url = base
        self.bank_id = bank_id.strip() if isinstance(bank_id, str) and bank_id.strip() else "metacog"
        # Detect if user already passed a per-bank URL like http://localhost:8888/mcp/my-bank
        tail = base.split("/mcp/", 1)[1].strip("/") if "/mcp/" in base else ""
        if tail:
            self.bank_id = tail
            self.url = f"{base}/"
            self._single_bank_url = True
        else:
            # Stay on the root `/mcp` endpoint (multi-bank mode) so `create_bank` / `list_banks`
            # are available, while also sending X-Bank-Id & passing bank_id cleanly.
            self.url = base
            self._single_bank_url = False

        self.api_token = api_token
        self.timeout = timeout
        self.session_id: Optional[str] = None
        self._req_id = 0
        self._initialized = False
        self._bank_ready = False
        self.available_tools: List[str] = list(DEFAULT_HINDSIGHT_TOOLS)
        self.evidence_log: List[str] = []
        self.last_status: str = "not connected yet"
        self.chat_session_id: str = f"metacog-chat-{uuid.uuid4().hex[:10]}"
        self.session_started_at: str = datetime.now(timezone.utc).isoformat()
        self.turn_records: List[Dict[str, Any]] = []

    @property
    def is_connected(self) -> bool:
        return self._initialized

    def reset_session(self) -> None:
        self.evidence_log = []
        self.turn_records = []
        self.chat_session_id = f"metacog-chat-{uuid.uuid4().hex[:10]}"
        self.session_started_at = datetime.now(timezone.utc).isoformat()

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _headers(self) -> Dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.bank_id:
            hdrs["X-Bank-Id"] = self.bank_id
        if self.api_token:
            hdrs["Authorization"] = f"Bearer {self.api_token}"
        if self.session_id:
            hdrs["Mcp-Session-Id"] = self.session_id
        return hdrs

    def _parse_mcp_body(self, raw_body: str, content_type: str) -> Dict[str, Any]:
        body = raw_body.strip()
        if not body:
            return {}
        if "text/event-stream" in content_type.lower() or body.startswith("event:") or body.startswith("data:"):
            last_obj: Dict[str, Any] = {}
            for line in body.splitlines():
                line = line.strip()
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload and payload != "[DONE]":
                        try:
                            parsed = json.loads(payload)
                            if isinstance(parsed, dict):
                                last_obj = parsed
                        except json.JSONDecodeError:
                            continue
            return last_obj
        parsed = json.loads(body)
        return parsed if isinstance(parsed, dict) else {"result": parsed}

    def _rpc(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        is_notification: bool = False,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not is_notification:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            ctype = resp.headers.get("Content-Type", "application/json")
            raw = resp.read().decode("utf-8", errors="replace")
            if is_notification:
                return {}
            data = self._parse_mcp_body(raw, ctype)
            if "error" in data and data["error"]:
                err = data["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise RuntimeError(f"MCP error ({method}): {msg}")
            return data.get("result", data)

    def _ensure_bank_exists(self) -> None:
        if self._bank_ready or not self._initialized:
            return
        if "create_bank" in self.available_tools:
            try:
                self._rpc(
                    "tools/call",
                    {
                        "name": "create_bank",
                        "arguments": {
                            "bank_id": self.bank_id,
                            "name": f"Metacog ({self.bank_id})",
                            "mission": str(self.prompts.get("hindsight.bank_mission", "")),
                        },
                    },
                    timeout=8.0,
                )
                self._bank_ready = True
                return
            except Exception:
                pass
        # If create_bank is not exposed (single-bank mode), mark ready and let first retain auto-create
        self._bank_ready = True

    def ensure_connected(self) -> bool:
        if self._initialized:
            self._ensure_bank_exists()
            return True
        try:
            self._rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "metacog-pearl-mcts", "version": "6.3"},
                },
                timeout=5.0,
            )
            try:
                self._rpc("notifications/initialized", {}, is_notification=True, timeout=3.0)
            except Exception:
                pass
            tools_res = self._rpc("tools/list", {}, timeout=5.0)
            tools_list = tools_res.get("tools", []) if isinstance(tools_res, dict) else []
            names = [str(t["name"]) for t in tools_list if isinstance(t, dict) and "name" in t]
            if names:
                self.available_tools = names
            self._initialized = True
            self._ensure_bank_exists()
            self.last_status = f"connected (bank={self.bank_id}, {len(self.available_tools)} tools)"
            return True
        except Exception:
            # Fallback for stateless MCP endpoints that don't require initialize
            try:
                tools_res = self._rpc("tools/list", {}, timeout=5.0)
                tools_list = tools_res.get("tools", []) if isinstance(tools_res, dict) else []
                names = [str(t["name"]) for t in tools_list if isinstance(t, dict) and "name" in t]
                if names:
                    self.available_tools = names
                self._initialized = True
                self._ensure_bank_exists()
                self.last_status = f"connected-stateless (bank={self.bank_id}, {len(self.available_tools)} tools)"
                return True
            except Exception as exc2:
                self.last_status = f"unreachable ({type(exc2).__name__}: {exc2})"
                return False

    def _extract_tool_text(self, result: Dict[str, Any]) -> str:
        if not isinstance(result, dict):
            return str(result)
        if result.get("isError"):
            content = result.get("content", [])
            err_txt = "\n".join(c.get("text", str(c)) for c in content if isinstance(c, dict)) if isinstance(content, list) else str(content)
            return f"MEMORY_ERROR: {err_txt}"
        content = result.get("content")
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    if "text" in item:
                        parts.append(str(item["text"]))
                    else:
                        parts.append(json.dumps(item, ensure_ascii=False))
                else:
                    parts.append(str(item))
            if parts:
                return "\n".join(parts)
        if "structuredContent" in result:
            return json.dumps(result["structuredContent"], ensure_ascii=False, indent=2)
        return json.dumps(result, ensure_ascii=False, indent=2)

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        if not self._initialized:
            if not self.ensure_connected():
                return f"MEMORY_ERROR: Hindsight MCP server at {self.url} is {self.last_status}"
        args = dict(arguments or {})
        if not self._single_bank_url and self.bank_id and "bank_id" not in args and name not in ("list_banks",):
            args["bank_id"] = self.bank_id
        call_timeout = 25.0 if name in ("reflect", "sync_retain") else self.timeout
        try:
            res = self._rpc("tools/call", {"name": name, "arguments": args}, timeout=call_timeout)
            text = self._extract_tool_text(res)
            if _looks_like_error_payload(text):
                # If the bank didn't exist yet and we hit "not found", create it once and retry
                if "not found" in text.lower() and "bank" in text.lower() and not self._bank_ready:
                    self._ensure_bank_exists()
                    res = self._rpc("tools/call", {"name": name, "arguments": args}, timeout=call_timeout)
                    text = self._extract_tool_text(res)
                if _looks_like_error_payload(text) and not text.startswith("MEMORY_ERROR"):
                    return f"MEMORY_ERROR: {text[:300]}"
            return text
        except Exception as exc:
            # Mark disconnected and retry once only if reconnection succeeds quickly
            self._initialized = False
            self._bank_ready = False
            self.session_id = None
            if self.ensure_connected():
                try:
                    res = self._rpc("tools/call", {"name": name, "arguments": args}, timeout=call_timeout)
                    text = self._extract_tool_text(res)
                    if _looks_like_error_payload(text) and not text.startswith("MEMORY_ERROR"):
                        return f"MEMORY_ERROR: {text[:300]}"
                    return text
                except Exception as exc2:
                    return f"MEMORY_ERROR: {type(exc2).__name__}: {exc2}"
            return f"MEMORY_ERROR: {type(exc).__name__}: {exc}"

    def _record_evidence(self, label: str, text: str) -> None:
        cleaned = text.strip()
        if _looks_like_error_payload(cleaned) or _looks_empty_payload(cleaned):
            return
        entry = f"[{label}]\n{cleaned[:2200]}"
        self.evidence_log = (self.evidence_log + [entry])[-5:]

    def collect_context(self, user_prompt: str, max_tokens: int = 2048) -> str:
        """
        Step 2: Collect relevant long-term context from Hindsight before generating
        the initial draft (recall facts/observations + list any relevant mental models).
        Silently skips empty or error payloads so raw server errors never pollute the prompt.
        """
        if not user_prompt.strip():
            return ""
        # Re-probe connection on every turn so starting Hindsight mid-session auto-connects
        if not self._initialized and not self.ensure_connected():
            return ""
        # Skip pre-turn recall on ultra-short casual greetings ("hi", "hello", "thanks")
        if len(user_prompt.strip().split()) <= 2 and len(user_prompt.strip()) <= 16:
            return ""

        chunks: List[str] = []
        recalled = self.call_tool("recall", {
            "query": user_prompt[:800],
            "budget": "mid",
            "max_tokens": max_tokens,
        })
        if not _looks_like_error_payload(recalled) and not _looks_empty_payload(recalled):
            chunks.append(f"RECALLED MEMORIES:\n{recalled[:2200]}")

        if "list_mental_models" in self.available_tools:
            models = self.call_tool("list_mental_models", {})
            if not _looks_like_error_payload(models) and not _looks_empty_payload(models):
                chunks.append(f"AVAILABLE MENTAL MODELS:\n{models[:900]}")

        combined = "\n\n".join(chunks)
        if combined:
            self._record_evidence("Pre-Turn Hindsight Recall", combined)
        return combined

    def execute_json(self, raw: str) -> str:
        """
        Step 5: Execute an agent-chosen Hindsight MCP tool call from JSON.
        Accepts either `{"tool": "reflect", "arguments": {...}}` or shorthand `{"op": "reflect", ...}`.
        """
        cmd = _extract_json_obj(raw)
        if not cmd:
            return f"MEMORY_ERROR: Expected JSON command, got: {raw[:180]}"
        tool_name = str(cmd.get("tool") or cmd.get("name") or cmd.get("op") or "recall").strip()
        if "arguments" in cmd and isinstance(cmd["arguments"], dict):
            args = dict(cmd["arguments"])
        else:
            args = {k: v for k, v in cmd.items() if k not in ("tool", "name", "op")}
        if tool_name not in self.available_tools:
            return f"MEMORY_ERROR: Unknown Hindsight tool '{tool_name}'. Available: {', '.join(self.available_tools)}"
        result = self.call_tool(tool_name, args)
        self._record_evidence(f"Hindsight:{tool_name}", result)
        return result

    def retain_turn(
        self,
        user_prompt: str,
        assistant_reply: str,
        trajectory: str = "",
        workspace_files: Optional[List[str]] = None,
        workspace_report: str = "",
        web_urls: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> str:
        """
        Step 8: Retain everything produced in this round into Hindsight memory
        before handing back to the user prompt.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        turn_entry: Dict[str, Any] = {
            "timestamp": now_iso,
            "user": user_prompt,
            "assistant": assistant_reply,
        }
        artifacts: Dict[str, Any] = {}
        if trajectory:
            artifacts["metacog_trajectory"] = trajectory
        if workspace_files:
            artifacts["workspace_files"] = workspace_files[:30]
        if workspace_report:
            artifacts["workspace_verification"] = workspace_report[:1200]
        if web_urls:
            artifacts["web_sources"] = web_urls[:10]
        if artifacts:
            turn_entry["artifacts"] = artifacts

        self.turn_records.append(turn_entry)
        conversation_payload: List[Dict[str, Any]] = []
        for rec in self.turn_records[-12:]:
            conversation_payload.append({"role": "user", "content": rec["user"], "timestamp": rec["timestamp"]})
            asst_content = rec["assistant"]
            if "artifacts" in rec:
                asst_content += "\n\n[Round Artifacts]\n" + json.dumps(rec["artifacts"], ensure_ascii=False, indent=2)
            conversation_payload.append({"role": "assistant", "content": asst_content, "timestamp": rec["timestamp"]})

        ctx = str(self.prompts.get("hindsight.retain_context", "Interactive metacognitive terminal chat session"))
        args: Dict[str, Any] = {
            "content": json.dumps(conversation_payload, ensure_ascii=False),
            "context": ctx,
            "timestamp": self.session_started_at,
            "document_id": self.chat_session_id,
            "tags": tags or ["metacog", "hf-chat"],
        }
        return self.call_tool("retain", args)

    def evidence_summary(self) -> str:
        return "\n\n---\n".join(self.evidence_log)
