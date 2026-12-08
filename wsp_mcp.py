from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import uuid

from jev import _extract_json_obj
from wsp_kernel import WeightPatchSpec


WSP_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "wsp_status",
        "description": "Report active weight_commit_id, staged patch status, dossier count, and probe readiness.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "wsp_list_dossiers",
        "description": "List Wake-phase causal failure dossiers awaiting Sleep repair.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "modality": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "wsp_localize_defect",
        "description": "Run exact tangent-plane beta attribution over pending failure dossiers and pass controls.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "modality": {"type": "string"},
                "pass_prompts": {"type": "array", "items": {"type": "string"}},
                "top_k_heads": {"type": "integer", "default": 12},
                "top_k_mlps": {"type": "integer", "default": 24},
            },
        },
    },
    {
        "name": "wsp_inspect_weights",
        "description": "Inspect model parameter list, tensor stats, head slice, or MLP neuron slice.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["list", "tensor", "head", "mlp"], "default": "list"},
                "pattern": {"type": "string", "default": ""},
                "param_name": {"type": "string"},
                "head_idx": {"type": "integer"},
                "num_heads": {"type": "integer"},
                "head_dim": {"type": "integer"},
                "neuron_idx": {"type": "integer"},
                "transposed": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "wsp_stage_patch",
        "description": "Stage a sparse WeightPatchSpec in-memory with strict sparsity and norm bounds.",
        "inputSchema": {
            "type": "object",
            "required": ["ops"],
            "properties": {
                "description": {"type": "string", "default": ""},
                "dossier_ids": {"type": "array", "items": {"type": "string"}},
                "ops": {"type": "array", "items": {"type": "object"}},
                "max_param_frac": {"type": "number", "default": 0.01},
                "max_rel_norm": {"type": "number", "default": 0.25},
            },
        },
    },
    {
        "name": "wsp_evaluate_gate",
        "description": "Run the anti-Goodhart CausalCommitGate on the currently staged patch using external verifiers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "min_fail_gain": {"type": "number", "default": 0.0},
                "max_regression_drop": {"type": "number", "default": 0.0},
                "require_improvement": {"type": "boolean", "default": True},
                "auto_rollback_on_reject": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "wsp_commit_patch",
        "description": "Fail-closed commit of the staged & gate-accepted patch, issuing a new weight_commit_id.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "wsp_rollback",
        "description": "Rollback staged changes or checkout a prior weight_commit_id (including 'base').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "commit_id": {"type": "string"},
                "staged_only": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "wsp_history",
        "description": "Return committed weight diffs and agent commit provenance history.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

DEFAULT_WSP_TOOLS: List[str] = [s["name"] for s in WSP_TOOL_SCHEMAS]


class _ThreadedMCPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WSPMCPServer:
    """Streamable HTTP JSON-RPC 2.0 MCP server exposing the Sleep-phase Weight-Space Kernel."""

    def __init__(self, orchestrator: Any, host: str = "127.0.0.1", port: int = 8899) -> None:
        self.orchestrator = orchestrator
        self.host = host
        self.port = int(port)
        self._lock = threading.RLock()
        self._sessions: Dict[str, bool] = {}
        self._server: Optional[_ThreadedMCPServer] = None
        self._thread: Optional[threading.Thread] = None

    def dispatch_tool(self, name: str, args: Dict[str, Any]) -> Tuple[Any, bool]:
        with self._lock:
            orch = self.orchestrator
            kernel = orch.kernel
            agent = orch.agent

            if name == "wsp_status":
                return {
                    "active_commit_id": kernel.active_commit_id,
                    "agent_commit_id": agent.weight_commit_id,
                    "has_staged": kernel.has_staged,
                    "staged_stats": dict(kernel._staged_stats),
                    "gate_accepted": bool(kernel._verified_gate.accepted) if kernel._verified_gate else None,
                    "num_commits": len(kernel.commits),
                    "num_dossiers": len(agent.failure_dossiers),
                    "probe_ready": bool(agent.hidden_probe.ready),
                    "probe_obs": len(agent.hidden_probe.y_buf),
                    "pearl_rows": len(agent.pearl.history),
                }, False

            if name == "wsp_list_dossiers":
                mod = args.get("modality")
                lim = int(args.get("limit", 20))
                dossiers = [
                    d for d in agent.failure_dossiers
                    if (not mod or d.modality == mod)
                ][-lim:]
                return {
                    "count": len(dossiers),
                    "dossiers": [
                        {
                            "dossier_id": d.dossier_id,
                            "timestamp": d.timestamp,
                            "weight_commit_id": d.weight_commit_id,
                            "modality": d.modality,
                            "prompt": d.prompt[:240],
                            "solved": d.solved,
                            "chi_0": d.chi_0,
                            "max_rep_ratio": d.max_rep_ratio,
                            "verifier_blind_warning": d.verifier_blind_warning,
                            "prompt_do_estimates": d.prompt_do_estimates,
                            "causal_substrate_defect": d.causal_substrate_defect,
                            "trajectory": d.trajectory,
                        }
                        for d in dossiers
                    ],
                }, False

            if name == "wsp_localize_defect":
                rep = orch.localize_pending_dossiers(
                    pass_prompts=args.get("pass_prompts"),
                    modality=args.get("modality"),
                    top_k_heads=int(args.get("top_k_heads", 12)),
                    top_k_mlps=int(args.get("top_k_mlps", 24)),
                )
                return rep.to_dict(), False

            if name == "wsp_inspect_weights":
                mode = str(args.get("mode", "list"))
                if mode == "list":
                    return {"modules": kernel.list_modules(str(args.get("pattern", "")))}, False
                p_name = str(args.get("param_name", ""))
                if mode == "tensor":
                    return kernel.inspect_tensor_stats(p_name), False
                if mode == "head":
                    return kernel.inspect_head_slice(
                        p_name,
                        int(args["head_idx"]),
                        int(args["num_heads"]),
                        int(args["head_dim"]),
                        bool(args.get("transposed", False)),
                    ), False
                if mode == "mlp":
                    return kernel.inspect_mlp_neuron(
                        p_name,
                        int(args["neuron_idx"]),
                        bool(args.get("transposed", False)),
                    ), False
                return {"error": f"Unknown inspect mode '{mode}'"}, True

            if name == "wsp_stage_patch":
                spec = WeightPatchSpec.from_dict(args)
                stats = kernel.stage_patch(spec)
                return {"staged": True, **stats}, False

            if name == "wsp_evaluate_gate":
                if orch.eval_fn is None:
                    return {"error": "No external eval_fn configured on WakeSleepOrchestrator"}, True
                decision = orch.gate.evaluate_staged_patch(
                    kernel=kernel,
                    eval_fn=orch.eval_fn,
                    failure_tasks=orch.failure_tasks or [],
                    regression_tasks=orch.regression_tasks or [],
                    min_fail_gain=float(args.get("min_fail_gain", 0.0)),
                    max_regression_drop=float(args.get("max_regression_drop", 0.0)),
                    require_improvement=bool(args.get("require_improvement", True)),
                    auto_rollback_on_reject=bool(args.get("auto_rollback_on_reject", True)),
                )
                return decision.to_dict(), (not decision.accepted)

            if name == "wsp_commit_patch":
                rec = orch.commit_verified_patch()
                return rec.to_dict(), False

            if name == "wsp_rollback":
                if bool(args.get("staged_only", False)) or not args.get("commit_id"):
                    did = kernel.rollback_staged()
                    return {"rolled_back_staged": did, "active_commit_id": kernel.active_commit_id}, False
                cid = str(args["commit_id"])
                active = orch.rollback_to(cid)
                return {"active_commit_id": active}, False

            if name == "wsp_history":
                return {
                    "active_commit_id": kernel.active_commit_id,
                    "commit_order": list(kernel.commit_order),
                    "commits": [kernel.commits[c].to_dict() for c in kernel.commit_order if c in kernel.commits],
                    "agent_events": list(agent.weight_commit_history),
                }, False

            return {"error": f"Unknown tool '{name}'"}, True

    def _make_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: Any, session_id: Optional[str] = None) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8") if obj is not None else b""
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if session_id:
                    self.send_header("Mcp-Session-Id", session_id)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path.rstrip("/") not in ("/mcp", ""):
                    self._send_json(404, {"error": "Not Found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else "{}"
                try:
                    req = json.loads(raw)
                except json.JSONDecodeError as exc:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
                    return

                req_id = req.get("id")
                method = str(req.get("method", ""))
                params = req.get("params") or {}
                sid = self.headers.get("Mcp-Session-Id")

                if method == "initialize":
                    sid = sid or f"wsp-{uuid.uuid4().hex[:12]}"
                    srv._sessions[sid] = True
                    self._send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "metacog-wsp-mcp", "version": "1.0"},
                            },
                        },
                        session_id=sid,
                    )
                    return

                if method == "notifications/initialized":
                    self._send_json(202, {} if req_id is not None else None, session_id=sid)
                    return

                if method == "tools/list":
                    self._send_json(
                        200,
                        {"jsonrpc": "2.0", "id": req_id, "result": {"tools": WSP_TOOL_SCHEMAS}},
                        session_id=sid,
                    )
                    return

                if method == "tools/call":
                    t_name = str(params.get("name", ""))
                    t_args = params.get("arguments") or {}
                    try:
                        res_obj, is_err = srv.dispatch_tool(t_name, t_args)
                        res_txt = json.dumps(res_obj, ensure_ascii=False, indent=2)
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [{"type": "text", "text": res_txt}],
                                    "isError": bool(is_err),
                                },
                            },
                            session_id=sid,
                        )
                    except Exception as exc:
                        err_txt = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [{"type": "text", "text": err_txt}],
                                    "isError": True,
                                },
                            },
                            session_id=sid,
                        )
                    return

                self._send_json(
                    200,
                    {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}},
                    session_id=sid,
                )

        return Handler

    def start_background(self) -> Tuple[str, int]:
        if self._server is not None:
            return self.host, self.port
        self._server = _ThreadedMCPServer((self.host, self.port), self._make_handler())
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="wsp-mcp-server")
        self._thread.start()
        return self.host, self.port

    def serve_forever(self) -> None:
        if self._server is None:
            self._server = _ThreadedMCPServer((self.host, self.port), self._make_handler())
            self.port = int(self._server.server_address[1])
        self._server.serve_forever()

    def stop(self) -> None:
        srv = self._server
        thr = self._thread
        self._server = None
        self._thread = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if thr is not None and thr.is_alive():
            thr.join(timeout=2.0)


class WSPMCPTool:
    """Streamable HTTP MCP client for the Metacog Weight-Space Programming server."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8899/mcp",
        api_token: Optional[str] = None,
        timeout: float = 20.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.api_token = api_token
        self.timeout = float(timeout)
        self.session_id: Optional[str] = None
        self._req_id = 0
        self._initialized = False
        self.available_tools: List[str] = list(DEFAULT_WSP_TOOLS)
        self.evidence_log: List[str] = []
        self.last_status: str = "not connected yet"

    @property
    def is_connected(self) -> bool:
        return self._initialized

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _headers(self) -> Dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.api_token:
            hdrs["Authorization"] = f"Bearer {self.api_token}"
        if self.session_id:
            hdrs["Mcp-Session-Id"] = self.session_id
        return hdrs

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
            raw = resp.read().decode("utf-8", errors="replace")
            if is_notification or not raw.strip():
                return {}
            data = json.loads(raw)
            if "error" in data and data["error"]:
                err = data["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise RuntimeError(f"WSP MCP error ({method}): {msg}")
            return data.get("result", data)

    def ensure_connected(self) -> bool:
        if self._initialized:
            return True
        try:
            self._rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "metacog-wsp-client", "version": "1.0"},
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
            self.last_status = f"connected ({len(self.available_tools)} tools)"
            return True
        except Exception as exc:
            self.last_status = f"unreachable ({type(exc).__name__}: {exc})"
            return False

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        if not self._initialized and not self.ensure_connected():
            return f"WSP_ERROR: server at {self.url} is {self.last_status}"
        try:
            res = self._rpc("tools/call", {"name": name, "arguments": dict(arguments or {})}, timeout=self.timeout)
            content = res.get("content", []) if isinstance(res, dict) else []
            text = "\n".join(c.get("text", str(c)) for c in content if isinstance(c, dict)) if isinstance(content, list) else str(res)
            if isinstance(res, dict) and res.get("isError"):
                return f"WSP_ERROR: {text}"
            self.evidence_log = (self.evidence_log + [f"[WSP:{name}]\n{text[:2200]}"])[-5:]
            return text
        except Exception as exc:
            self._initialized = False
            return f"WSP_ERROR: {type(exc).__name__}: {exc}"

    def execute_json(self, raw: str) -> str:
        cmd = _extract_json_obj(raw)
        if not cmd:
            return f"WSP_ERROR: Expected JSON command, got: {raw[:180]}"
        tool_name = str(cmd.get("tool") or cmd.get("name") or cmd.get("op") or "wsp_status").strip()
        args = dict(cmd["arguments"]) if isinstance(cmd.get("arguments"), dict) else {
            k: v for k, v in cmd.items() if k not in ("tool", "name", "op")
        }
        if tool_name not in self.available_tools:
            return f"WSP_ERROR: Unknown WSP tool '{tool_name}'. Available: {', '.join(self.available_tools)}"
        return self.call_tool(tool_name, args)
