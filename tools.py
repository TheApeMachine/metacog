from __future__ import annotations

import atexit
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
import urllib.request
import uuid

from jev import _extract_json_obj


class PlaywrightBrowserTool:
    def __init__(self) -> None:
        self._pw = self._browser = self._ctx = self._page = None
        self.last_url = self.last_title = ""
        self.evidence_log: List[str] = []
        self.visited_urls: List[str] = []
        self._links: List[Dict[str, str]] = []
        atexit.register(self.close)

    def _ensure_page(self):
        if self._page is not None:
            return self._page
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        self._ctx = self._browser.new_context(
            viewport={"width": 1280, "height": 860},
            locale="en-US",
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        )
        self._page = self._ctx.new_page()
        return self._page

    def close(self) -> None:
        for obj, meth in ((self._ctx, "close"), (self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    getattr(obj, meth)()
                except Exception:
                    pass
        self._page = self._ctx = self._browser = self._pw = None

    def _snapshot_page(self, page) -> str:
        self.last_url = page.url
        if self.last_url and self.last_url not in self.visited_urls:
            self.visited_urls = (self.visited_urls + [self.last_url])[-12:]
        try:
            self.last_title = page.title()
        except Exception:
            self.last_title = ""
        data = page.evaluate("""() => {
            const isBing = location.hostname.includes('bing.com');
            const isDdg = location.hostname.includes('duckduckgo.com');
            if (isBing) {
                const items = Array.from(document.querySelectorAll('li.b_algo')).slice(0, 10);
                if (items.length > 0) {
                    const links = [];
                    const lines = [];
                    items.forEach((li, i) => {
                        const a = li.querySelector('h2 a[href]');
                        const p = li.querySelector('.b_caption p, p');
                        const title = a ? (a.innerText || '').trim() : '';
                        const href = a ? a.href : '';
                        const snip = p ? (p.innerText || '').trim().replace(/\\s+/g, ' ') : '';
                        if (title && href.startsWith('http')) {
                            links.push({ idx: links.length + 1, text: title.slice(0, 80), href });
                            lines.push(`[${links.length}] ${title}\\n    ${snip.slice(0, 220)}`);
                        }
                    });
                    return { text: lines.join('\\n\\n').slice(0, 2600), links };
                }
            }
            if (isDdg) {
                const items = Array.from(document.querySelectorAll('.result')).slice(0, 10);
                if (items.length > 0) {
                    const links = [];
                    const lines = [];
                    items.forEach((el) => {
                        const a = el.querySelector('a.result__a[href]');
                        const p = el.querySelector('.result__snippet');
                        const title = a ? (a.innerText || '').trim() : '';
                        const href = a ? a.href : '';
                        const snip = p ? (p.innerText || '').trim().replace(/\\s+/g, ' ') : '';
                        if (title && href.startsWith('http')) {
                            links.push({ idx: links.length + 1, text: title.slice(0, 80), href });
                            lines.push(`[${links.length}] ${title}\\n    ${snip.slice(0, 220)}`);
                        }
                    });
                    if (links.length > 0) return { text: lines.join('\\n\\n').slice(0, 2600), links };
                }
            }
            const rootEl = document.querySelector('main, article, [role="main"]') || document.body;
            const links = Array.from(document.querySelectorAll('a[href]')).slice(0, 20).map((a, i) => ({
                idx: i + 1, text: (a.innerText || '').trim().replace(/\\s+/g, ' ').slice(0, 70), href: a.href
            })).filter(x => x.text.length > 0 && x.href.startsWith('http'));
            let body = '';
            if (rootEl) {
                const clone = rootEl.cloneNode(true);
                clone.querySelectorAll('nav, header, footer, script, style, noscript, aside').forEach(el => el.remove());
                body = (clone.innerText || '').replace(/\\n{3,}/g, '\\n\\n').trim();
            }
            return { text: body.slice(0, 3200), links };
        }""")
        self._links = data.get("links", [])
        link_lines = "\n".join(f"  [{l['idx']}] {l['text']} -> {l['href']}" for l in self._links[:12])
        body_text = str(data.get("text", "")).strip()
        snap = f"URL: {self.last_url}\nTITLE: {self.last_title}\nCONTENT:\n{body_text}"
        if link_lines:
            snap += f"\nLINKS:\n{link_lines}"
        # Never pollute web evidence with empty or about:blank snapshots
        if self.last_url and not self.last_url.startswith("about:") and (body_text or link_lines):
            self.evidence_log = (self.evidence_log + [snap])[-3:]
        return snap

    def execute_json(self, raw: str) -> str:
        cmd = _extract_json_obj(raw)
        if not cmd:
            return f"BROWSE_ERROR: Expected JSON command, got: {raw[:180]}"
        op = str(cmd.get("op", "search")).lower()
        try:
            page = self._ensure_page()
            if op == "search":
                q = str(cmd.get("query", "")).strip()
                if not q:
                    return "BROWSE_ERROR: Empty search query"
                page.goto(f"https://html.duckduckgo.com/html/?q={urllib.request.quote(q)}&kl=us-en", wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(500)
                snap = self._snapshot_page(page)
                if len(self._links) == 0 or "anomaly" in snap.lower():
                    page.goto(f"https://www.bing.com/search?q={urllib.request.quote(q)}&setlang=en&cc=US&mkt=en-US", wait_until="domcontentloaded", timeout=15000)
                    page.wait_for_timeout(700)
                    snap = self._snapshot_page(page)
                return snap
            if op == "open":
                url = str(cmd.get("url", "")).strip()
                if not url.startswith(("http://", "https://")):
                    return f"BROWSE_ERROR: Invalid URL '{url}'"
                page.goto(url, wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(700)
                return self._snapshot_page(page)
            if op == "click":
                if not self.last_url or self.last_url.startswith("about:"):
                    return "BROWSE_ERROR: No page open yet; use 'search' or 'open' first."
                tgt = cmd.get("target", cmd.get("index", ""))
                if isinstance(tgt, int) or (isinstance(tgt, str) and tgt.isdigit()):
                    match = next((l for l in self._links if l["idx"] == int(tgt)), None)
                    if match:
                        page.goto(match["href"], wait_until="domcontentloaded", timeout=15000)
                        page.wait_for_timeout(600)
                        return self._snapshot_page(page)
                page.get_by_text(str(tgt), exact=False).first.click(timeout=5000)
                page.wait_for_timeout(700)
                return self._snapshot_page(page)
            if op == "type":
                if not self.last_url or self.last_url.startswith("about:"):
                    return "BROWSE_ERROR: No page open yet; use 'search' or 'open' first."
                sel, txt = str(cmd.get("selector", "input")), str(cmd.get("text", ""))
                page.locator(sel).first.fill(txt, timeout=5000)
                if cmd.get("submit", True):
                    page.locator(sel).first.press("Enter")
                    page.wait_for_timeout(800)
                return self._snapshot_page(page)
            if op == "scroll":
                if not self.last_url or self.last_url.startswith("about:"):
                    return "BROWSE_ERROR: No page open yet; use 'search' or 'open' first."
                page.mouse.wheel(0, 650 if str(cmd.get("direction", "down")).lower() != "up" else -650)
                page.wait_for_timeout(400)
                return self._snapshot_page(page)
            return f"BROWSE_ERROR: Unknown op '{op}'"
        except ImportError:
            return "BROWSE_ERROR: playwright not installed (`pip install playwright && playwright install chromium`)."
        except Exception as exc:
            return f"BROWSE_ERROR: {type(exc).__name__}: {exc}"

    def evidence_summary(self) -> str:
        return "\n\n---\n".join(self.evidence_log)


class ProjectWorkspaceTool:
    """
    Sandboxed project workspace & terminal tool.
    Shares `./workspace` (or configured root_dir) with the host OS and executes
    shell/Python/test commands inside an isolated Docker container when `use_docker=True`
    (failing closed if Docker is unavailable; pass `use_docker=False` for explicit local mode).
    """

    def __init__(
        self,
        root_dir: str = "./workspace",
        allow_exec: bool = True,
        use_docker: bool = True,
        docker_image: str = "python:3.12-slim",
        command_timeout: int = 30,
    ) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.active_project: Optional[Path] = None
        self.allow_exec = allow_exec
        self.use_docker = use_docker
        self.docker_image = docker_image
        self.command_timeout = command_timeout
        self.last_test_ok: Optional[bool] = None
        self.last_report = ""
        self.touched_files: List[str] = []
        self._container_name: Optional[str] = None
        self._docker_failed_reason: Optional[str] = None
        atexit.register(self.close)

    @property
    def exec_mode_label(self) -> str:
        if not self.allow_exec:
            return "no-exec"
        if self.use_docker and self._docker_failed_reason is None:
            return f"docker:{self.docker_image}"
        if self.use_docker and self._docker_failed_reason is not None:
            return f"docker-unavailable ({self._docker_failed_reason})"
        return "local"

    def close(self) -> None:
        if self._container_name is not None:
            name = self._container_name
            self._container_name = None
            try:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True, timeout=10)
            except Exception:
                pass

    def reset_turn_tracking(self) -> None:
        self.touched_files = []

    def _ensure_docker_container(self) -> Optional[str]:
        if not self.use_docker or self._docker_failed_reason is not None:
            return None
        if self._container_name is not None:
            return self._container_name
        name = f"metacog-ws-{uuid.uuid4().hex[:10]}"
        try:
            proc = subprocess.run(
                [
                    "docker", "run", "-d", "--rm",
                    "--memory=2g", "--cpus=2", "--pids-limit=256",
                    "--name", name,
                    "-v", f"{self.root}:/workspace",
                    "-w", "/workspace",
                    self.docker_image,
                    "sleep", "infinity",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip().splitlines()
                self._docker_failed_reason = err[-1][:100] if err else f"docker exit {proc.returncode}"
                return None
            self._container_name = name
            return name
        except Exception as exc:
            self._docker_failed_reason = f"{type(exc).__name__}: {exc}"[:100]
            return None

    def _run_shell(self, command: str, cwd: Path, timeout: Optional[int] = None) -> Tuple[int, str, str]:
        t_out = timeout or self.command_timeout
        if self.use_docker:
            container = self._ensure_docker_container()
            if container is None:
                raise RuntimeError(f"Docker sandbox unavailable ({self._docker_failed_reason}). Start Docker or pass --no-docker.")
            rel_cwd = cwd.resolve().relative_to(self.root)
            container_cwd = f"/workspace/{rel_cwd.as_posix()}" if str(rel_cwd) != "." else "/workspace"
            proc = subprocess.run(
                ["docker", "exec", "-w", container_cwd, container, "sh", "-lc", command],
                capture_output=True,
                text=True,
                timeout=t_out,
            )
            return proc.returncode, proc.stdout, proc.stderr
        proc = subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=t_out)
        return proc.returncode, proc.stdout, proc.stderr

    def _safe_project_name(self, name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("._") or f"project_{int(time.time())}"

    def _ensure_project(self, name: Optional[str] = None) -> Path:
        if name:
            proj = (self.root / self._safe_project_name(name)).resolve()
            if not proj.is_relative_to(self.root):
                raise ValueError("Invalid project path")
            proj.mkdir(parents=True, exist_ok=True)
            self.active_project = proj
        elif self.active_project is None:
            proj = (self.root / "default_project").resolve()
            proj.mkdir(parents=True, exist_ok=True)
            self.active_project = proj
        return self.active_project

    def _safe_path(self, rel_path: str) -> Path:
        base = self._ensure_project().resolve()
        target = (base / rel_path).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Path escape blocked: {rel_path}")
        return target

    def _record_touched(self, target: Path) -> None:
        rel = str(target.relative_to(self.root))
        if rel not in self.touched_files:
            self.touched_files.append(rel)

    def list_projects(self) -> List[str]:
        if not self.root.exists():
            return []
        return sorted(
            p.name for p in self.root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
        )

    def list_tree(self) -> List[str]:
        if self.active_project is None or not self.active_project.exists():
            return []
        return [
            f"{p.relative_to(self.active_project)} ({p.stat().st_size}B)"
            for p in sorted(self.active_project.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
        ]

    def verify_project(self) -> Tuple[Optional[bool], str]:
        if self.active_project is None or not self.allow_exec:
            return None, ""
        files = self.list_tree()
        if not files:
            return None, ""
        py_files = [f for f in files if f.split(" ")[0].endswith(".py")]
        if not py_files:
            return True, f"Workspace files present: {', '.join(files[:15])}"
        if self.use_docker and self._ensure_docker_container() is None:
            self.last_test_ok = False
            self.last_report = f"Docker sandbox unavailable: {self._docker_failed_reason}"
            return False, self.last_report
        py_bin = "python3" if self.use_docker else sys.executable
        try:
            rc, out, err = self._run_shell(f"{py_bin} -m compileall -q .", self.active_project, timeout=12)
            if rc != 0:
                self.last_test_ok, self.last_report = False, (err or out).strip()
                return False, self.last_report
            if any("test" in f.lower() for f in py_files):
                rc_t, out_t, err_t = self._run_shell(f"{py_bin} -m pytest -q", self.active_project, timeout=20)
                if rc_t not in (0, 5):
                    # If pytest isn't installed in slim container, try unittest discovery
                    if "No module named pytest" in (out_t + err_t):
                        rc_u, out_u, err_u = self._run_shell(f"{py_bin} -m unittest discover -q", self.active_project, timeout=20)
                        if rc_u not in (0, 5):
                            self.last_test_ok, self.last_report = False, (out_u + "\n" + err_u).strip()[-1000:]
                            return False, self.last_report
                        if rc_u == 0:
                            self.last_test_ok, self.last_report = True, (out_u + "\n" + err_u).strip()[-800:] or "unittest passed"
                            return True, self.last_report
                    else:
                        self.last_test_ok, self.last_report = False, (out_t + "\n" + err_t).strip()[-1000:]
                        return False, self.last_report
                if rc_t == 0:
                    self.last_test_ok, self.last_report = True, out_t.strip()[-800:] or "pytest passed"
                    return True, self.last_report
            self.last_test_ok, self.last_report = True, f"compileall OK ({len(py_files)} python files, mode={self.exec_mode_label})"
            return True, self.last_report
        except Exception as exc:
            self.last_test_ok, self.last_report = False, f"verify error: {exc}"
            return False, self.last_report

    def execute_json(self, raw: str) -> str:
        cmd = _extract_json_obj(raw)
        if not cmd:
            return f"WORKSPACE_ERROR: Expected JSON command, got: {raw[:180]}"
        op = str(cmd.get("op", "list_files")).lower()
        try:
            if op == "list_projects":
                projs = self.list_projects()
                return f"Workspace root: {self.root}\nActive project: {self.active_project or '(none)'}\nProjects: {projs}"
            if op == "create_project":
                proj = self._ensure_project(str(cmd.get("name", "project")))
                return f"Project active: {proj} (exec={self.exec_mode_label})\nFiles: {self.list_tree()}"
            if op == "list_files":
                self._ensure_project(str(cmd["project"]) if "project" in cmd else None)
                return f"Project: {self.active_project} (exec={self.exec_mode_label})\nFiles:\n" + ("\n".join(f"  {f}" for f in self.list_tree()) or "  (empty)")
            if op == "read_file":
                if "project" in cmd:
                    self._ensure_project(str(cmd["project"]))
                target = self._safe_path(str(cmd.get("path", "")))
                if not target.is_file():
                    return f"WORKSPACE_ERROR: File not found: {cmd.get('path')}"
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s = max(1, int(cmd.get("start_line", 1))) - 1
                e = min(len(lines), int(cmd.get("end_line", s + 160)))
                return f"FILE {cmd.get('path')} (lines {s+1}-{e} of {len(lines)}):\n" + "\n".join(lines[s:e])
            if op == "edit_file":
                if "project" in cmd:
                    self._ensure_project(str(cmd["project"]))
                target = self._safe_path(str(cmd.get("path", "")))
                if not target.is_file():
                    return f"WORKSPACE_ERROR: File not found: {cmd.get('path')}"
                old_str = str(cmd.get("old", ""))
                new_str = str(cmd.get("new", ""))
                if not old_str:
                    return "WORKSPACE_ERROR: edit_file requires non-empty 'old' string"
                text = target.read_text(encoding="utf-8", errors="replace")
                count = text.count(old_str)
                if count == 0:
                    return f"WORKSPACE_ERROR: 'old' snippet not found in {cmd.get('path')}"
                replace_all = bool(cmd.get("replace_all", False))
                if count > 1 and not replace_all:
                    return f"WORKSPACE_ERROR: 'old' snippet matched {count} times in {cmd.get('path')}; provide more context or set replace_all=true"
                updated = text.replace(old_str, new_str) if replace_all else text.replace(old_str, new_str, 1)
                target.write_text(updated, encoding="utf-8")
                self._record_touched(target)
                self.last_test_ok = None
                return f"Edited {target.relative_to(self._ensure_project())} ({count if replace_all else 1} replacement(s), {len(updated)} chars). Tree: {self.list_tree()}"
            if op == "write_file":
                if "project" in cmd:
                    self._ensure_project(str(cmd["project"]))
                target = self._safe_path(str(cmd.get("path", "")))
                target.parent.mkdir(parents=True, exist_ok=True)
                content = str(cmd.get("content", ""))
                target.write_text(content, encoding="utf-8")
                self._record_touched(target)
                self.last_test_ok = None
                return f"Wrote {target.relative_to(self._ensure_project())} ({len(content)} chars). Tree: {self.list_tree()}"
            if op == "write_files":
                if "project" in cmd:
                    self._ensure_project(str(cmd["project"]))
                written = []
                for item in cmd.get("files", []):
                    target = self._safe_path(str(item["path"]))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(item.get("content", "")), encoding="utf-8")
                    self._record_touched(target)
                    written.append(str(target.relative_to(self._ensure_project())))
                self.last_test_ok = None
                return f"Wrote {len(written)} files ({', '.join(written)}). Tree: {self.list_tree()}"
            if op == "run":
                if not self.allow_exec:
                    return "WORKSPACE_ERROR: Command execution disabled (--no-exec)."
                proj = self._ensure_project(str(cmd["project"]) if "project" in cmd else None)
                command = str(cmd.get("cmd", "")).strip()
                if not command:
                    return "WORKSPACE_ERROR: Empty cmd"
                rc, stdout, stderr = self._run_shell(command, proj)
                out = (stdout + "\n" + stderr).strip()[-1800:]
                self.last_test_ok, self.last_report = (rc == 0), f"[{self.exec_mode_label}] exit={rc}\n{out}"
                return f"CMD `{command}` -> {self.last_report}"
            return f"WORKSPACE_ERROR: Unknown op '{op}'"
        except Exception as exc:
            return f"WORKSPACE_ERROR: {type(exc).__name__}: {exc}"
