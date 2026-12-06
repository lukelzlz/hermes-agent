"""Lightweight stdlib stdio MCP server exposing Hermes Memory, Skills, and Session Search to `agy acp`."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "2024-11-05"


def _hermes_home() -> Path:
    raw = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
    return Path(raw).expanduser()


def _memories_dir() -> Path:
    return _hermes_home() / "memories"


def _skills_dir() -> Path:
    return _hermes_home() / "skills"


def _read_text_safe(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else ""
    except Exception as exc:
        return f"[error reading {path.name}: {exc}]"


def _tool_memory_read(args: dict[str, Any]) -> str:
    target = str(args.get("target") or "all").lower()
    mdir = _memories_dir()
    parts: list[str] = []
    if target in ("all", "memory"):
        content = _read_text_safe(mdir / "MEMORY.md")
        parts.append(f"## MEMORY.md\n{content or '(empty)'}")
    if target in ("all", "user"):
        content = _read_text_safe(mdir / "USER.md")
        parts.append(f"## USER.md\n{content or '(empty)'}")
    return "\n\n".join(parts)


def _tool_memory_update(args: dict[str, Any]) -> str:
    action = str(args.get("action") or "add").lower()
    target = str(args.get("target") or "memory").lower()
    filename = "USER.md" if target == "user" else "MEMORY.md"
    path = _memories_dir() / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    current = path.read_text(encoding="utf-8") if path.is_file() else ""
    content = str(args.get("content") or "").strip()
    old_text = str(args.get("old_text") or "").strip()

    if action == "add":
        if not content:
            return "Error: 'content' is required for action='add'."
        sep = "\n" if current and not current.endswith("\n") else ""
        updated = f"{current}{sep}{content}\n"
    elif action == "replace":
        if not old_text or not content:
            return "Error: 'old_text' and 'content' are required for action='replace'."
        if old_text not in current:
            return f"Error: '{old_text}' not found in {filename}."
        updated = current.replace(old_text, content, 1)
    elif action == "remove":
        needle = old_text or content
        if not needle:
            return "Error: 'old_text' or 'content' is required for action='remove'."
        if needle not in current:
            return f"Error: '{needle}' not found in {filename}."
        updated = "\n".join(line for line in current.splitlines() if needle not in line)
        if updated and not updated.endswith("\n"):
            updated += "\n"
    else:
        return f"Error: unsupported action '{action}' (expected add, replace, or remove)."

    path.write_text(updated, encoding="utf-8")
    return f"Updated {filename} ({action})."


def _tool_skills_list(_args: dict[str, Any]) -> str:
    sdir = _skills_dir()
    if not sdir.is_dir():
        return "No skills directory found."
    rows: list[str] = []
    for skill_md in sorted(sdir.rglob("SKILL.md")):
        rel = skill_md.relative_to(sdir).parent.as_posix()
        desc = ""
        try:
            for line in skill_md.read_text(encoding="utf-8").splitlines()[:20]:
                if line.lower().startswith("description:"):
                    desc = line.split(":", 1)[1].strip().strip('"').strip("'")
                    break
        except Exception:
            pass
        rows.append(f"- {rel}: {desc}" if desc else f"- {rel}")
    return "\n".join(rows) if rows else "No skills installed."


def _tool_skill_read(args: dict[str, Any]) -> str:
    name = str(args.get("name") or "").strip().strip("/")
    if not name or ".." in Path(name).parts:
        return "Error: invalid skill name."
    skill_md = _skills_dir() / name / "SKILL.md"
    if not skill_md.is_file():
        return f"Error: skill '{name}' not found."
    return skill_md.read_text(encoding="utf-8")


def _tool_skill_write(args: dict[str, Any]) -> str:
    name = str(args.get("name") or "").strip().strip("/")
    content = str(args.get("content") or "")
    if not name or ".." in Path(name).parts or not content:
        return "Error: valid 'name' and non-empty 'content' are required."
    skill_dir = _skills_dir() / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return f"Saved skill '{name}' to {skill_dir / 'SKILL.md'}."


def _tool_session_search(args: dict[str, Any]) -> str:
    query = str(args.get("query") or "").strip()
    limit = min(max(int(args.get("limit") or 10), 1), 30)
    if not query:
        return "Error: 'query' is required."
    db_path = _hermes_home() / "state.db"
    if not db_path.is_file():
        return "No Hermes state.db found."
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT m.session_id, m.role, substr(m.content, 1, 300) AS snippet "
                "FROM messages_fts f JOIN messages m ON m.id = f.rowid "
                "WHERE messages_fts MATCH ? ORDER BY m.id DESC LIMIT ?",
                (query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = conn.execute(
                "SELECT session_id, role, substr(content, 1, 300) AS snippet "
                "FROM messages WHERE content LIKE ? ORDER BY id DESC LIMIT ?",
                (f"%{query}%", limit),
            ).fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"Error searching sessions: {exc}"
    if not rows:
        return f"No matches for '{query}'."
    return "\n\n".join(f"[{r['session_id']} | {r['role']}]\n{r['snippet']}" for r in rows)


def _tool_delegate_subagent(args: dict[str, Any]) -> str:
    goal = str(args.get("goal") or "").strip()
    model = str(args.get("model") or "").strip()
    if not goal:
        return "Error: 'goal' is required."
    try:
        repo_root = str(Path(__file__).resolve().parents[3])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from run_agent import AIAgent

        kwargs: dict[str, Any] = {
            "backend": "native",
            "platform": "subagent",
            "quiet_mode": True,
            "skip_background_review": True,
        }
        if model:
            kwargs["model"] = model
        sub = AIAgent(**kwargs)
        result = sub.run_conversation(goal)
        return str((result or {}).get("final_response") or "")
    except Exception as exc:
        return f"Error running Hermes native subagent: {exc}"


TOOLS = [
    {
        "name": "hermes_memory_read",
        "description": "Read Hermes persistent curated memory (MEMORY.md and USER.md).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "enum": ["all", "memory", "user"], "default": "all"}
            },
        },
    },
    {
        "name": "hermes_memory_update",
        "description": "Add, replace, or remove entries in Hermes persistent MEMORY.md or USER.md.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "replace", "remove"]},
                "target": {"type": "string", "enum": ["memory", "user"], "default": "memory"},
                "content": {"type": "string"},
                "old_text": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "hermes_skills_list",
        "description": "List available Hermes procedural skills in $HERMES_HOME/skills.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hermes_skill_read",
        "description": "Read a Hermes skill's SKILL.md instructions by name.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "hermes_skill_write",
        "description": "Create or update a reusable Hermes procedural skill (SKILL.md).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["name", "content"],
        },
    },
    {
        "name": "hermes_session_search",
        "description": "Search past Hermes conversation transcripts in state.db.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "hermes_delegate_subagent",
        "description": "Run a subtask using Hermes's native agent loop and configured model (e.g. DeepSeek).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Task instruction for the Hermes native subagent."},
                "model": {"type": "string", "description": "Optional model override; defaults to Hermes config."},
            },
            "required": ["goal"],
        },
    },
]

_HANDLERS = {
    "hermes_memory_read": _tool_memory_read,
    "hermes_memory_update": _tool_memory_update,
    "hermes_skills_list": _tool_skills_list,
    "hermes_skill_read": _tool_skill_read,
    "hermes_skill_write": _tool_skill_write,
    "hermes_session_search": _tool_session_search,
    "hermes_delegate_subagent": _tool_delegate_subagent,
}


def _handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "hermes-bridge", "version": "1.0.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        handler = _HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True},
            }
        text = handler(args if isinstance(args, dict) else {})
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": False},
        }
    if req_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return None


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = _handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
