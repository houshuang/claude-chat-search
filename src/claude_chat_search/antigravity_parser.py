"""Parse Antigravity CLI (`agy`) conversations into the chat-search message model.

Antigravity stores each conversation as its own SQLite file,
``~/.gemini/antigravity-cli/conversations/<uuid>.db``, whose ``steps`` table
holds one protobuf ``step_payload`` per step.  The protobuf schema is not
published; every assumption about it lives in this module and is covered by
fixtures:

* step type 14 is user input; the typed text is field 19.2 (19.3.1 repeats it);
* step type 15 is a model turn; field 20.1 is the visible reply, 20.3 the
  thinking summary and 20.7 the tool calls;
* field 5.1 of every step is a ``google.protobuf.Timestamp`` (seconds, nanos).

Only 19.2 and 20.1 are read.  Thinking, tool calls, tool results (type 132)
and subagent bookkeeping (type 101) are never decoded.

Titles, workspaces and parent links come from
``conversation_summaries.db`` next to the conversations directory.
Subagent conversations (a non-empty ``parent_conversation_id``) are skipped,
as Codex subagent rollouts are.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse


ANTIGRAVITY_ROOT = Path.home() / ".gemini" / "antigravity-cli"

STEP_USER_INPUT = 14
STEP_MODEL_TURN = 15


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[i]
        i += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, i


def _fields(buf: bytes) -> list[tuple[int, int | bytes]]:
    """Decode one protobuf message level into (field number, value) pairs."""
    out = []
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        elif wire == 2:
            length, i = _varint(buf, i)
            value, i = buf[i:i + length], i + length
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        out.append((number, value))
    return out


def _first(buf: bytes, *path: int) -> bytes | int | None:
    """Return the first value at a nested field path, or None."""
    value: bytes | int = buf
    for number in path:
        if not isinstance(value, bytes):
            return None
        value = next((v for n, v in _fields(value) if n == number), None)
        if value is None:
            return None
    return value


def _text(buf: bytes, *path: int) -> str:
    value = _first(buf, *path)
    if not isinstance(value, bytes):
        return ""
    return value.decode("utf-8", errors="replace").strip()


def _timestamp(payload: bytes) -> str | None:
    stamp = _first(payload, 5, 1)
    if not isinstance(stamp, bytes):
        return None
    seconds = _first(stamp, 1)
    nanos = _first(stamp, 2) or 0
    if not isinstance(seconds, int):
        return None
    dt = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(nanos) // 1_000_000:03d}Z"


def _connect_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def _workspace_paths(raw: str | None) -> list[str]:
    try:
        uris = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return []
    paths = []
    for uri in uris if isinstance(uris, list) else []:
        if isinstance(uri, str) and uri.startswith("file://"):
            paths.append(unquote(urlparse(uri).path).rstrip("/") or "/")
    return paths


def _load_summaries(root: Path) -> dict[str, dict]:
    path = root / "conversation_summaries.db"
    if not path.exists():
        return {}
    try:
        conn = _connect_ro(path)
        try:
            rows = conn.execute(
                "SELECT conversation_id, title, workspace_uris, parent_conversation_id "
                "FROM conversation_summaries"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return {
        cid: {
            "title": title or None,
            "workspaces": _workspace_paths(workspaces),
            "parent": parent or None,
        }
        for cid, title, workspaces, parent in rows
    }


def _fingerprint(path: Path) -> tuple[float, int]:
    """Main file plus WAL: live writes land in ``<id>.db-wal`` first."""
    mtime, size = 0.0, 0
    for candidate in (path, path.with_name(path.name + "-wal")):
        try:
            stat = candidate.stat()
        except OSError:
            continue
        mtime = max(mtime, stat.st_mtime)
        size += stat.st_size
    return mtime, size


def _mentions_excluded_path(path: Path, excluded: set[str]) -> bool:
    """True if any raw step mentions a path inside an excluded directory.

    A conversation started elsewhere can still read private files; the
    working-directory rule alone would index the replies that quote them.
    Only paths below the directory count: instruction files name the
    excluded directories themselves without touching them.
    """
    if not excluded:
        return False
    conn = _connect_ro(path)
    try:
        for ex in excluded:
            needle = (ex.rstrip("/") + "/").encode()
            hit = conn.execute(
                "SELECT 1 FROM steps WHERE instr(step_payload, ?) > 0 LIMIT 1",
                (needle,),
            ).fetchone()
            if hit:
                return True
    finally:
        conn.close()
    return False


def iter_antigravity_files(
    root: Path | None = None,
    *,
    include_subagents: bool = False,
) -> list[dict]:
    """Discover Antigravity conversation databases."""
    from .parser import is_excluded_project, load_excluded_projects

    root = Path(root or ANTIGRAVITY_ROOT)
    conversations = root / "conversations"
    if not conversations.is_dir():
        return []
    summaries = _load_summaries(root)
    excluded = load_excluded_projects()
    files = []

    for path in sorted(conversations.glob("*.db")):
        native_id = path.stem
        summary = summaries.get(native_id, {})
        kind = "subagent" if summary.get("parent") else "user"
        if kind == "subagent" and not include_subagents:
            continue
        workspaces = summary.get("workspaces") or []
        if any(is_excluded_project(ws, excluded) for ws in workspaces):
            continue
        mtime, size = _fingerprint(path)
        files.append({
            "path": path,
            "project_path": workspaces[0] if workspaces else "",
            "session_id": f"antigravity:{native_id}",
            "native_session_id": native_id,
            "source": "antigravity",
            "thread_kind": kind,
            "mtime": mtime,
            "size": size,
            "title": summary.get("title"),
            "parent_native_id": summary.get("parent"),
        })
    return files


def _normalized_message(role: str, text: str, timestamp: str | None) -> dict:
    return {"type": role, "timestamp": timestamp, "message": {"content": text}}


def parse_antigravity_file(filepath: Path, file_info: dict | None = None) -> dict:
    """Parse only visible user and model text from one conversation database."""
    from .parser import load_excluded_projects

    filepath = Path(filepath)
    file_info = file_info or {
        "path": filepath,
        "session_id": f"antigravity:{filepath.stem}",
        "native_session_id": filepath.stem,
        "source": "antigravity",
        "thread_kind": "user",
        "project_path": "",
    }
    messages: list[dict] = []
    model_turns = 0
    excluded = _mentions_excluded_path(filepath, load_excluded_projects())

    if not excluded:
        conn = _connect_ro(filepath)
        try:
            rows = conn.execute(
                "SELECT step_type, step_payload FROM steps "
                "WHERE step_type IN (?, ?) ORDER BY idx",
                (STEP_USER_INPUT, STEP_MODEL_TURN),
            ).fetchall()
        finally:
            conn.close()
        for step_type, payload in rows:
            if not payload:
                continue
            if step_type == STEP_USER_INPUT:
                role = "user"
                text = _text(payload, 19, 2) or _text(payload, 19, 3, 1)
            else:
                model_turns += 1
                role = "assistant"
                text = _text(payload, 20, 1)
            if text:
                messages.append(_normalized_message(role, text, _timestamp(payload)))

    timestamps = [m["timestamp"] for m in messages if m.get("timestamp")]
    return {
        "session_id": file_info["session_id"],
        "native_session_id": file_info["native_session_id"],
        "source": "antigravity",
        "thread_kind": file_info.get("thread_kind", "user"),
        "slug": file_info.get("title"),
        "git_branch": None,
        "cwd": file_info.get("project_path") or "",
        "messages": messages,
        "first_message_at": min(timestamps) if timestamps else None,
        "last_message_at": max(timestamps) if timestamps else None,
        "message_count": len(messages),
        "agent_record_count": model_turns,
        "excluded": excluded,
        "files_touched": "[]",
        "tools_used": "[]",
        "commands_run": "[]",
    }
