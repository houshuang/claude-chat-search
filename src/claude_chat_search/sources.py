"""Conversation-source dispatch for Claude Code, Codex and Antigravity."""

from __future__ import annotations

from .antigravity_parser import iter_antigravity_files, parse_antigravity_file
from .codex_parser import iter_codex_jsonl_files, parse_codex_jsonl_file
from .parser import extract_session_metadata, iter_jsonl_files, parse_jsonl_file


SOURCE_NAMES = ("all", "claude", "codex", "antigravity")


def iter_conversation_files(source: str = "all") -> list[dict]:
    if source not in SOURCE_NAMES:
        raise ValueError(f"Unknown conversation source: {source}")
    files = []
    if source in {"all", "claude"}:
        files.extend(iter_jsonl_files())
    if source in {"all", "codex"}:
        files.extend(iter_codex_jsonl_files())
    if source in {"all", "antigravity"}:
        files.extend(iter_antigravity_files())
    return files


def parse_conversation_file(file_info: dict) -> dict:
    if file_info.get("source") == "codex":
        return parse_codex_jsonl_file(file_info["path"], file_info)
    if file_info.get("source") == "antigravity":
        return parse_antigravity_file(file_info["path"], file_info)
    return parse_jsonl_file(file_info["path"])


def extract_conversation_metadata(session_data: dict) -> dict:
    if session_data.get("source") in {"codex", "antigravity"}:
        return {
            "files_touched": "[]",
            "tools_used": "[]",
            "commands_run": "[]",
        }
    return extract_session_metadata(session_data["messages"])
