import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from claude_chat_search.antigravity_parser import (
    iter_antigravity_files,
    parse_antigravity_file,
)
from claude_chat_search.chunker import create_chunks


CONV_ID = "f2c2bc15-68d9-439e-9f66-203798afb73b"
CHILD_ID = "98cfba95-6bcb-4814-a5b6-26bc66609de8"


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def pb(*fields) -> bytes:
    """Encode (number, value) pairs; ints are varints, str/bytes length-delimited."""
    out = bytearray()
    for number, value in fields:
        if isinstance(value, int):
            out += _varint(number << 3) + _varint(value)
        else:
            data = value.encode() if isinstance(value, str) else value
            out += _varint(number << 3 | 2) + _varint(len(data)) + data
    return bytes(out)


def header(seconds: int) -> tuple:
    return (5, pb((1, pb((1, seconds), (2, 635_000_000))), (12, "trajectory")))


def user_step(text: str, seconds: int) -> bytes:
    return pb((1, 14), header(seconds), (19, pb((2, text), (3, pb((1, text))))))


def model_step(seconds: int, *, reply: str = "", thinking: str = "", tool_args: str = "") -> bytes:
    turn = []
    if reply:
        turn.append((1, reply))
    if thinking:
        turn.append((3, thinking))
    if tool_args:
        turn.append((7, pb((1, "call_1"), (2, "read_file"), (3, tool_args))))
    if reply:
        turn.append((8, reply))
    return pb((1, 15), header(seconds), (20, pb(*turn)))


def tool_result_step(output: str, seconds: int) -> bytes:
    return pb((1, 132), header(seconds), (20, pb((1, output))))


def write_conversation(root: Path, conv_id: str, steps: list[tuple[int, bytes]]) -> Path:
    path = root / "conversations" / f"{conv_id}.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, "
        "step_payload blob)"
    )
    for idx, (step_type, payload) in enumerate(steps):
        conn.execute("INSERT INTO steps VALUES (?, ?, ?)", (idx, step_type, payload))
    conn.commit()
    conn.close()
    return path


def write_summaries(root: Path, rows: list[tuple[str, str, list[str], str]]) -> None:
    conn = sqlite3.connect(root / "conversation_summaries.db")
    conn.execute(
        "CREATE TABLE conversation_summaries (conversation_id text PRIMARY KEY, title text, "
        "workspace_uris text, parent_conversation_id text)"
    )
    for cid, title, workspaces, parent in rows:
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?)",
            (cid, title, json.dumps(workspaces), parent),
        )
    conn.commit()
    conn.close()


class AntigravityParserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        patcher = patch(
            "claude_chat_search.parser.load_excluded_projects",
            return_value={"/private/heam"},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_indexes_only_visible_conversation(self):
        write_conversation(self.root, CONV_ID, [
            (14, user_step("Why does the build fail?", 1_795_954_541)),
            (15, model_step(1_795_954_545, thinking="PRIVATE_THINKING",
                            tool_args='{"Path":"SECRET_TOOL_ARGS"}')),
            (132, tool_result_step("SECRET_TOOL_OUTPUT", 1_795_954_546)),
            (15, model_step(1_795_954_550, reply="The cache is stale.",
                            thinking="MORE_THINKING")),
        ])
        write_summaries(self.root, [
            (CONV_ID, "Build failure", ["file:///Users/me/src/app"], ""),
        ])

        [info] = iter_antigravity_files(self.root)
        session = parse_antigravity_file(info["path"], info)

        self.assertEqual(info["session_id"], f"antigravity:{CONV_ID}")
        self.assertEqual(session["cwd"], "/Users/me/src/app")
        self.assertEqual(session["slug"], "Build failure")
        self.assertEqual(session["agent_record_count"], 2)
        self.assertEqual(
            [(m["type"], m["message"]["content"]) for m in session["messages"]],
            [("user", "Why does the build fail?"), ("assistant", "The cache is stale.")],
        )
        self.assertEqual(session["first_message_at"], "2026-11-29T12:15:41.635Z")

        indexed = "\n".join(c["combined_text"] for c in create_chunks(session))
        for hidden in ("PRIVATE_THINKING", "MORE_THINKING", "SECRET_TOOL_ARGS",
                       "SECRET_TOOL_OUTPUT"):
            self.assertNotIn(hidden, indexed)

    def test_skips_subagents_and_excluded_workspaces(self):
        write_conversation(self.root, CONV_ID, [(14, user_step("hi", 1))])
        write_conversation(self.root, CHILD_ID, [(14, user_step("sub", 1))])
        write_conversation(self.root, "0fffb707-9d87-4c49-bb18-aa51bb32b0e2",
                           [(14, user_step("private", 1))])
        write_summaries(self.root, [
            (CONV_ID, "", ["file:///Users/me/src/app"], ""),
            (CHILD_ID, "", ["file:///Users/me/src/app"], CONV_ID),
            ("0fffb707-9d87-4c49-bb18-aa51bb32b0e2", "", ["file:///private/heam/x"], ""),
        ])

        ids = [f["native_session_id"] for f in iter_antigravity_files(self.root)]
        self.assertEqual(ids, [CONV_ID])
        with_children = iter_antigravity_files(self.root, include_subagents=True)
        self.assertEqual(len(with_children), 2)

    def test_conversation_touching_an_excluded_path_yields_nothing(self):
        write_conversation(self.root, CONV_ID, [
            (14, user_step("Help with my letter", 1)),
            (15, model_step(2, tool_args='{"Path":"/private/heam/letter.md"}')),
            (15, model_step(3, reply="Here is a draft quoting the letter.")),
        ])
        write_summaries(self.root, [(CONV_ID, "", ["file:///Users/me/src/app"], "")])

        [info] = iter_antigravity_files(self.root)
        session = parse_antigravity_file(info["path"], info)
        self.assertTrue(session["excluded"])
        self.assertEqual(session["messages"], [])

    def test_naming_the_excluded_directory_itself_is_not_access(self):
        write_conversation(self.root, CONV_ID, [
            (14, user_step("Everything under /private/heam (and below) is private.", 1)),
            (15, model_step(2, reply="Understood.")),
        ])
        write_summaries(self.root, [(CONV_ID, "", ["file:///Users/me/src/app"], "")])

        [info] = iter_antigravity_files(self.root)
        session = parse_antigravity_file(info["path"], info)
        self.assertFalse(session["excluded"])
        self.assertEqual(session["message_count"], 2)

    def test_fingerprint_follows_the_wal_file(self):
        path = write_conversation(self.root, CONV_ID, [(14, user_step("hi", 1))])
        write_summaries(self.root, [(CONV_ID, "", [], "")])
        [before] = iter_antigravity_files(self.root)
        path.with_name(path.name + "-wal").write_bytes(b"x" * 100)
        [after] = iter_antigravity_files(self.root)
        self.assertEqual(after["size"], before["size"] + 100)


class AntigravityIndexTests(unittest.TestCase):
    def setUp(self):
        from claude_chat_search import db, parser

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "agy"
        self.root.mkdir()
        index_path = Path(self.tmp.name) / "index.db"
        for p in (
            patch.object(db, "DB_PATH", index_path),
            patch.object(db, "DB_DIR", index_path.parent),
            patch.object(parser, "GIT_REMOTE_CACHE_PATH", index_path.parent / "git-remotes.json"),
            patch.object(parser, "_git_remote_cache", None),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.conn = db.get_connection()
        db.init_db(self.conn)
        self.excluded = {"/private/heam"}
        for target in ("claude_chat_search.parser.load_excluded_projects",
                       "claude_chat_search.cli.load_excluded_projects"):
            patcher = patch(target, side_effect=lambda: set(self.excluded))
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch(
            "claude_chat_search.sources.iter_antigravity_files",
            side_effect=lambda: iter_antigravity_files(self.root),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_index_is_incremental_and_purges_newly_private_conversations(self):
        from claude_chat_search import db
        from claude_chat_search.cli import _run_index

        steps = [
            (14, user_step("Plan the release", 1)),
            (15, model_step(2, reply="Ship on Monday.")),
        ]
        write_conversation(self.root, CONV_ID, steps)
        write_summaries(self.root, [(CONV_ID, "Release", ["file:///Users/me/src/app"], "")])

        self.assertEqual(_run_index(self.conn, source="antigravity"), 1)
        self.assertEqual(_run_index(self.conn, source="antigravity"), 0)
        row = db.get_session(self.conn, f"antigravity:{CONV_ID}")
        self.assertEqual(row["source"], "antigravity")
        self.assertEqual(row["native_session_id"], CONV_ID)

        (self.root / "conversations" / f"{CONV_ID}.db").unlink()
        write_conversation(self.root, CONV_ID, steps + [
            (15, model_step(3, tool_args='{"Path":"/private/heam/notes.md"}')),
        ])
        _run_index(self.conn, source="antigravity")
        self.assertIsNone(db.get_session(self.conn, f"antigravity:{CONV_ID}"))


if __name__ == "__main__":
    unittest.main()
