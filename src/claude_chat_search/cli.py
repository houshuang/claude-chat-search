import json
import logging
import hashlib
import os
import sys
import time as _time
from datetime import datetime, timezone
from pathlib import Path

import click

from .chunker import create_chunks, resplit_stored_chunks
from .db import (
    write_transaction,
    DB_PATH,
    _fetchall,
    backup_database,
    delete_session_data,
    embedding_mismatch,
    get_meta,
    get_connection,
    get_indexed_sessions,
    get_read_connection,
    get_session,
    get_session_ids_by_source,
    get_session_chunks,
    get_stats,
    get_subagent,
    get_subagent_count,
    get_subagents_for_session,
    get_topic_summary,
    init_db,
    insert_session,
    insert_subagent,
    integrity_check,
    prune_backups,
    set_meta,
    sync_session_chunks,
    update_session_fingerprint,
    update_session_git_remote,
)
from .parser import (
    EXCLUDED_PROJECTS_PATH,
    PROJECTS_DIR,
    detect_git_remote,
    find_project_dir,
    is_excluded_project,
    iter_subagent_files,
    load_excluded_projects,
    parse_subagent_conversation,
    parse_subagent_metadata,
)
from .sources import (
    SOURCE_NAMES,
    extract_conversation_metadata,
    iter_conversation_files,
    parse_conversation_file,
)


@click.group()
def cli():
    """Semantic search over Claude Code, Codex and Antigravity conversations."""
    pass


@cli.command()
@click.option(
    "--destination", type=click.Path(path_type=Path), default=None,
    help="Backup file path (default: timestamped file under the index directory)",
)
@click.option(
    "--keep", type=click.IntRange(min=1), default=None,
    help="Keep only the newest N timestamped backups (index-*.db) in the backup directory",
)
def backup(destination, keep):
    """Create a consistent online backup of the conversation index."""
    # Deliberately do not call init_db here: backup must happen before any
    # pending additive schema migration.
    conn = get_connection(readonly=True)
    try:
        backup_path = _checked_backup(conn, destination)
    finally:
        conn.close()

    if keep is not None:
        for removed in prune_backups(backup_path.parent, keep):
            click.echo(f"Pruned: {removed}")


def _checked_backup(conn, destination: Path | None = None) -> Path:
    """Back up the index and verify the copy; raises ClickException if it is damaged."""
    backup_path = backup_database(conn, destination)
    problems = integrity_check(backup_path)
    if problems:
        failed = backup_path.with_name(backup_path.name + ".failed-integrity")
        backup_path.rename(failed)
        for line in problems[:20]:
            click.echo(f"integrity_check: {line}", err=True)
        raise click.ClickException(
            f"Backup failed integrity_check; kept for inspection at {failed}. "
            "No older backups were pruned."
        )

    digest = hashlib.sha256()
    with backup_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    click.echo(f"Backup: {backup_path}")
    click.echo("Integrity check: ok")
    click.echo(f"SHA-256: {digest.hexdigest()}")
    return backup_path


@cli.command()
@click.option(
    "--source", type=click.Choice(SOURCE_NAMES), default="claude", show_default=True,
    help="Conversation source to index",
)
def init(source):
    """Initialize the database and index all conversations."""
    conn = get_connection()
    init_db(conn)
    click.echo(f"Database created at {DB_PATH}")

    _run_index(conn, force=True, source=source)
    _run_embed(conn)

    stats = get_stats(conn)
    click.echo(f"\nDone: {stats['sessions']} sessions, {stats['chunks']} chunks, {stats['embedded']} embedded")
    conn.close()


@cli.command()
@click.option("--all", "index_all", is_flag=True, help="Re-index everything from scratch")
@click.option("--force", is_flag=True, help="Force re-index even if already indexed")
@click.option(
    "--source", type=click.Choice(SOURCE_NAMES), default="claude", show_default=True,
    help="Conversation source to index",
)
def index(index_all, force, source):
    """Index new or updated conversations."""
    conn = get_connection()
    init_db(conn)

    if index_all and force:
        # Most old transcripts are gone from disk, so the index is the only copy
        # of those sessions: rebuild only what can be rebuilt, keep the rest.
        on_disk = {f["session_id"] for f in iter_conversation_files(source)}
        indexed = get_session_ids_by_source(conn, source)
        rebuild = [sid for sid in indexed if sid in on_disk]
        kept = len(indexed) - len(rebuild)
        click.echo(
            f"Re-indexing {len(rebuild)} {source} sessions from their transcripts; "
            f"keeping {kept} whose transcript is no longer on disk."
        )
        for session_id in rebuild:
            with write_transaction(conn):
                delete_session_data(conn, session_id)
        from .vector_search import invalidate_cache
        invalidate_cache()

    run_stats: dict = {}
    _run_index(conn, force=force or index_all, source=source, stats=run_stats)
    _run_embed(conn)

    stats = get_stats(conn)
    click.echo(f"\nDone: {stats['sessions']} sessions, {stats['chunks']} chunks, {stats['embedded']} embedded")
    conn.close()

    # Every changed, non-empty conversation yielding nothing means the
    # undocumented format moved again; fail so the scheduled job surfaces it.
    for src, label in DRIFT_CHECKED_SOURCES.items():
        parsed = run_stats.get(f"{src}_parsed_nonempty", 0)
        if parsed and run_stats.get(f"{src}_zero_yield", 0) == parsed:
            raise click.ClickException(
                f"All {parsed} changed {label} with agent activity yielded 0 messages; "
                "the format has probably changed"
            )


def _parse_date(value: str) -> str:
    """Parse a date string into ISO format for comparison.

    Accepts: YYYY-MM-DD, "3d" (3 days ago), "2w" (2 weeks ago), "1m" (1 month ago).
    """
    value = value.strip()
    if len(value) >= 2 and value[-1] in "dwm" and value[:-1].isdigit():
        n = int(value[:-1])
        now = datetime.now(timezone.utc)
        if value[-1] == "d":
            from datetime import timedelta
            dt = now - timedelta(days=n)
        elif value[-1] == "w":
            from datetime import timedelta
            dt = now - timedelta(weeks=n)
        elif value[-1] == "m":
            from datetime import timedelta
            dt = now - timedelta(days=n * 30)
        return dt.isoformat()
    # Assume ISO date
    if len(value) == 10:
        return value + "T00:00:00+00:00"
    return value


DAEMON_TIMEOUT = 30
DAEMON_TIMEOUT_SLOW = 120
KEYWORD_ONLY_NOTE = (
    "Note: semantic search is still loading, so these are keyword-only results. "
    "Search again in a few seconds for the full ranking."
)


def _ask_search_server(conn, op: str, args: dict, slow: bool) -> dict | None:
    """The search server's reply, or None when the search must be keyword-only.

    The model is never loaded in this process: a one-off load takes most of
    a minute and about 2 GB.
    """
    if embedding_mismatch(conn) is not None:
        # The stored vectors cannot be searched; _warn_if_semantic_limited says so.
        return None
    from .search_service import ask

    reply = ask(op, args, timeout=DAEMON_TIMEOUT_SLOW if slow else DAEMON_TIMEOUT)
    if reply is None:
        click.echo(KEYWORD_ONLY_NOTE, err=True)
    return reply


def _hybrid_search(conn, query: str, limit: int, rerank: bool = False,
                   expand: bool = False, **filters) -> tuple[list[dict], bool]:
    """Hybrid search through the search server, or keyword-only without it.

    Returns (results, whether the server served them).
    """
    reply = _ask_search_server(conn, "search", {
        "query": query, "limit": limit, "rerank": rerank, "expand": expand,
        **filters,
    }, slow=rerank or expand)
    if reply is not None:
        return reply["results"], True

    from .search import hybrid_search
    return hybrid_search(conn, query, limit=limit, do_rerank=rerank,
                         expand=expand, semantic=False, **filters), False


def _log_search(query: str, mode: str, results: list[dict], latency_ms: float,
                 filters: dict | None = None, daemon: bool = False):
    """Append a JSON line to the search log with result details."""
    try:
        if is_excluded_project(os.getcwd()):
            return
    except OSError:
        pass
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "mode": mode,
        "results": len(results),
        "ms": round(latency_ms, 1),
        "hits": [
            {
                "session": r["session_id"][:12],
                "score": round(r["score"], 4),
                "project": (r.get("project_path") or "").rsplit("/", 1)[-1],
                "turn": r.get("turn_number", 0),
            }
            for r in results
        ],
    }
    if filters:
        entry["filters"] = filters
    if daemon:
        entry["daemon"] = True
    elif mode == "hybrid":
        entry["keyword_only"] = True
    try:
        with open(DB_PATH.parent / "search.log", "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


@cli.command()
@click.argument("query")
@click.option("--limit", "-n", default=10, help="Number of results")
@click.option("--project", "-p", default=None, help="Filter by project path substring")
@click.option("--branch", "-b", default=None, help="Filter by git branch name substring")
@click.option("--since", default=None, help="Only results after date (YYYY-MM-DD, 3d, 2w, 1m)")
@click.option("--before", default=None, help="Only results before date (YYYY-MM-DD, 3d, 2w, 1m)")
@click.option("--grep", "grep_mode", is_flag=True, help="Exact substring search (no semantic/FTS5)")
@click.option("--file", "file_mode", is_flag=True, help="Search by file path in session metadata")
@click.option("--rerank", "do_rerank", is_flag=True, help="Re-score with cross-encoder (slower, more accurate)")
@click.option("--expand", "do_expand", is_flag=True, help="LLM query expansion for better recall (~3-5s extra)")
@click.option(
    "--source", type=click.Choice(SOURCE_NAMES), default="all", show_default=True,
    help="Limit results to one conversation source",
)
def search(
    query, limit, project, branch, since, before, grep_mode, file_mode,
    do_rerank, do_expand, source,
):
    """Search past conversations."""
    from .search import file_search, grep_search

    conn = _read_connection()

    since_iso = _parse_date(since) if since else None
    before_iso = _parse_date(before) if before else None
    source_filter = None if source == "all" else source

    mode = "file" if file_mode else "grep" if grep_mode else "hybrid"
    served_by_daemon = False
    _warn_if_index_lagging()
    t0 = _time.monotonic()

    if file_mode:
        results = file_search(conn, query, limit=limit, project=project,
                              branch=branch, since=since_iso, before=before_iso,
                              source=source_filter)
    elif grep_mode:
        results = grep_search(conn, query, limit=limit, project=project,
                              branch=branch, since=since_iso, before=before_iso,
                              source=source_filter)
    else:
        results, served_by_daemon = _hybrid_search(
            conn, query, limit=limit, project=project, branch=branch,
            since=since_iso, before=before_iso, rerank=do_rerank,
            expand=do_expand, source=source_filter,
        )
        _warn_if_semantic_limited(conn)

    filters = {}
    if project:
        filters["project"] = project
    if branch:
        filters["branch"] = branch
    if since:
        filters["since"] = since
    if before:
        filters["before"] = before
    if source != "all":
        filters["source"] = source
    _log_search(query, mode, results, (_time.monotonic() - t0) * 1000,
                filters or None, daemon=served_by_daemon)

    if not results:
        click.echo("No results found.")
        conn.close()
        return

    for i, r in enumerate(results, 1):
        click.echo(f"\n{'='*70}")

        # Header line with score and session
        native_id = r.get("native_session_id") or r["session_id"]
        result_source = r.get("source", "claude")
        click.echo(
            f"#{i}  score={r['score']:.4f}  source={result_source}  "
            f"session={native_id[:12]}..."
        )

        # Metadata
        meta_parts = []
        if r["project_path"]:
            meta_parts.append(f"project: {r['project_path']}")
        if r["slug"]:
            meta_parts.append(f"slug: {r['slug']}")
        if r["git_branch"]:
            meta_parts.append(f"branch: {r['git_branch']}")
        for m in meta_parts:
            click.echo(f"    {m}")

        # Topic summary
        summary = get_topic_summary(conn, r["session_id"])
        if summary:
            click.echo(f"    summary: {summary}")

        # Time and depth
        depth_parts = []
        if r["timestamp"]:
            depth_parts.append(f"time: {_format_time(r['timestamp'])}")
        if r.get("message_count"):
            depth_parts.append(f"{r['message_count']} messages")
        duration = _format_duration(r.get("first_message_at"), r.get("last_message_at"))
        if duration:
            depth_parts.append(duration)
        if depth_parts:
            click.echo(f"    {' · '.join(depth_parts)}")

        # Matching turn content
        click.echo(f"\n  [Turn {r['turn_number']}]")
        user = _truncate(r["user_content"], 300)
        assistant = _truncate(r["assistant_content"], 500)
        if user:
            click.echo(f"  User: {user}")
        if assistant:
            click.echo(f"  Assistant: {assistant}")

    conn.close()


@cli.command()
@click.argument("session_id")
@click.option("--turn", "-t", default=None, type=int, help="Highlight a specific turn number")
@click.option("--context", "-C", default=None, type=int, help="Show N turns around --turn (requires --turn)")
@click.option("--with-subagents", is_flag=True, help="Include subagent summaries")
def show(session_id, turn, context, with_subagents):
    """Show details of a specific session."""
    conn = _read_connection()

    session = _resolve_session(conn, session_id)
    if session is None:
        conn.close()
        return

    click.echo(f"Session: {session.get('native_session_id') or session['session_id']}")
    click.echo(f"Source: {session.get('source', 'claude')}")
    click.echo(f"Project: {session['project_path']}")
    if session["slug"]:
        click.echo(f"Slug: {session['slug']}")
    if session["git_branch"]:
        click.echo(f"Branch: {session['git_branch']}")
    click.echo(f"Messages: {session['message_count']}")
    subagent_count = get_subagent_count(conn, session["session_id"])
    if subagent_count > 0:
        click.echo(f"Subagents: {subagent_count}")
    duration = _format_duration(session['first_message_at'], session['last_message_at'])
    time_str = f"{_format_time(session['first_message_at'])} → {_format_time(session['last_message_at'])}"
    if duration:
        time_str += f" ({duration})"
    click.echo(f"Time: {time_str}")

    chunks = get_session_chunks(conn, session["session_id"])

    # Filter to a window around --turn if --context is set
    if turn is not None and context is not None:
        chunks = [c for c in chunks
                  if abs(c["turn_number"] - turn) <= context]
        click.echo(f"\n--- showing turns {turn - context}..{turn + context} ({len(chunks)} chunks) ---\n")
    else:
        click.echo(f"\n--- {len(chunks)} chunks ---\n")

    for chunk in chunks:
        is_highlighted = turn is not None and chunk["turn_number"] == turn
        prefix = ">>>" if is_highlighted else "   "

        if is_highlighted:
            click.echo(f"{prefix} [Turn {chunk['turn_number']}]  {chunk['timestamp']}  ◀ MATCH")
        else:
            click.echo(f"{prefix} [Turn {chunk['turn_number']}]  {chunk['timestamp']}")

        max_user = 300 if is_highlighted else 150
        max_asst = 600 if is_highlighted else 250
        click.echo(f"{prefix}   User: {_truncate(chunk['user_content'], max_user)}")
        click.echo(f"{prefix}   Assistant: {_truncate(chunk['assistant_content'], max_asst)}")
        click.echo()

    if with_subagents and subagent_count > 0:
        subs = get_subagents_for_session(conn, session["session_id"])
        click.echo(f"\n--- Subagents ({len(subs)}) ---\n")
        for i, sub in enumerate(subs, 1):
            agent_type = sub["agent_type"] or "unknown"
            desc = sub["description"] or ""
            prompt_preview = _truncate(sub["first_prompt"] or "", 150)
            label = f"[{i}] agent-{sub['agent_id'][:8]} ({agent_type})"
            if desc:
                label += f" — {desc}"
            click.echo(label)
            if prompt_preview:
                click.echo(f"    Prompt: {prompt_preview}")
            click.echo(f"    {sub['message_count']} messages, {_format_size(sub['file_size'])}")
            click.echo()

    conn.close()


@cli.command()
@click.argument("session_id")
def subagents(session_id):
    """List all subagent conversations for a session."""
    conn = get_connection()
    init_db(conn)

    session = _resolve_session(conn, session_id)
    if session is None:
        conn.close()
        return

    subs = get_subagents_for_session(conn, session["session_id"])

    # Fall back to filesystem scan if DB has no records
    if not subs:
        project_dir = find_project_dir(session["project_path"])
        if project_dir:
            now = datetime.now(timezone.utc).isoformat()
            for sf in iter_subagent_files(session["session_id"], project_dir):
                meta = parse_subagent_metadata(sf["jsonl_path"], sf.get("meta_path"))
                sub_data = {
                    "agent_id": sf["agent_id"],
                    "parent_session_id": session["session_id"],
                    "file_size": sf["file_size"],
                    "jsonl_path": sf["jsonl_path"],
                    "indexed_at": now,
                    **meta,
                }
                insert_subagent(conn, sub_data)
                subs.append(sub_data)

    click.echo(f"Session: {session['session_id']}")
    if session["slug"]:
        click.echo(f"Slug: {session['slug']}")
    click.echo(f"Subagents: {len(subs)}")

    if not subs:
        click.echo("\nNo subagents found for this session.")
        conn.close()
        return

    click.echo(f"\n{'#':>3}  {'Agent ID':<12} {'Type':<20} {'Msgs':>5}  {'Size':>7}  First prompt")
    click.echo("-" * 90)
    for i, sub in enumerate(subs, 1):
        agent_id_short = sub["agent_id"][:8]
        agent_type = (sub.get("agent_type") or "unknown")[:20]
        msgs = sub.get("message_count", 0)
        size = _format_size(sub.get("file_size", 0))
        prompt = _truncate(sub.get("first_prompt") or "", 60)
        click.echo(f"{i:>3}  {agent_id_short:<12} {agent_type:<20} {msgs:>5}  {size:>7}  {prompt}")

    conn.close()


@cli.command()
@click.argument("session_id")
@click.argument("agent_id")
@click.option("--raw", is_flag=True, help="Show full text without truncation")
def subagent(session_id, agent_id, raw):
    """Show the full conversation of a specific subagent."""
    conn = get_connection()
    init_db(conn)

    session = _resolve_session(conn, session_id)
    if session is None:
        conn.close()
        return

    # Find subagent by partial ID match
    sub = get_subagent(conn, agent_id, session["session_id"])

    # Fall back to filesystem if not in DB
    jsonl_path = None
    resolved_agent_id = None
    if sub:
        jsonl_path = sub["jsonl_path"]
        resolved_agent_id = sub["agent_id"]
    else:
        project_dir = find_project_dir(session["project_path"])
        if project_dir:
            for sf in iter_subagent_files(session["session_id"], project_dir):
                if sf["agent_id"].startswith(agent_id):
                    jsonl_path = sf["jsonl_path"]
                    resolved_agent_id = sf["agent_id"]
                    break

    if not jsonl_path:
        click.echo(f"Subagent matching '{agent_id}' not found in session {session['session_id'][:12]}.")
        conn.close()
        return

    # Parse and display the conversation
    agent_type = sub["agent_type"] if sub else "unknown"
    turns = parse_subagent_conversation(jsonl_path)

    click.echo(f"Subagent: {resolved_agent_id} ({agent_type})")
    click.echo(f"Parent: {session['session_id'][:12]}... ({session.get('slug', '')})")
    click.echo(f"Turns: {len(turns)}")
    click.echo()

    max_user = 0 if raw else 500
    max_asst = 0 if raw else 800

    for t in turns:
        click.echo(f"    [Turn {t['turn_number']}]  {t.get('timestamp', '')}")
        user = t["user_content"]
        asst = t["assistant_content"]
        if max_user:
            user = _truncate(user, max_user)
        if max_asst:
            asst = _truncate(asst, max_asst)
        if user:
            click.echo(f"      User: {user}")
        if asst:
            click.echo(f"      Assistant: {asst}")
        if t.get("tools"):
            click.echo(f"      {t['tools']}")
        click.echo()

    conn.close()


def _warn_if_semantic_limited(conn) -> None:
    mismatch = embedding_mismatch(conn)
    if mismatch:
        click.echo(f"Warning: {mismatch}.", err=True)
    elif get_meta(conn, "migration_state"):
        stats = get_stats(conn)
        click.echo(
            f"Note: embedding migration in progress ({stats['embedded']}/{stats['chunks']} "
            "chunks embedded); semantic results are incomplete.", err=True,
        )


INDEX_LAG_WARN_SECONDS = 900


def index_lag_warning(now: float | None = None) -> str | None:
    """Describe a stalled indexer when conversations are waiting in its queue."""
    from .daemon import HEARTBEAT_FILE, QUEUE_PATH

    try:
        pending = {line.strip() for line in QUEUE_PATH.read_text().splitlines() if line.strip()}
    except OSError:
        return None
    if not pending:
        return None
    try:
        processed_at = float(json.loads(HEARTBEAT_FILE.read_text())["queue_processed_at"])
    except (OSError, ValueError, KeyError, TypeError):
        processed_at = None
    now = _time.time() if now is None else now
    if processed_at is not None and now - processed_at < INDEX_LAG_WARN_SECONDS:
        return None
    since = (
        f"since {datetime.fromtimestamp(processed_at).strftime('%Y-%m-%d %H:%M')}"
        if processed_at is not None else "recently"
    )
    return (
        f"the indexer has not processed new conversations {since} "
        f"({len(pending)} waiting), so recent sessions may be missing. "
        "Search their transcripts directly: grep -l 'TEXT' ~/.claude/projects/*/*.jsonl"
    )


def _warn_if_index_lagging() -> None:
    warning = index_lag_warning()
    if warning:
        click.echo(f"Warning: {warning}", err=True)


def _read_connection():
    try:
        return get_read_connection()
    except FileNotFoundError as error:
        raise click.ClickException(str(error))


def _resolve_session(conn, session_id: str) -> dict | None:
    """Resolve a session by exact or partial ID match. Prints errors on failure."""
    session = get_session(conn, session_id)
    if session is None:
        session = next(iter(_fetchall(
            conn,
            "SELECT * FROM sessions WHERE native_session_id = ?",
            (session_id,),
        )), None)
    if session is None:
        rows = _fetchall(
            conn,
            """SELECT * FROM sessions
               WHERE session_id LIKE ? OR native_session_id LIKE ?""",
            (f"{session_id}%", f"{session_id}%"),
        )
        if len(rows) == 1:
            session = rows[0]
        elif len(rows) > 1:
            click.echo(f"Multiple sessions match '{session_id}':")
            for r in rows:
                click.echo(f"  {r['session_id']}  {r['project_path']}")
            return None
        else:
            click.echo(f"Session '{session_id}' not found.")
            return None
    return session


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes}B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes // 1024}KB"
    return f"{size_bytes // (1024 * 1024)}MB"


@cli.command()
@click.argument("session_id", required=False, default=None)
@click.option("--turns", "-n", default=20, help="Number of recent turns to show")
def recover(session_id, turns):
    """Recover recent context from a session (for use after compact).

    Outputs the most recent turns in a compact LLM-friendly format.
    Supports partial session ID matching.
    """
    conn = _read_connection()

    if session_id is None:
        click.echo("Usage: claude-chat-search recover SESSION_ID", err=True)
        conn.close()
        return

    # Support partial session ID matching
    session = get_session(conn, session_id)
    if session is None:
        rows = _fetchall(
            conn,
            "SELECT * FROM sessions WHERE session_id LIKE ?",
            (f"{session_id}%",),
        )
        if len(rows) == 1:
            session = rows[0]
        elif len(rows) > 1:
            click.echo(f"Multiple sessions match '{session_id}':", err=True)
            for r in rows:
                click.echo(f"  {r['session_id']}  {r['project_path']}", err=True)
            conn.close()
            return
        else:
            click.echo(f"Session '{session_id}' not found.", err=True)
            conn.close()
            return

    chunks = get_session_chunks(conn, session["session_id"])
    recent = chunks[-turns:] if len(chunks) > turns else chunks

    click.echo(f"Session: {session['session_id']}")
    click.echo(f"Project: {session['project_path']}")
    if session["slug"]:
        click.echo(f"Slug: {session['slug']}")
    duration = _format_duration(session["first_message_at"], session["last_message_at"])
    time_str = _format_time(session["first_message_at"])
    if duration:
        time_str += f" ({duration})"
    click.echo(f"Time: {time_str}")
    click.echo(f"Showing: last {len(recent)} of {len(chunks)} turns")
    click.echo("")

    for chunk in recent:
        click.echo(f"[Turn {chunk['turn_number']}]")
        if chunk["user_content"]:
            click.echo(f"U: {_truncate(chunk['user_content'], 500)}")
        if chunk["assistant_content"]:
            click.echo(f"A: {_truncate(chunk['assistant_content'], 800)}")
        click.echo("")

    conn.close()


@cli.command()
def reembed():
    """Drop all vectors and re-embed every chunk with the configured model."""
    from .db import migrate_vec_table
    from .embedder import process_embeddings
    from .models import configured_model

    conn = get_connection()
    init_db(conn)

    stats_before = get_stats(conn)
    click.echo(f"Before: {stats_before['chunks']} chunks, {stats_before['embedded']} embedded")

    spec = configured_model()
    click.echo(f"Recreating vec_chunks at {spec.dim} dimensions...")
    with write_transaction(conn):
        count = migrate_vec_table(conn)
    click.echo(f"Marked {count} chunks for re-embedding.")

    click.echo(f"Re-embedding all chunks with {spec.name}...")

    def progress(total):
        click.echo(f"  Embedded {total}/{count} chunks...", err=True)

    process_embeddings(conn, callback=progress)

    stats_after = get_stats(conn)
    click.echo(f"\nDone: {stats_after['embedded']}/{stats_after['chunks']} chunks embedded.")
    conn.close()


MIGRATION_PROGRESS_EVERY = 250


@cli.command("migrate-embeddings")
@click.option("--no-backup", is_flag=True, help="Skip the backup taken before the first change")
def migrate_embeddings(no_backup):
    """Re-chunk every session and re-embed the index with the configured model.

    Safe to interrupt and run again: it resumes where it stopped.  Keyword
    search keeps working throughout.  Until the switch to the new vector
    table, semantic search is off (the stored vectors are from the old
    model); after it, semantic search covers the chunks embedded so far.
    Sessions whose transcript is gone keep their stored text, re-split to
    the current chunk size.
    """
    from .db import get_unembedded_chunks, migrate_vec_table
    from .embedder import EmbeddingUnavailable, embed_rows, embedding_lock
    from .models import configured_model

    spec = configured_model()
    conn = get_connection()
    init_db(conn)
    state = get_meta(conn, "migration_state")
    target = get_meta(conn, "migration_model")

    if state is None:
        if embedding_mismatch(conn) is None:
            click.echo(f"The index already uses {spec.name}; nothing to migrate.")
            conn.close()
            return
        if not no_backup:
            _checked_backup(conn)
        with write_transaction(conn):
            set_meta(conn, "migration_state", "rechunk")
            set_meta(conn, "migration_model", spec.name)
            set_meta(conn, "migration_cursor", "")
        state, target = "rechunk", spec.name
    elif target != spec.name:
        raise click.ClickException(
            f"A migration to {target} is in progress but {spec.name} is configured; "
            f"set CLAUDE_CHAT_SEARCH_MODEL={target} to finish it"
        )
    click.echo(f"Migrating to {spec.name} ({spec.dim} dimensions)")

    if state == "rechunk":
        _rechunk_all_sessions(conn)
        with write_transaction(conn):
            count = migrate_vec_table(conn)
            set_meta(conn, "migration_state", "embed")
            set_meta(conn, "migration_cursor", None)
        click.echo(f"Switched to the new vector table; {count} chunks to embed.")

    started = _time.monotonic()
    done = 0
    while True:
        with embedding_lock() as acquired:
            if acquired:
                while rows := get_unembedded_chunks(conn, 256):
                    try:
                        stored, _skipped = embed_rows(conn, rows)
                    except EmbeddingUnavailable as error:
                        raise click.ClickException(
                            f"{error}; run migrate-embeddings again to resume"
                        )
                    done += stored
                    left = conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE embedded = 0"
                    ).fetchone()[0]
                    rate = done / max(_time.monotonic() - started, 1e-9)
                    click.echo(
                        f"  embedded {done}, {left} left "
                        f"({rate:.1f} chunks/s, ~{left / max(rate, 1e-9) / 60:.0f} min)",
                        err=True,
                    )
        if not conn.execute("SELECT 1 FROM chunks WHERE embedded = 0 LIMIT 1").fetchone():
            break
        # The daemon holds the embedding lock for a pass of its own.
        _time.sleep(5)

    with write_transaction(conn):
        set_meta(conn, "migration_state", None)
        set_meta(conn, "migration_model", None)
    stats = get_stats(conn)
    failed = conn.execute("SELECT COUNT(*) FROM chunks WHERE embedded = -1").fetchone()[0]
    click.echo(
        f"Done: {stats['sessions']} sessions, {stats['embedded']}/{stats['chunks']} chunks "
        f"embedded with {spec.name}" + (f"; {failed} could not be embedded" if failed else "")
    )
    conn.close()


def _rechunk_all_sessions(conn) -> None:
    """Re-chunk every session after the stored cursor, one transaction each."""
    files = {f["session_id"]: f for f in iter_conversation_files("all")}
    excluded = load_excluded_projects()
    cursor = get_meta(conn, "migration_cursor") or ""
    session_ids = [row[0] for row in conn.execute(
        "SELECT session_id FROM sessions WHERE session_id > ? ORDER BY session_id",
        (cursor,),
    )]
    now = datetime.now(timezone.utc).isoformat()
    from_transcript = from_stored = 0
    for n, sid in enumerate(session_ids, 1):
        session_data, chunks = _rechunk_from_transcript(files.get(sid), excluded, now)
        if session_data is None:
            chunks = resplit_stored_chunks(_fetchall(
                conn, "SELECT * FROM chunks WHERE session_id = ? ORDER BY id", (sid,)
            ))
            from_stored += 1
        else:
            from_transcript += 1
        with write_transaction(conn):
            if session_data is not None:
                insert_session(conn, session_data)
            sync_session_chunks(conn, sid, chunks)
            set_meta(conn, "migration_cursor", sid)
        if n % MIGRATION_PROGRESS_EVERY == 0 or n == len(session_ids):
            click.echo(f"  re-chunked {n}/{len(session_ids)} sessions", err=True)
    click.echo(
        f"Re-chunked {from_transcript} sessions from transcripts and "
        f"{from_stored} from stored text (transcript gone)", err=True,
    )


def _rechunk_from_transcript(file_info, excluded, now):
    """(session_data, chunks) parsed from the transcript, or (None, None) to keep stored text."""
    if file_info is None:
        return None, None
    try:
        session_data = parse_conversation_file(file_info)
    except Exception as error:
        click.echo(f"\nError parsing {file_info['path']}: {error}", err=True)
        return None, None
    if not session_data["messages"] or session_data.get("excluded") or is_excluded_project(
        file_info["project_path"], excluded, cwd=session_data.get("cwd")
    ):
        return None, None
    return session_data, _prepare_session(session_data, file_info, now)


@cli.command()
@click.option("--all", "summarize_all", is_flag=True, help="Summarize all sessions without summaries")
@click.option("--limit", "-n", default=50, help="Max sessions to summarize (default: 50)")
def summarize(summarize_all, limit):
    """Generate topic summaries for sessions using Gemini Flash."""
    from .summarizer import summarize_sessions

    conn = get_connection()
    init_db(conn)

    stats = get_stats(conn)
    unsummarized = stats["sessions"] - stats["summarized"]
    click.echo(f"Sessions: {stats['sessions']} total, {stats['summarized']} summarized, {unsummarized} remaining")

    if unsummarized == 0:
        click.echo("All sessions already summarized.")
        conn.close()
        return

    effective_limit = unsummarized if summarize_all else limit
    click.echo(f"Summarizing up to {effective_limit} sessions...")

    def progress(sid, summary, count):
        click.echo(f"  [{count}] {sid[:12]}... {summary[:80]}{'...' if len(summary) > 80 else ''}", err=True)

    count = summarize_sessions(conn, limit=effective_limit, callback=progress)

    stats = get_stats(conn)
    click.echo(f"\nDone: summarized {count} sessions ({stats['summarized']}/{stats['sessions']} total)")
    conn.close()


@cli.command()
@click.argument("query")
@click.option("--limit", "-n", default=10, help="Number of results")
@click.option("--project", "-p", default=None, help="Filter by project path substring")
@click.option("--branch", "-b", default=None, help="Filter by git branch name substring")
@click.option("--since", default=None, help="Only results after date (YYYY-MM-DD, 3d, 2w, 1m)")
@click.option("--before", default=None, help="Only results before date (YYYY-MM-DD, 3d, 2w, 1m)")
@click.option("--expand", "do_expand", is_flag=True, help="LLM query expansion for better recall (~3-5s extra)")
def cross(query, limit, project, branch, since, before, do_expand):
    """Search both chat history and research index."""
    from .cross_search import cross_search

    conn = _read_connection()
    _warn_if_index_lagging()

    since_iso = _parse_date(since) if since else None
    before_iso = _parse_date(before) if before else None

    t0 = _time.monotonic()
    reply = _ask_search_server(conn, "cross_chat", {
        "query": query, "limit": limit, "project": project, "branch": branch,
        "since": since_iso, "before": before_iso, "expand": do_expand,
    }, slow=do_expand)
    chat = (reply["results"], reply["embedding"]) if reply else None
    results = cross_search(conn, query, limit=limit, project=project,
                           branch=branch, since=since_iso, before=before_iso,
                           expand=do_expand, chat=chat, semantic=False)
    _warn_if_semantic_limited(conn)
    elapsed = (_time.monotonic() - t0) * 1000

    if not results:
        click.echo("No results found.")
        conn.close()
        return

    click.echo(f"Cross-search: {len(results)} results in {elapsed:.0f}ms\n")

    for i, r in enumerate(results, 1):
        click.echo(f"{'='*70}")
        source_label = f"[{r['source']}]"

        if r["source"] == "chat":
            native_id = r.get("native_session_id") or r["session_id"]
            chat_source = r.get("chat_source", "claude")
            click.echo(
                f"#{i}  [chat:{chat_source}]  score={r['score']:.4f}  "
                f"session={native_id[:12]}..."
            )

            meta_parts = []
            if r.get("project_path"):
                meta_parts.append(f"project: {r['project_path']}")
            if r.get("slug"):
                meta_parts.append(f"slug: {r['slug']}")
            if r.get("git_branch"):
                meta_parts.append(f"branch: {r['git_branch']}")
            for m in meta_parts:
                click.echo(f"    {m}")

            # Show topic summary if available
            summary = get_topic_summary(conn, r["session_id"])
            if summary:
                click.echo(f"    summary: {summary}")

            depth_parts = []
            if r.get("timestamp"):
                depth_parts.append(f"time: {_format_time(r['timestamp'])}")
            if r.get("message_count"):
                depth_parts.append(f"{r['message_count']} messages")
            duration = _format_duration(r.get("first_message_at"), r.get("last_message_at"))
            if duration:
                depth_parts.append(duration)
            if depth_parts:
                click.echo(f"    {' · '.join(depth_parts)}")

            click.echo(f"\n  [Turn {r['turn_number']}]")
            user = _truncate(r.get("user_content", ""), 300)
            assistant = _truncate(r.get("assistant_content", ""), 500)
            if user:
                click.echo(f"  User: {user}")
            if assistant:
                click.echo(f"  Assistant: {assistant}")

        elif r["source"] == "research":
            from pathlib import Path
            fname = Path(r["source_file"]).name
            sec = f" > {r['section']}" if r.get("section") else ""
            click.echo(f"#{i}  {source_label}  score={r['score']:.4f}  {fname}{sec}")
            click.echo(f"    file: {r['source_file']}")
            content_preview = _truncate(r.get("content", ""), 400)
            if content_preview:
                click.echo(f"  {content_preview}")

        click.echo()

    conn.close()


@cli.command()
@click.argument("query")
@click.option("--limit", "-n", default=10, help="Number of results to show")
@click.option("--project", "-p", default=None, help="Filter by project path substring")
@click.option("--branch", "-b", default=None, help="Filter by git branch name substring")
@click.option("--since", default=None, help="Only results after date (YYYY-MM-DD, 3d, 2w, 1m)")
@click.option("--before", default=None, help="Only results before date (YYYY-MM-DD, 3d, 2w, 1m)")
@click.option("--fork", "do_fork", is_flag=True, help="Fork the session instead of resuming in-place")
def resume(query, limit, project, branch, since, before, do_fork):
    """Search for a session and resume it in Claude Code.

    Runs a semantic search, shows matching sessions, and lets you pick
    one to resume via `claude --resume`.
    """
    import os
    import shutil

    conn = _read_connection()

    since_iso = _parse_date(since) if since else None
    before_iso = _parse_date(before) if before else None

    # Only Claude Code sessions can be resumed with `claude --resume`.
    results, _served = _hybrid_search(
        conn, query, limit=limit * 3, project=project, branch=branch,
        since=since_iso, before=before_iso, source="claude",
    )

    if not results:
        click.echo("No results found.")
        conn.close()
        return

    # Deduplicate by session_id, keeping highest-scoring chunk per session
    seen = {}
    for r in results:
        sid = r["session_id"]
        if sid not in seen or r["score"] > seen[sid]["score"]:
            seen[sid] = r
    unique = sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:limit]

    # Display pick list
    for i, r in enumerate(unique, 1):
        session = get_session(conn, r["session_id"])
        slug = session["slug"] or ""
        cwd = session.get("cwd") or ""
        summary = get_topic_summary(conn, r["session_id"]) or ""
        msg_count = session["message_count"]

        time_ago = _format_time(session["last_message_at"])
        duration = _format_duration(session["first_message_at"], session["last_message_at"])

        click.echo(f"\n  {i}. [{r['session_id'][:8]}] {slug}")
        meta_parts = []
        if time_ago:
            meta_parts.append(time_ago)
        if duration:
            meta_parts.append(duration)
        meta_parts.append(f"{msg_count} msgs")
        if session.get("git_branch"):
            meta_parts.append(f"branch: {session['git_branch']}")
        click.echo(f"     {' · '.join(meta_parts)}")
        if cwd:
            click.echo(f"     cwd: {cwd}")
        elif session.get("project_path"):
            click.echo(f"     project: {session['project_path']}")
        if summary:
            click.echo(f"     {summary}")
        else:
            # Show a snippet from the matching chunk
            snippet = _truncate(r.get("user_content", ""), 120)
            if snippet:
                click.echo(f"     \"{snippet}\"")

    click.echo()

    # Prompt for selection
    if len(unique) == 1:
        choice = 1
        click.echo(f"Only one match — selecting #{choice}")
    else:
        try:
            raw = click.prompt("Pick a session to resume (number, or q to quit)", type=str)
        except (click.Abort, EOFError):
            conn.close()
            return
        if raw.strip().lower() in ("q", "quit", ""):
            conn.close()
            return
        try:
            choice = int(raw)
        except ValueError:
            click.echo(f"Invalid selection: {raw}")
            conn.close()
            return
        if choice < 1 or choice > len(unique):
            click.echo(f"Selection out of range (1-{len(unique)})")
            conn.close()
            return

    selected = unique[choice - 1]
    session = get_session(conn, selected["session_id"])
    session_id = session["session_id"]
    cwd = session.get("cwd")
    conn.close()

    # Find claude binary
    claude_bin = shutil.which("claude")
    if not claude_bin:
        click.echo("Error: 'claude' not found in PATH")
        return

    # Build the command
    args = ["claude", "--resume", session_id]
    if do_fork:
        args.append("--fork-session")

    slug = session.get("slug") or session_id[:12]
    action = "Forking" if do_fork else "Resuming"
    click.echo(f"\n{action} session: {slug}")

    # cd to the session's working directory if available
    if cwd and os.path.isdir(cwd):
        os.chdir(cwd)
        click.echo(f"Changed directory to: {cwd}")

    os.execvp(claude_bin, args)


@cli.group()
def exclude():
    """Manage project paths excluded from indexing."""
    pass


def _claude_encoded_dir(transcript_path: str | None) -> str | None:
    if not transcript_path:
        return None
    try:
        return Path(transcript_path).relative_to(PROJECTS_DIR).parts[0]
    except (ValueError, IndexError):
        return None


def _excluded_sessions(conn, excluded: set[str]) -> list[dict]:
    """Indexed sessions that belong to an excluded path, matched robustly."""
    if not excluded:
        return []
    rows = _fetchall(
        conn,
        "SELECT session_id, project_path, cwd, transcript_path, source FROM sessions",
    )
    return [
        row for row in rows
        if is_excluded_project(
            row["project_path"], excluded,
            cwd=row["cwd"],
            encoded_dir=_claude_encoded_dir(row["transcript_path"]),
        )
    ]


def _count_session_rows(conn, session_ids: list[str]) -> tuple[int, int]:
    chunks = vectors = 0
    for sid in session_ids:
        chunks += conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE session_id = ?", (sid,)
        ).fetchone()[0]
        vectors += conn.execute(
            "SELECT COUNT(*) FROM vec_chunks WHERE chunk_id IN "
            "(SELECT id FROM chunks WHERE session_id = ?)", (sid,)
        ).fetchone()[0]
    return chunks, vectors


def _purge_sessions(conn, session_ids: list[str]) -> None:
    with write_transaction(conn):
        for sid in session_ids:
            delete_session_data(conn, sid)


def _purge_project(conn, project_path: str) -> int:
    """Delete all indexed sessions (and their chunks/subagents) for a project
    and any project nested under it."""
    sessions = _excluded_sessions(conn, {project_path})
    _purge_sessions(conn, [row["session_id"] for row in sessions])
    return len(sessions)


@exclude.command("add")
@click.argument("project_path")
def exclude_add(project_path):
    """Exclude a project path from indexing and purge its existing index data."""
    project_path = project_path.rstrip("/")
    excluded = load_excluded_projects()
    if project_path in excluded:
        click.echo(f"Already excluded: {project_path}")
    else:
        EXCLUDED_PROJECTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(EXCLUDED_PROJECTS_PATH, "a") as f:
            f.write(project_path + "\n")
        click.echo(f"Excluded: {project_path}")

    conn = get_connection()
    init_db(conn)
    purged = _purge_project(conn, project_path)
    conn.close()
    click.echo(f"Purged {purged} indexed session(s) for {project_path}")


@exclude.command("remove")
@click.argument("project_path")
def exclude_remove(project_path):
    """Stop excluding a project path (it will be re-indexed on next scan)."""
    project_path = project_path.rstrip("/")
    excluded = load_excluded_projects()
    if project_path not in excluded:
        click.echo(f"Not excluded: {project_path}")
        return
    excluded.discard(project_path)
    EXCLUDED_PROJECTS_PATH.write_text(
        "".join(p + "\n" for p in sorted(excluded))
    )
    click.echo(f"Removed exclusion: {project_path} (will re-index on next daemon scan)")


@exclude.command("list")
def exclude_list():
    """List excluded project paths."""
    excluded = sorted(load_excluded_projects())
    if not excluded:
        click.echo("No excluded projects")
        return
    for p in excluded:
        click.echo(p)


@cli.command("purge-excluded")
@click.option("--dry-run", is_flag=True, help="Only report what would be deleted")
def purge_excluded(dry_run):
    """Delete indexed data (sessions, chunks, FTS, vectors) under excluded paths."""
    excluded = load_excluded_projects()
    conn = get_connection()
    init_db(conn)
    sessions = _excluded_sessions(conn, excluded)
    by_path: dict[str, list[str]] = {}
    for row in sessions:
        # Attribute each session to the excluded entry it falls under; the
        # report names excluded paths only, never session content.
        owner = next(
            ex for ex in sorted(excluded)
            if is_excluded_project(
                row["project_path"], {ex}, cwd=row["cwd"],
                encoded_dir=_claude_encoded_dir(row["transcript_path"]),
            )
        )
        by_path.setdefault(owner, []).append(row["session_id"])

    total_chunks = total_vectors = 0
    for ex in sorted(excluded):
        ids = by_path.get(ex, [])
        chunks, vectors = _count_session_rows(conn, ids)
        total_chunks += chunks
        total_vectors += vectors
        click.echo(f"{ex}: {len(ids)} session(s), {chunks} chunk(s), {vectors} vector(s)")

    verb = "Would delete" if dry_run else "Deleted"
    if not dry_run and sessions:
        _purge_sessions(conn, [row["session_id"] for row in sessions])
    conn.close()
    click.echo(
        f"{verb} {len(sessions)} session(s), {total_chunks} chunk(s), "
        f"{total_vectors} vector(s)"
    )


@cli.group()
def daemon():
    """Manage the indexer daemon."""
    pass


@daemon.command("run")
def daemon_run():
    """Run daemon in the foreground (for launchd or direct use)."""
    from .daemon import run
    run()


@cli.command("serve", hidden=True)
def serve_command():
    """Run the search server until it has been idle (started by `search`)."""
    from .search_service import serve
    raise SystemExit(serve())


@cli.command("embed-pending", hidden=True)
@click.option("--seconds", type=float, default=1200, show_default=True,
              help="Stop after this long and leave the rest for the next run")
def embed_pending_command(seconds):
    """Embed pending chunks and exit (started by the daemon).

    Exits with status 3 when chunks are left after the time limit.
    """
    from .embedder import embed_pending

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    conn = get_connection()
    init_db(conn)
    try:
        more = embed_pending(conn, seconds)
    finally:
        conn.close()
    raise SystemExit(3 if more else 0)


@daemon.command("start")
def daemon_start():
    """Start daemon as a detached background process."""
    from .daemon import start
    start()


@daemon.command("stop")
def daemon_stop():
    """Stop the running daemon."""
    from .daemon import stop
    stop()


@daemon.command("status")
def daemon_status():
    """Show daemon status and recent log."""
    from .daemon import status
    status()


# Sources whose files have an undocumented format: labels for drift warnings.
DRIFT_CHECKED_SOURCES = {
    "codex": "Codex rollouts",
    "antigravity": "Antigravity conversations",
}


def _run_index(conn, force: bool = False, source: str = "claude",
               stats: dict | None = None) -> int:
    """Index JSONL files. Returns number of sessions indexed.

    If given, `stats` is filled with <source>_parsed_nonempty / <source>_zero_yield
    counts (for each source in DRIFT_CHECKED_SOURCES) for the rollouts this run actually parsed ("non-empty" meaning
    the agent took at least one turn).
    """
    stats = {} if stats is None else stats
    for src in DRIFT_CHECKED_SOURCES:
        stats.setdefault(f"{src}_parsed_nonempty", 0)
        stats.setdefault(f"{src}_zero_yield", 0)
    files = iter_conversation_files(source)
    indexed = get_indexed_sessions(conn, None if source == "all" else source)
    excluded = load_excluded_projects()
    now = datetime.now(timezone.utc).isoformat()

    new_count = 0
    skip_count = 0
    excluded_count = 0

    with click.progressbar(files, label="Indexing sessions", file=sys.stderr) as bar:
        for file_info in bar:
            sid = file_info["session_id"]
            existing = indexed.get(sid)

            if not force and existing:
                same_fingerprint = (
                    existing.get("transcript_mtime") == file_info.get("mtime")
                    and existing.get("transcript_size") == file_info.get("size")
                )
                if same_fingerprint:
                    if existing.get("transcript_path") != str(file_info["path"]):
                        update_session_fingerprint(conn, sid, file_info)
                    skip_count += 1
                    continue

                # Compatibility fallback for rows indexed before fingerprints
                # were stored.  Such rows will gain a fingerprint next time they
                # actually change.
                mtime_str = datetime.fromtimestamp(
                    file_info["mtime"], tz=timezone.utc
                ).isoformat()
                if (
                    existing.get("transcript_mtime") is None
                    and existing.get("indexed_at")
                    and existing["indexed_at"] >= mtime_str
                ):
                    update_session_fingerprint(conn, sid, file_info)
                    skip_count += 1
                    continue

            try:
                session_data = parse_conversation_file(file_info)
            except Exception as e:
                click.echo(f"\nError parsing {file_info['path']}: {e}", err=True)
                continue

            src = file_info.get("source")
            if src in DRIFT_CHECKED_SOURCES and session_data.get("agent_record_count", 0) > 0:
                stats[f"{src}_parsed_nonempty"] += 1
                if not session_data["messages"]:
                    stats[f"{src}_zero_yield"] += 1

            if session_data.get("excluded") or is_excluded_project(
                file_info["project_path"], excluded, cwd=session_data.get("cwd")
            ):
                excluded_count += 1
                if existing:
                    _purge_sessions(conn, [sid])
                continue

            if not session_data["messages"]:
                continue

            chunks = _prepare_session(session_data, file_info, now)

            # Build the replacement completely before touching the old data,
            # then swap it inside one transaction.  A malformed active rollout
            # can never erase a previously indexed conversation.
            with write_transaction(conn):
                insert_session(conn, session_data)
                sync_session_chunks(conn, sid, chunks)

            new_count += 1

    click.echo(
        f"Indexed {new_count} {source} sessions ({skip_count} unchanged)", err=True
    )
    if excluded_count:
        click.echo(f"Skipped {excluded_count} session(s) whose cwd is excluded", err=True)
    for src, label in DRIFT_CHECKED_SOURCES.items():
        if stats[f"{src}_zero_yield"]:
            click.echo(
                f"Warning: {stats[f'{src}_zero_yield']} of {stats[f'{src}_parsed_nonempty']} "
                f"{label} with agent activity yielded 0 messages", err=True,
            )

    # Backfill git remotes for sessions missing them
    remote_sql = (
        "SELECT DISTINCT project_path FROM sessions "
        "WHERE git_remote IS NULL AND project_path IS NOT NULL AND project_path != ''"
    )
    remote_bindings = ()
    if source != "all":
        remote_sql += " AND source = ?"
        remote_bindings = (source,)
    remote_rows = list(conn.execute(remote_sql, remote_bindings))
    if remote_rows:
        remote_count = 0
        for (project_path,) in remote_rows:
            remote = detect_git_remote(project_path)
            if remote:
                updated = update_session_git_remote(conn, project_path, remote)
                remote_count += updated
        if remote_count:
            click.echo(f"Backfilled git remote for {remote_count} sessions", err=True)

    # Index subagent metadata
    sub_count = 0
    now = datetime.now(timezone.utc).isoformat()
    all_sessions = []
    if source in {"all", "claude"}:
        all_sessions = list(conn.execute(
            "SELECT session_id, project_path FROM sessions WHERE source = 'claude'"
        ))
    for (sid, proj_path) in all_sessions:
        project_dir = find_project_dir(proj_path)
        if not project_dir:
            continue
        for sf in iter_subagent_files(sid, project_dir):
            # Check if already indexed with same mtime
            existing = conn.execute(
                "SELECT indexed_at FROM subagents WHERE agent_id = ?",
                (sf["agent_id"],),
            ).fetchone()
            if existing and not force:
                continue
            meta = parse_subagent_metadata(sf["jsonl_path"], sf.get("meta_path"))
            insert_subagent(conn, {
                "agent_id": sf["agent_id"],
                "parent_session_id": sid,
                "file_size": sf["file_size"],
                "jsonl_path": sf["jsonl_path"],
                "indexed_at": now,
                **meta,
            })
            sub_count += 1
    if sub_count:
        click.echo(f"Indexed {sub_count} subagent metadata records", err=True)

    return new_count


def _prepare_session(session_data: dict, file_info: dict, now: str) -> list[dict]:
    """Fill in a parsed session's index fields and return its chunks."""
    sid = file_info["session_id"]
    session_data["project_path"] = (
        session_data.get("cwd") or file_info["project_path"]
    )
    session_data["indexed_at"] = now
    session_data["parent_session_id"] = file_info.get("parent_session_id")
    session_data["source"] = file_info.get("source", "claude")
    session_data["native_session_id"] = file_info.get("native_session_id", sid)
    session_data["thread_kind"] = file_info.get("thread_kind", "user")
    session_data["transcript_path"] = str(file_info["path"])
    session_data["transcript_mtime"] = file_info.get("mtime")
    session_data["transcript_size"] = file_info.get("size")

    metadata = extract_conversation_metadata(session_data)
    session_data.update(metadata)
    return create_chunks(session_data)


def _run_embed(conn) -> int:
    """Generate embeddings for unembedded chunks."""
    from .embedder import process_embeddings

    stats = get_stats(conn)
    unembedded = stats["chunks"] - stats["embedded"]
    if unembedded == 0:
        click.echo("All chunks already embedded.", err=True)
        return 0

    click.echo(f"Embedding {unembedded} chunks...", err=True)

    def progress(total):
        click.echo(f"  Embedded {total} chunks so far...", err=True)

    total = process_embeddings(conn, callback=progress)
    click.echo(f"Embedded {total} chunks.", err=True)
    return total


def _truncate(text: str, max_len: int) -> str:
    if not text:
        return ""
    text = text.replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    # Try to break at a sentence or word boundary
    truncated = text[:max_len]
    last_period = truncated.rfind(". ")
    if last_period > max_len * 0.6:
        return truncated[:last_period + 1]
    last_space = truncated.rfind(" ")
    if last_space > max_len * 0.8:
        return truncated[:last_space] + "..."
    return truncated + "..."


def _format_time(iso_str: str | None) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except (ValueError, AttributeError):
        return iso_str


def _format_duration(start: str | None, end: str | None) -> str:
    if not start or not end:
        return ""
    try:
        dt_start = datetime.fromisoformat(start.replace("Z", "+00:00"))
        dt_end = datetime.fromisoformat(end.replace("Z", "+00:00"))
        delta = dt_end - dt_start
        minutes = int(delta.total_seconds() / 60)
        if minutes < 1:
            return "<1min"
        if minutes < 60:
            return f"{minutes}min"
        hours = minutes // 60
        mins = minutes % 60
        if mins == 0:
            return f"{hours}h"
        return f"{hours}h{mins}m"
    except (ValueError, AttributeError):
        return ""


if __name__ == "__main__":
    cli()
