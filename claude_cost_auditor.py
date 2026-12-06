#!/usr/bin/env python3
"""MIT License — Claude Code Session Cost Auditor CLI.

Parses real Claude Code ~/.claude/projects/**/*.jsonl session logs to measure:
- Deduplicated input, cache_creation (5m/1h), cache_read, output, and thinking tokens
- First-turn context overhead (exposing idle MCP schema bloat)
- Inter-turn idle gaps > 300s paired with cold-cache rebuild spikes (5-min TTL cliff)
- Largest tool_result payloads returned into conversation context
- Side-by-side before/after comparison + benchmark.json export
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Transparent reference API rates ($ per 1M tokens) used solely to weight token types
# consistently when comparing runs. Pro/Max plans bill via 5h/weekly quota, not per-token.
MODEL_RATES_PER_MTOK: dict[str, dict[str, float]] = {
    "opus": {
        "input": 15.0,
        "cache_write_5m": 18.75,
        "cache_write_1h": 30.0,
        "cache_read": 1.50,
        "output": 75.0,
    },
    "sonnet": {
        "input": 3.0,
        "cache_write_5m": 3.75,
        "cache_write_1h": 6.0,
        "cache_read": 0.30,
        "output": 15.0,
    },
    "haiku": {
        "input": 0.80,
        "cache_write_5m": 1.00,
        "cache_write_1h": 1.60,
        "cache_read": 0.08,
        "output": 4.0,
    },
}

DEFAULT_CLAUDE_DIR = Path.home() / ".claude"
DEFAULT_CLAUDE_JSON = Path.home() / ".claude.json"
DEFAULT_CLAUDE_PROJECTS_DIR = DEFAULT_CLAUDE_DIR / "projects"
IDLE_TTL_SECONDS = 300.0
_ENCODED_PROJECT_SLUG_RE = re.compile(
    r"(?:[A-Za-z]--|-)?(?:Users|home)-[^/]+"
)
_WINDOWS_USER_PREFIX_RE = re.compile(r"^[A-Za-z]:/Users/[^/]+(?=/|$)", re.IGNORECASE)
_POSIX_USER_PREFIX_RE = re.compile(r"^/(?:Users|home)/[^/]+(?=/|$)")


def redact_path(path: Path | str, home_dir: Path | None = None) -> str:
    """Replace user home prefixes and encoded project slugs with privacy-safe tokens."""
    raw = str(path).replace("\\", "/")
    home = str(home_dir if home_dir is not None else Path.home()).replace("\\", "/").rstrip("/")

    if home:
        if raw.lower() == home.lower():
            raw = "~"
        elif raw.lower().startswith(home.lower() + "/"):
            raw = "~" + raw[len(home) :]

    if not raw.startswith("~"):
        if _WINDOWS_USER_PREFIX_RE.match(raw):
            raw = _WINDOWS_USER_PREFIX_RE.sub("~", raw, count=1)
        elif _POSIX_USER_PREFIX_RE.match(raw):
            raw = _POSIX_USER_PREFIX_RE.sub("~", raw, count=1)

    def _scrub_slug(match: re.Match[str]) -> str:
        slug = match.group(0)
        for known in ("orderflow-api", "demo-repo"):
            if slug.endswith(f"-{known}"):
                return known
        return "<project-slug>"

    parts = raw.split("/")
    scrubbed_parts = [
        _scrub_slug(m) if (m := _ENCODED_PROJECT_SLUG_RE.fullmatch(part)) else part
        for part in parts
    ]
    return "/".join(scrubbed_parts)


@dataclass
class IdleCliff:
    turn_index: int
    idle_seconds: float
    cache_creation_tokens: int


@dataclass
class ToolResultPayload:
    tool_name: str
    tool_use_id: str
    utf8_bytes: int
    est_tokens: int


@dataclass
class SessionAudit:
    file_path: str
    session_id: str
    turns: int
    models: dict[str, int]
    started_at: str | None
    ended_at: str | None
    duration_sec: float
    input_tokens: int
    cache_creation_input_tokens: int
    ephemeral_5m_input_tokens: int
    ephemeral_1h_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int
    thinking_tokens: int
    total_context_tokens: int
    total_all_tokens: int
    first_turn_context_tokens: int
    idle_ttl_cliffs: list[IdleCliff]
    top_tool_results: list[ToolResultPayload]
    estimated_api_equiv_usd: float


@dataclass
class EnvInspection:
    claude_dir: str
    claude_dir_exists: bool
    global_claude_md_bytes: int
    global_claude_md_est_tokens: int
    global_mcp_servers: int
    global_enabled_plugins: int
    global_skills: int
    global_commands: int
    global_agents: int
    global_project_logs: int
    global_project_logs_mb: float
    project_dir: str
    project_mcp_servers: int
    project_mcp_server_names: list[str]
    project_claudeignore_exists: bool
    project_claudeignore_rules: int
    project_claude_md_exists: bool
    project_claude_md_bytes: int
    project_claude_md_est_tokens: int
    project_worktrees: int


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _rate_family(model_name: str) -> dict[str, float]:
    low = (model_name or "").lower()
    if "haiku" in low:
        return MODEL_RATES_PER_MTOK["haiku"]
    if "sonnet" in low:
        return MODEL_RATES_PER_MTOK["sonnet"]
    return MODEL_RATES_PER_MTOK["opus"]


def _turn_score(usage: dict[str, Any]) -> tuple[int, int]:
    out = int(usage.get("output_tokens") or 0)
    inp = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
    )
    return (out, inp)


def _extract_tool_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def _estimate_turn_usd(model: str, usage: dict[str, Any]) -> float:
    rates = _rate_family(model)
    inp = int(usage.get("input_tokens") or 0)
    cc_total = int(usage.get("cache_creation_input_tokens") or 0)
    cc_detail = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
    cc_1h = int(cc_detail.get("ephemeral_1h_input_tokens") or 0)
    cc_5m = int(cc_detail.get("ephemeral_5m_input_tokens") or max(0, cc_total - cc_1h))
    if cc_5m == 0 and cc_1h == 0 and cc_total > 0:
        cc_5m = cc_total
    cr = int(usage.get("cache_read_input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)

    return (
        inp * rates["input"]
        + cc_5m * rates["cache_write_5m"]
        + cc_1h * rates["cache_write_1h"]
        + cr * rates["cache_read"]
        + out * rates["output"]
    ) / 1_000_000.0


def audit_jsonl(path: Path) -> SessionAudit:
    """Parse and aggregate token metrics from one Claude Code session JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL session file not found: {path}")

    assistant_by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    tool_names_by_id: dict[str, str] = {}
    tool_results: list[ToolResultPayload] = []
    timestamps: list[datetime] = []
    session_id = path.stem

    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        if obj.get("sessionId"):
            session_id = str(obj["sessionId"])

        ts = _parse_iso(obj.get("timestamp"))
        if ts is not None:
            timestamps.append(ts)

        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue

        content = msg.get("content")
        if obj.get("type") == "assistant" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tid = str(block.get("id") or "")
                    tname = str(block.get("name") or "unknown")
                    if tid:
                        tool_names_by_id[tid] = tname

        if obj.get("type") == "assistant" and isinstance(msg.get("usage"), dict):
            mid = str(msg.get("id") or f"line_{line_no}")
            usage = msg["usage"]
            prev = assistant_by_id.get(mid)
            if prev is None or _turn_score(usage) >= _turn_score(prev[1].get("message", {}).get("usage", {})):
                first_idx = prev[0] if prev is not None else line_no
                assistant_by_id[mid] = (first_idx, obj)

        if obj.get("type") == "user" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tid = str(block.get("tool_use_id") or "")
                    txt = _extract_tool_text(block.get("content"))
                    b_len = len(txt.encode("utf-8"))
                    tool_results.append(
                        ToolResultPayload(
                            tool_name=tool_names_by_id.get(tid, "tool_result"),
                            tool_use_id=tid,
                            utf8_bytes=b_len,
                            est_tokens=max(1, round(b_len / 4)) if b_len else 0,
                        )
                    )

    ordered_turns = [item[1] for item in sorted(assistant_by_id.values(), key=lambda x: x[0])]

    models: dict[str, int] = {}
    inp_sum = cc_sum = cc_5m_sum = cc_1h_sum = cr_sum = out_sum = think_sum = 0
    usd_sum = 0.0
    first_turn_ctx = 0
    cliffs: list[IdleCliff] = []
    prev_turn_ts: datetime | None = None

    for idx, rec in enumerate(ordered_turns, start=1):
        msg = rec["message"]
        model = str(msg.get("model") or "unknown")
        models[model] = models.get(model, 0) + 1
        usage = msg["usage"]

        inp = int(usage.get("input_tokens") or 0)
        cc = int(usage.get("cache_creation_input_tokens") or 0)
        cc_detail = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
        cc_5m = int(cc_detail.get("ephemeral_5m_input_tokens") or 0)
        cc_1h = int(cc_detail.get("ephemeral_1h_input_tokens") or 0)
        if cc_5m == 0 and cc_1h == 0 and cc > 0:
            cc_5m = cc
        cr = int(usage.get("cache_read_input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        out_det = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
        think = int(out_det.get("thinking_tokens") or 0)

        inp_sum += inp
        cc_sum += cc
        cc_5m_sum += cc_5m
        cc_1h_sum += cc_1h
        cr_sum += cr
        out_sum += out
        think_sum += think
        usd_sum += _estimate_turn_usd(model, usage)

        if idx == 1:
            first_turn_ctx = inp + cc + cr

        cur_ts = _parse_iso(rec.get("timestamp"))
        if cur_ts is not None and prev_turn_ts is not None:
            gap = (cur_ts - prev_turn_ts).total_seconds()
            if gap > IDLE_TTL_SECONDS and cc > 0:
                cliffs.append(
                    IdleCliff(
                        turn_index=idx,
                        idle_seconds=round(gap, 1),
                        cache_creation_tokens=cc,
                    )
                )
        if cur_ts is not None:
            prev_turn_ts = cur_ts

    # Refresh unknown tool names if tool_use was registered later in stream pass
    for tr in tool_results:
        if tr.tool_name == "tool_result" and tr.tool_use_id in tool_names_by_id:
            tr.tool_name = tool_names_by_id[tr.tool_use_id]

    tool_results.sort(key=lambda t: t.utf8_bytes, reverse=True)
    started = min(timestamps).isoformat() if timestamps else None
    ended = max(timestamps).isoformat() if timestamps else None
    duration = (
        round((max(timestamps) - min(timestamps)).total_seconds(), 1)
        if len(timestamps) >= 2
        else 0.0
    )

    total_ctx = inp_sum + cc_sum + cr_sum
    total_all = total_ctx + out_sum

    return SessionAudit(
        file_path=str(path),
        session_id=session_id,
        turns=len(ordered_turns),
        models=models,
        started_at=started,
        ended_at=ended,
        duration_sec=duration,
        input_tokens=inp_sum,
        cache_creation_input_tokens=cc_sum,
        ephemeral_5m_input_tokens=cc_5m_sum,
        ephemeral_1h_input_tokens=cc_1h_sum,
        cache_read_input_tokens=cr_sum,
        output_tokens=out_sum,
        thinking_tokens=think_sum,
        total_context_tokens=total_ctx,
        total_all_tokens=total_all,
        first_turn_context_tokens=first_turn_ctx,
        idle_ttl_cliffs=cliffs,
        top_tool_results=tool_results[:5],
        estimated_api_equiv_usd=round(usd_sum, 4),
    )


def list_sessions(
    projects_dir: Path = DEFAULT_CLAUDE_PROJECTS_DIR,
    project_match: str | None = None,
    limit: int = 10,
) -> list[Path]:
    """Return matching Claude Code session JSONL files ordered newest first."""
    if not projects_dir.is_dir():
        raise FileNotFoundError(f"Claude projects dir not found: {projects_dir}")
    candidates = [
        p
        for p in projects_dir.rglob("*.jsonl")
        if p.is_file() and (not project_match or project_match.lower() in str(p).lower())
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[:limit] if limit > 0 else candidates


def find_latest_session(
    projects_dir: Path = DEFAULT_CLAUDE_PROJECTS_DIR,
    project_match: str | None = None,
) -> Path:
    """Return the most recently modified Claude Code session JSONL file."""
    candidates = list_sessions(
        projects_dir=projects_dir, project_match=project_match, limit=1
    )
    if not candidates:
        raise FileNotFoundError(
            f"No .jsonl session logs found under {projects_dir}"
            + (f" matching '{project_match}'" if project_match else "")
        )
    return candidates[0]


def compare_audits(
    before: SessionAudit, after: SessionAudit, *, scope: str = "same task + passing tests"
) -> dict[str, Any]:
    """Compute side-by-side before/after deltas suitable for benchmark.json and display."""

    def pct_delta(b: float, a: float) -> float:
        if b <= 0:
            return 0.0
        return round(((a - b) / b) * 100.0, 2)

    return {
        "scope": scope,
        "before": asdict(before),
        "after": asdict(after),
        "deltas": {
            "turns_before": before.turns,
            "turns_after": after.turns,
            "first_turn_context_before": before.first_turn_context_tokens,
            "first_turn_context_after": after.first_turn_context_tokens,
            "first_turn_reduction_pct": round(
                -pct_delta(before.first_turn_context_tokens, after.first_turn_context_tokens), 2
            ),
            "total_all_tokens_before": before.total_all_tokens,
            "total_all_tokens_after": after.total_all_tokens,
            "total_tokens_reduction_pct": round(
                -pct_delta(before.total_all_tokens, after.total_all_tokens), 2
            ),
            "cache_creation_before": before.cache_creation_input_tokens,
            "cache_creation_after": after.cache_creation_input_tokens,
            "cache_write_reduction_pct": round(
                -pct_delta(before.cache_creation_input_tokens, after.cache_creation_input_tokens), 2
            ),
            "api_equiv_usd_before": before.estimated_api_equiv_usd,
            "api_equiv_usd_after": after.estimated_api_equiv_usd,
            "api_equiv_reduction_pct": round(
                -pct_delta(before.estimated_api_equiv_usd, after.estimated_api_equiv_usd), 2
            ),
        },
    }


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _count_skills(skills_dir: Path) -> int:
    if not skills_dir.is_dir():
        return 0
    skill_md_dirs = {
        p.parent.resolve()
        for p in skills_dir.rglob("*")
        if p.is_file() and p.name.lower() == "skill.md"
    }
    loose_md = 0
    for p in skills_dir.rglob("*.md"):
        if p.is_file() and p.parent.resolve() not in skill_md_dirs:
            loose_md += 1
    return len(skill_md_dirs) + loose_md


def _count_md_files(target_dir: Path) -> int:
    if not target_dir.is_dir():
        return 0
    return sum(1 for p in target_dir.rglob("*.md") if p.is_file())


def inspect_environment(
    claude_dir: Path | None = None,
    claude_json_path: Path | None = None,
    project_dir: Path | None = None,
    *,
    redact_home: bool = True,
) -> EnvInspection:
    """Inspect global ~/.claude and local project config bloat without leaking secrets or private paths."""
    c_dir = claude_dir if claude_dir is not None else DEFAULT_CLAUDE_DIR
    c_json = claude_json_path if claude_json_path is not None else DEFAULT_CLAUDE_JSON
    p_dir = project_dir if project_dir is not None else Path.cwd()

    global_md_path = c_dir / "CLAUDE.md"
    global_md_bytes = global_md_path.stat().st_size if global_md_path.is_file() else 0
    global_md_tokens = max(1, round(global_md_bytes / 4)) if global_md_bytes > 0 else 0

    settings = _read_json_dict(c_dir / "settings.json")
    claude_json = _read_json_dict(c_json)

    global_mcp_names: set[str] = set()
    for src in (settings.get("mcpServers"), claude_json.get("mcpServers")):
        if isinstance(src, dict):
            global_mcp_names.update(str(k) for k in src.keys())

    enabled_plugins_raw = settings.get("enabledPlugins")
    if isinstance(enabled_plugins_raw, dict):
        global_enabled_plugins = sum(1 for v in enabled_plugins_raw.values() if bool(v))
    elif isinstance(enabled_plugins_raw, list):
        global_enabled_plugins = len(enabled_plugins_raw)
    else:
        global_enabled_plugins = 0

    projects_dir = c_dir / "projects"
    log_count = 0
    log_bytes = 0
    if projects_dir.is_dir():
        for p in projects_dir.rglob("*.jsonl"):
            if p.is_file():
                log_count += 1
                log_bytes += p.stat().st_size

    proj_mcp = _read_json_dict(p_dir / ".mcp.json")
    proj_mcp_servers_raw = proj_mcp.get("mcpServers")
    proj_mcp_names = (
        sorted(str(k) for k in proj_mcp_servers_raw.keys())
        if isinstance(proj_mcp_servers_raw, dict)
        else []
    )

    ignore_path = p_dir / ".claudeignore"
    ignore_exists = ignore_path.is_file()
    ignore_rules = 0
    if ignore_exists:
        for line in ignore_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                ignore_rules += 1

    proj_md_path = p_dir / "CLAUDE.md"
    proj_md_exists = proj_md_path.is_file()
    proj_md_bytes = proj_md_path.stat().st_size if proj_md_exists else 0
    proj_md_tokens = max(1, round(proj_md_bytes / 4)) if proj_md_bytes > 0 else 0

    worktrees_dir = p_dir / ".claude" / "worktrees"
    worktree_count = (
        sum(1 for p in worktrees_dir.iterdir() if p.is_dir())
        if worktrees_dir.is_dir()
        else 0
    )

    return EnvInspection(
        claude_dir=redact_path(c_dir) if redact_home else str(c_dir),
        claude_dir_exists=c_dir.is_dir(),
        global_claude_md_bytes=global_md_bytes,
        global_claude_md_est_tokens=global_md_tokens,
        global_mcp_servers=len(global_mcp_names),
        global_enabled_plugins=global_enabled_plugins,
        global_skills=_count_skills(c_dir / "skills"),
        global_commands=_count_md_files(c_dir / "commands"),
        global_agents=_count_md_files(c_dir / "agents"),
        global_project_logs=log_count,
        global_project_logs_mb=round(log_bytes / (1024 * 1024), 2),
        project_dir=redact_path(p_dir) if redact_home else str(p_dir),
        project_mcp_servers=len(proj_mcp_names),
        project_mcp_server_names=proj_mcp_names,
        project_claudeignore_exists=ignore_exists,
        project_claudeignore_rules=ignore_rules,
        project_claude_md_exists=proj_md_exists,
        project_claude_md_bytes=proj_md_bytes,
        project_claude_md_est_tokens=proj_md_tokens,
        project_worktrees=worktree_count,
    )


def _print_audit(audit: SessionAudit, *, redact_home: bool = False) -> None:
    log_display = redact_path(audit.file_path) if redact_home else audit.file_path
    print("=" * 72)
    print(f"CLAUDE CODE SESSION AUDIT  |  session={audit.session_id}")
    print("=" * 72)
    print(f"Log file             : {log_display}")
    print(f"Models               : {', '.join(f'{k} ({v} turns)' for k, v in audit.models.items())}")
    print(f"Duration             : {audit.duration_sec:.1f}s ({audit.turns} assistant turns)")
    print(f"Turn-1 Context Load  : {audit.first_turn_context_tokens:,} tokens")
    print("-" * 72)
    print(f"Fresh input tokens   : {audit.input_tokens:>12,}")
    print(f"Cache write (total)  : {audit.cache_creation_input_tokens:>12,}  (5m={audit.ephemeral_5m_input_tokens:,} | 1h={audit.ephemeral_1h_input_tokens:,})")
    print(f"Cache read           : {audit.cache_read_input_tokens:>12,}")
    print(f"Output tokens        : {audit.output_tokens:>12,}  (thinking={audit.thinking_tokens:,})")
    print(f"Total all tokens     : {audit.total_all_tokens:>12,}")
    print(f"API-equiv weight     : ${audit.estimated_api_equiv_usd:>11.4f}  (Pro uses 5h quota; reference API weight)")
    print("-" * 72)
    print(f"5-min TTL idle cliffs (>300s): {len(audit.idle_ttl_cliffs)}")
    for cliff in audit.idle_ttl_cliffs:
        print(
            f"  - Turn {cliff.turn_index}: idle {cliff.idle_seconds:.0f}s -> "
            f"{cliff.cache_creation_tokens:,} cache-write tokens"
        )
    print("Top oversized tool_result payloads:")
    if not audit.top_tool_results:
        print("  (none recorded)")
    for tr in audit.top_tool_results:
        print(
            f"  - {tr.tool_name:<18} {tr.utf8_bytes:>8,} bytes  (~{tr.est_tokens:,} est. tokens)"
        )
    print("=" * 72)


def _print_compare(comp: dict[str, Any]) -> None:
    d = comp["deltas"]
    print("=" * 74)
    print(f"CLAUDE CODE A/B BENCHMARK  |  scope: {comp['scope']}")
    print("=" * 74)
    print(f"{'Metric':<28} {'Before':>14} {'After':>14} {'Delta':>14}")
    print("-" * 74)
    print(
        f"{'Turn-1 context load':<28} {d['first_turn_context_before']:>14,} "
        f"{d['first_turn_context_after']:>14,} {('-%s%%' % d['first_turn_reduction_pct']):>14}"
    )
    print(
        f"{'Cache write tokens':<28} {d['cache_creation_before']:>14,} "
        f"{d['cache_creation_after']:>14,} {('-%s%%' % d['cache_write_reduction_pct']):>14}"
    )
    print(
        f"{'Total all tokens':<28} {d['total_all_tokens_before']:>14,} "
        f"{d['total_all_tokens_after']:>14,} {('-%s%%' % d['total_tokens_reduction_pct']):>14}"
    )
    print(
        f"{'API-equiv weight (USD)':<28} {('$%.4f' % d['api_equiv_usd_before']):>14} "
        f"{('$%.4f' % d['api_equiv_usd_after']):>14} {('-%s%%' % d['api_equiv_reduction_pct']):>14}"
    )
    print(f"{'Assistant turns':<28} {d['turns_before']:>14} {d['turns_after']:>14}")
    print("=" * 74)


def _print_list(sessions: list[Path], *, redact_home: bool = False) -> None:
    if not sessions:
        print("No matching Claude Code .jsonl session logs found.")
        return
    print("=" * 88)
    print(f"RECENT CLAUDE CODE SESSIONS ({len(sessions)})")
    print("=" * 88)
    for p in sessions:
        st = p.stat()
        stamp = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        disp = redact_path(p) if redact_home else str(p)
        print(f"{stamp}  {st.st_size / 1024:7.1f}KB  {p.stem}")
        print(f"  {disp}")
    print("=" * 88)


def _print_env_inspection(info: EnvInspection) -> None:
    print("=" * 74)
    print("CLAUDE CODE ENVIRONMENT BLOAT AUDIT (GLOBAL VS. PROJECT)")
    print("=" * 74)
    print(f"GLOBAL LAYER         : {info.claude_dir} (exists={info.claude_dir_exists})")
    print("-" * 74)
    print(f"  Global MCP servers : {info.global_mcp_servers:>6}")
    print(f"  Enabled plugins    : {info.global_enabled_plugins:>6}")
    print(f"  Global skills      : {info.global_skills:>6}")
    print(f"  Global commands    : {info.global_commands:>6}")
    print(f"  Global agents      : {info.global_agents:>6}")
    print(
        f"  Global CLAUDE.md   : {info.global_claude_md_bytes:>6,} bytes"
        f"  (~{info.global_claude_md_est_tokens:,} est. tokens)"
    )
    print(
        f"  Session JSONL logs : {info.global_project_logs:>6} files"
        f"  ({info.global_project_logs_mb:.2f} MB)"
    )
    print("-" * 74)
    print(f"PROJECT LAYER        : {info.project_dir}")
    print("-" * 74)
    names = ", ".join(info.project_mcp_server_names) if info.project_mcp_server_names else "(none)"
    print(f"  Project .mcp.json  : {info.project_mcp_servers:>6} servers [{names}]")
    print(
        f"  .claudeignore      : {'yes' if info.project_claudeignore_exists else 'no':>6}"
        f"  ({info.project_claudeignore_rules} rules)"
    )
    print(
        f"  Project CLAUDE.md  : {'yes' if info.project_claude_md_exists else 'no':>6}"
        f"  ({info.project_claude_md_bytes:,} bytes, ~{info.project_claude_md_est_tokens:,} est. tokens)"
    )
    print(f"  Stale worktrees    : {info.project_worktrees:>6}")
    print("=" * 74)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit and compare Claude Code JSONL session token usage."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit a single Claude Code JSONL log.")
    target = p_audit.add_mutually_exclusive_group(required=True)
    target.add_argument("--file", type=Path, help="Explicit path to session .jsonl file.")
    target.add_argument("--latest", action="store_true", help="Pick latest session under ~/.claude/projects.")
    p_audit.add_argument("--project-match", help="Substring filter for --latest (e.g. demo-repo).")
    p_audit.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    p_audit.add_argument(
        "--redact-home",
        action="store_true",
        help="Scrub home directory usernames and encoded project slugs from printed paths.",
    )

    p_cmp = sub.add_parser("compare", help="Compare Before vs. After session JSONL logs.")
    p_cmp.add_argument("--before", required=True, type=Path, help="Baseline traps session .jsonl.")
    p_cmp.add_argument("--after", required=True, type=Path, help="Clean fixed session .jsonl.")
    p_cmp.add_argument("--scope", default="same task + passing tests", help="Measured scope label.")
    p_cmp.add_argument("--out", type=Path, help="Optional JSON output path (e.g. artifacts/benchmark.json).")

    p_list = sub.add_parser("list", help="List recent Claude Code session JSONL paths.")
    p_list.add_argument("--project-match", help="Substring filter (e.g. demo-repo).")
    p_list.add_argument("--limit", type=int, default=10, help="Max sessions to print (default 10).")
    p_list.add_argument(
        "--redact-home",
        action="store_true",
        help="Scrub home directory usernames and encoded project slugs from printed paths.",
    )

    p_env = sub.add_parser(
        "inspect-env",
        help="Inspect global ~/.claude and current project config bloat without leaking secrets.",
    )
    p_env.add_argument("--claude-dir", type=Path, default=None, help="Override ~/.claude directory.")
    p_env.add_argument("--claude-json", type=Path, default=None, help="Override ~/.claude.json file.")
    p_env.add_argument("--project-dir", type=Path, default=None, help="Project directory (default: cwd).")
    p_env.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    p_env.add_argument(
        "--no-redact-home",
        action="store_true",
        help="Show full raw directory paths instead of redacting home prefix.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "audit":
        target_path = (
            args.file
            if args.file
            else find_latest_session(project_match=args.project_match)
        )
        res = audit_jsonl(target_path)
        if args.json:
            payload = asdict(res)
            if args.redact_home:
                payload["file_path"] = redact_path(payload["file_path"])
            print(json.dumps(payload, indent=2))
        else:
            _print_audit(res, redact_home=args.redact_home)
        return 0

    if args.command == "compare":
        before = audit_jsonl(args.before)
        after = audit_jsonl(args.after)
        comp = compare_audits(before, after, scope=args.scope)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
        _print_compare(comp)
        return 0

    if args.command == "list":
        _print_list(
            list_sessions(project_match=args.project_match, limit=args.limit),
            redact_home=args.redact_home,
        )
        return 0

    if args.command == "inspect-env":
        env_info = inspect_environment(
            claude_dir=args.claude_dir,
            claude_json_path=args.claude_json,
            project_dir=args.project_dir,
            redact_home=not args.no_redact_home,
        )
        if args.json:
            print(json.dumps(asdict(env_info), indent=2))
        else:
            _print_env_inspection(env_info)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
