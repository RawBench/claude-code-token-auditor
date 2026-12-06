# Claude Code Token Auditor

Zero-dependency Python CLI (`>= 3.11`, stdlib only) to audit real `~/.claude/projects/**/*.jsonl` session logs, expose hidden global vs. project config bloat, detect 5-minute prompt-cache TTL cliffs, and compare before/after runs.

Built and benchmarked for **RawBench Episode 1** (`youtube.com/@RawBench`).

## What it measures

- **Deduplicated turn accounting:** Deduplicates Claude Code streaming chunks by `message.id` so multi-chunk assistant records are never double-counted.
- **Turn-1 context overhead:** Separates your Turn-1 startup payload (global MCP tool schemas, user skills, memory files) from the actual work turns.
- **Global vs. project bloat (`inspect-env`):** Audits `~/.claude/`, `~/.claude.json`, `.mcp.json`, `.claudeignore`, `CLAUDE.md`, and `.claude/worktrees/` counts without printing private project names, secrets, or usernames.
- **5-minute TTL idle cliffs:** Flags inter-turn idle gaps `> 300s` that trigger cold cache rebuild spikes.
- **Oversized tool payloads:** Ranks the largest `tool_result` responses (e.g., unignored `archive/` or `worktrees/` greps) returned into context.
- **Side-by-side A/B comparison:** Computes exact Turn-1, cache-write, total-token, and reference API-equivalent deltas between baseline and isolated runs.

## Verified benchmark (`orderflow-api` 2-bug fix, 13/13 tests passing)

| Run | Mode | Turn-1 context | Total tokens | API-equiv weight* | Tests |
| --- | --- | ---: | ---: | ---: | --- |
| **Run A** (`Sonnet 5.5`) | Repo traps + global user bloat | `67,228` | `441,323` | `$0.5970` | `13/13 OK` |
| **Run B** (`Sonnet 5.5`) | Repo-only cleanup (`.claudeignore` + empty `.mcp.json`) | `58,885` (`-12.41%`) | `385,431` (`-12.66%`) | `$0.5293` | `13/13 OK` |
| **Run C** (`Sonnet 5.5`) | **True isolation (`claude-clean`)** | **`10,979`** (**`-83.67%`**) | **`82,002`** (**`-81.42%`**) | **`$0.1067`** (**`-82.13%`**) | `13/13 OK` |
| **Run D** (`Haiku 5.5`) | **True isolation + model routing (`claude-haiku`)** | `11,804` (`-82.44%`) | `78,020` (`-82.32%`) | **`$0.0436`** (**`-92.7%`**) | `13/13 OK` |

*\*Note: Claude Pro and Max plans meter usage via 5-hour and weekly quota windows rather than per-token billing. Reference USD figures weight fresh input, 5m/1h cache writes, cache reads, and output tokens on a consistent API rate scale.*

## Quickstart

Clone and run directly with Python 3.11+ (no third-party packages required):

```bash
git clone https://github.com/RawBench/claude-code-token-auditor.git
cd claude-code-token-auditor
```

### 1. Inspect global vs. project bloat (`inspect-env`)

```bash
python claude_cost_auditor.py inspect-env --project-dir /path/to/your-repo
```

Home paths are redacted to `~` by default, and private directory names under `~/.claude/projects/` are never printed.

### 2. Audit your latest session (`audit`)

```bash
python claude_cost_auditor.py audit --latest --redact-home
```

### 3. List recent session logs (`list`)

```bash
python claude_cost_auditor.py list --limit 10 --redact-home
```

### 4. Compare before vs. after runs (`compare`)

```bash
python claude_cost_auditor.py compare \
  --before path/to/run_before.jsonl \
  --after path/to/run_after.jsonl \
  --scope "same task + passing tests"
```

## Isolated `claude-clean` workflow

Cleaning only your repository (`.claudeignore`, empty `.mcp.json`, scoped `CLAUDE.md`) still lets Claude Code load user-global MCP servers, skills, and memory from `~/.claude/` on Turn 1. To isolate a coding session without deleting your global setup:

1. Copy the repo config templates from [`templates/`](templates/):
   - `templates/.claudeignore`
   - `templates/.mcp.json`
   - `templates/CLAUDE.md`
2. Add the shell functions from [`templates/claude-clean.ps1`](templates/claude-clean.ps1) (PowerShell `$PROFILE`) or [`templates/claude-clean.sh`](templates/claude-clean.sh) (Bash/Zsh):

```bash
claude-clean() {
  claude --model sonnet --strict-mcp-config --mcp-config .mcp.json --setting-sources project --tools "Bash,Read,Edit,Grep,Glob" "$@"
}

claude-haiku() {
  claude --model haiku --strict-mcp-config --mcp-config .mcp.json --setting-sources project --tools "Bash,Read,Edit,Grep,Glob" "$@"
}
```

Use `claude-haiku` for bounded single-file fixes, test sweeps, and routine refactors; use `claude-clean` (`sonnet`) or standard `claude` for multi-file architecture and complex debugging.

## Tests

```bash
python -m unittest discover -s tests
```

## License

[MIT](LICENSE)
