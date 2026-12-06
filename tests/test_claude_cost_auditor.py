#!/usr/bin/env python3
"""Unit tests for claude_cost_auditor.py using anonymized Claude Code JSONL fixtures."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import claude_cost_auditor as cca  # noqa: E402


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )


class ClaudeCostAuditorTests(unittest.TestCase):
    def test_dedup_cache_ttl_cliffs_and_tool_bloat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_a = Path(tmp) / "run_a.jsonl"
            log_b = Path(tmp) / "run_b.jsonl"

            big_grep = "archive/invoices.log: match\n" * 400
            _write_jsonl(
                log_a,
                [
                    {
                        "type": "assistant",
                        "sessionId": "sess-a",
                        "timestamp": "2026-12-01T10:00:00Z",
                        "message": {
                            "id": "msg_01",
                            "model": "claude-opus-5",
                            "content": [{"type": "tool_use", "id": "tu_1", "name": "Grep"}],
                            "usage": {
                                "input_tokens": 10,
                                "cache_creation_input_tokens": 20000,
                                "cache_read_input_tokens": 30000,
                                "output_tokens": 5,
                                "cache_creation": {
                                    "ephemeral_5m_input_tokens": 20000,
                                    "ephemeral_1h_input_tokens": 0,
                                },
                            },
                        },
                    },
                    # Streaming duplicate of msg_01 with higher output_tokens -> must replace, not sum
                    {
                        "type": "assistant",
                        "sessionId": "sess-a",
                        "timestamp": "2026-12-01T10:00:04Z",
                        "message": {
                            "id": "msg_01",
                            "model": "claude-opus-5",
                            "content": [{"type": "tool_use", "id": "tu_1", "name": "Grep"}],
                            "usage": {
                                "input_tokens": 10,
                                "cache_creation_input_tokens": 20000,
                                "cache_read_input_tokens": 30000,
                                "output_tokens": 90,
                                "output_tokens_details": {"thinking_tokens": 25},
                                "cache_creation": {
                                    "ephemeral_5m_input_tokens": 20000,
                                    "ephemeral_1h_input_tokens": 0,
                                },
                            },
                        },
                    },
                    {
                        "type": "user",
                        "sessionId": "sess-a",
                        "timestamp": "2026-12-01T10:00:05Z",
                        "message": {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tu_1",
                                    "content": big_grep,
                                }
                            ],
                        },
                    },
                    # Turn 2 happens 360s later (> 300s 5-min TTL) -> cold rebuild cliff
                    {
                        "type": "assistant",
                        "sessionId": "sess-a",
                        "timestamp": "2026-12-01T10:06:04Z",
                        "message": {
                            "id": "msg_02",
                            "model": "claude-opus-5",
                            "content": [{"type": "text", "text": "Fixed"}],
                            "usage": {
                                "input_tokens": 5,
                                "cache_creation_input_tokens": 28000,
                                "cache_read_input_tokens": 5000,
                                "output_tokens": 110,
                                "output_tokens_details": {"thinking_tokens": 0},
                                "cache_creation": {
                                    "ephemeral_5m_input_tokens": 0,
                                    "ephemeral_1h_input_tokens": 28000,
                                },
                            },
                        },
                    },
                ],
            )

            _write_jsonl(
                log_b,
                [
                    {
                        "type": "assistant",
                        "sessionId": "sess-b",
                        "timestamp": "2026-12-01T10:10:00Z",
                        "message": {
                            "id": "msg_b1",
                            "model": "claude-sonnet-4-5",
                            "content": [{"type": "text", "text": "Scoped fix"}],
                            "usage": {
                                "input_tokens": 12,
                                "cache_creation_input_tokens": 4000,
                                "cache_read_input_tokens": 8000,
                                "output_tokens": 80,
                                "cache_creation": {
                                    "ephemeral_5m_input_tokens": 4000,
                                    "ephemeral_1h_input_tokens": 0,
                                },
                            },
                        },
                    }
                ],
            )

            audit_a = cca.audit_jsonl(log_a)
            self.assertEqual(audit_a.turns, 2)
            self.assertEqual(audit_a.input_tokens, 15)
            self.assertEqual(audit_a.cache_creation_input_tokens, 48000)
            self.assertEqual(audit_a.ephemeral_5m_input_tokens, 20000)
            self.assertEqual(audit_a.ephemeral_1h_input_tokens, 28000)
            self.assertEqual(audit_a.output_tokens, 200)
            self.assertEqual(audit_a.thinking_tokens, 25)
            self.assertEqual(audit_a.first_turn_context_tokens, 50010)
            self.assertEqual(len(audit_a.idle_ttl_cliffs), 1)
            self.assertEqual(audit_a.idle_ttl_cliffs[0].turn_index, 2)
            self.assertEqual(audit_a.top_tool_results[0].tool_name, "Grep")
            self.assertGreater(audit_a.top_tool_results[0].utf8_bytes, 10000)

            audit_b = cca.audit_jsonl(log_b)
            comp = cca.compare_audits(audit_a, audit_b, scope="orderflow-api fix")
            self.assertGreater(comp["deltas"]["total_tokens_reduction_pct"], 80.0)
            self.assertGreater(comp["deltas"]["api_equiv_reduction_pct"], 90.0)

    def test_redact_path_scrubs_home_and_encoded_slugs(self) -> None:
        raw_win = (
            r"C:\Users\alice\.claude\projects"
            r"\C--Users-alice-OneDrive-Desktop-secret-proj-demo-repo\sess_01.jsonl"
        )
        scrubbed = cca.redact_path(raw_win, home_dir=Path(r"C:\Users\alice"))
        self.assertEqual(scrubbed, "~/.claude/projects/demo-repo/sess_01.jsonl")
        self.assertNotIn("alice", scrubbed.lower())
        self.assertNotIn("onedrive", scrubbed.lower())

        raw_unknown_home = (
            r"C:\Users\bob\.claude\projects\C--Users-bob-work-app\sess_02.jsonl"
        )
        scrubbed_bob = cca.redact_path(raw_unknown_home, home_dir=Path(r"C:\Users\alice"))
        self.assertEqual(scrubbed_bob, "~/.claude/projects/<project-slug>/sess_02.jsonl")
        self.assertNotIn("bob", scrubbed_bob.lower())

    def test_inspect_environment_counts_without_private_project_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            claude_dir = root / ".claude"
            claude_json = root / ".claude.json"
            proj_dir = root / "orderflow-api"

            (claude_dir / "skills" / "my-skill").mkdir(parents=True)
            (claude_dir / "skills" / "my-skill" / "SKILL.md").write_text("# skill\n", encoding="utf-8")
            (claude_dir / "skills" / "quick.md").write_text("# quick\n", encoding="utf-8")
            (claude_dir / "commands").mkdir(parents=True)
            (claude_dir / "commands" / "review.md").write_text("# cmd\n", encoding="utf-8")
            (claude_dir / "agents").mkdir(parents=True)
            (claude_dir / "agents" / "auditor.md").write_text("# agent\n", encoding="utf-8")
            (claude_dir / "CLAUDE.md").write_text("Global instructions\n" * 40, encoding="utf-8")
            (claude_dir / "settings.json").write_text(
                json.dumps(
                    {
                        "enabledPlugins": {"p1": True, "p2": True, "p3": False},
                        "mcpServers": {"alpha": {"command": "node"}},
                    }
                ),
                encoding="utf-8",
            )
            claude_json.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "beta": {"command": "npx", "env": {"API_TOKEN": "secret-do-not-print"}},
                            "gamma": {"command": "python"},
                        },
                        "projects": {"/secret/employer/repo": {"history": []}},
                    }
                ),
                encoding="utf-8",
            )
            priv_proj = claude_dir / "projects" / "C--Users-alice-secret-client-repo"
            priv_proj.mkdir(parents=True)
            (priv_proj / "run_01.jsonl").write_text('{"type":"assistant"}\n', encoding="utf-8")

            (proj_dir / ".claude" / "worktrees" / "wt-old-1").mkdir(parents=True)
            (proj_dir / ".claude" / "worktrees" / "wt-old-2").mkdir(parents=True)
            (proj_dir / ".mcp.json").write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "billing": {"command": "python", "env": {"KEY": "top-secret-val"}},
                            "slack_ops": {"command": "python"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            (proj_dir / ".claudeignore").write_text("# comment\narchive/\ndocs/\n", encoding="utf-8")
            (proj_dir / "CLAUDE.md").write_text("# orderflow\n- src/orderflow\n", encoding="utf-8")

            info = cca.inspect_environment(
                claude_dir=claude_dir,
                claude_json_path=claude_json,
                project_dir=proj_dir,
                redact_home=True,
            )
            self.assertTrue(info.claude_dir_exists)
            self.assertEqual(info.global_mcp_servers, 3)
            self.assertEqual(info.global_enabled_plugins, 2)
            self.assertEqual(info.global_skills, 2)
            self.assertEqual(info.global_commands, 1)
            self.assertEqual(info.global_agents, 1)
            self.assertEqual(info.global_project_logs, 1)
            self.assertEqual(info.project_mcp_servers, 2)
            self.assertEqual(info.project_mcp_server_names, ["billing", "slack_ops"])
            self.assertTrue(info.project_claudeignore_exists)
            self.assertEqual(info.project_claudeignore_rules, 2)
            self.assertTrue(info.project_claude_md_exists)
            self.assertEqual(info.project_worktrees, 2)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cca._print_env_inspection(info)
            rendered = buf.getvalue()
            self.assertNotIn("secret-client-repo", rendered)
            self.assertNotIn("secret-do-not-print", rendered)
            self.assertNotIn("top-secret-val", rendered)
            self.assertNotIn("employer", rendered)
            self.assertIn("billing, slack_ops", rendered)


if __name__ == "__main__":
    unittest.main()
