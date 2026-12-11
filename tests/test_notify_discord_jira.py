"""Unit tests for the Jira-to-Discord notification formatter and diff logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from notify_discord_jira import (  # noqa: E402
    build_change_payloads,
    build_digest_payload,
    diff_issues,
    normalize_issue,
)


class NotifyDiscordJiraTests(unittest.TestCase):
    def test_diff_detects_new_and_updated_issues(self) -> None:
        prev = {
            "HPSND-22": {
                "key": "HPSND-22",
                "summary": "Clean dataset",
                "status": "To Do",
                "type": "Task",
                "priority": "Medium",
                "assignee": "b032410320",
                "updated": "2026-12-10T10:00:00+0800",
                "url": "https://student-hydration.atlassian.net/browse/HPSND-22",
            }
        }
        curr = [
            {
                **prev["HPSND-22"],
                "status": "In Progress",
                "updated": "2026-12-11T21:49:00+0800",
            },
            normalize_issue(
                {
                    "key": "HPSND-40",
                    "summary": "Evaluate baseline RMSE",
                    "status": {"name": "To Do"},
                    "issueType": {"name": "Task"},
                    "priority": {"name": "High"},
                    "assignee": {"displayName": "b032410399"},
                    "updated": "2026-12-11T23:50:00+0800",
                    "url": "https://student-hydration.atlassian.net/browse/HPSND-40",
                }
            ),
        ]

        new_items, updated_items = diff_issues(prev, curr)
        self.assertEqual([i["key"] for i in new_items], ["HPSND-40"])
        self.assertEqual([new["key"] for _, new in updated_items], ["HPSND-22"])

        payloads = build_change_payloads(new_items, updated_items)
        self.assertEqual(len(payloads), 1)
        self.assertEqual(len(payloads[0]["embeds"]), 2)
        self.assertIn("New Jira Task: HPSND-40", payloads[0]["embeds"][0]["title"])
        self.assertIn("To Do", payloads[0]["embeds"][1]["description"])
        self.assertIn("In Progress", payloads[0]["embeds"][1]["description"])

    def test_digest_payload_groups_statuses(self) -> None:
        issues = [
            {
                "key": "HPSND-38",
                "summary": "Identify data sources",
                "status": "In Progress",
                "type": "Subtask",
                "priority": "High",
                "assignee": "b032410320",
                "updated": "2026-12-11T21:43:00+0800",
                "url": "https://student-hydration.atlassian.net/browse/HPSND-38",
            },
            {
                "key": "HPSND-24",
                "summary": "Baseline model",
                "status": "To Do",
                "type": "Task",
                "priority": "Medium",
                "assignee": "b032410399",
                "updated": "2026-12-10T10:03:00+0800",
                "url": "https://student-hydration.atlassian.net/browse/HPSND-24",
            },
        ]
        payload = build_digest_payload(issues)
        embed = payload["embeds"][0]
        self.assertIn("HPSND", embed["title"])
        self.assertEqual(embed["fields"][0]["name"], "In Progress (1)")
        self.assertIn("HPSND-38", embed["fields"][0]["value"])


if __name__ == "__main__":
    unittest.main()
