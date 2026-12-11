"""Jira-to-Discord activity notifier for Hydration Prediction System (HPSND).

Reads Jira work items via the Atlassian Teamwork Graph CLI (`twg`) or a JSON
snapshot, detects newly created or updated tasks since the last local state,
and posts formatted Discord embeds to `#jira-updates` via `DISCORD_JIRA_WEBHOOK_URL`.

Security: Never hardcode or commit Discord webhook URLs. Provide the webhook
URL via the `DISCORD_JIRA_WEBHOOK_URL` environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SITE = "student-hydration.atlassian.net"
DEFAULT_PROJECT = "HPSND"

STATUS_COLORS: dict[str, int] = {
    "To Do": 0x64748B,        # Slate
    "In Progress": 0x2563EB,  # Blue
    "Done": 0x16A34A,         # Green
}


def resolve_twg_bin() -> str:
    found = shutil.which("twg")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidate = Path(local_app) / "Programs" / "twg" / "bin" / "twg.exe"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("twg CLI not found in PATH or LOCALAPPDATA\\Programs\\twg\\bin\\twg.exe")


def fetch_jira_issues(project: str = DEFAULT_PROJECT, site: str = DEFAULT_SITE, limit: int = 50) -> list[dict[str, Any]]:
    twg = resolve_twg_bin()
    env = dict(os.environ)
    env["TWG_AGENT_DEFAULTS"] = "0"
    cmd = [
        twg,
        "jira",
        "workitem",
        "query",
        "--jql",
        f"project = {project} ORDER BY updated DESC",
        "--site",
        site,
        "--limit",
        str(limit),
        "-o",
        "json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    payload = json.loads(res.stdout)
    return list(payload.get("data", {}).get("issues", []))


def normalize_issue(raw: dict[str, Any]) -> dict[str, str]:
    status = raw.get("status") or {}
    issue_type = raw.get("issueType") or raw.get("issuetype") or {}
    priority = raw.get("priority") or {}
    assignee = raw.get("assignee") or {}
    return {
        "key": str(raw.get("key", "")),
        "summary": str(raw.get("summary", "")),
        "status": str(status.get("name", "Unknown")),
        "type": str(issue_type.get("name", "Issue")),
        "priority": str(priority.get("name", "Medium")),
        "assignee": str(assignee.get("displayName", "Unassigned")),
        "updated": str(raw.get("updated", "")),
        "url": str(raw.get("url", "")),
    }


def diff_issues(
    previous: dict[str, dict[str, str]],
    current: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[tuple[dict[str, str], dict[str, str]]]]:
    """Return (new_issues, updated_pairs[(old, new)])."""
    new_items: list[dict[str, str]] = []
    updated_items: list[tuple[dict[str, str], dict[str, str]]] = []
    for item in current:
        k = item["key"]
        if k not in previous:
            new_items.append(item)
        else:
            old = previous[k]
            if old.get("status") != item["status"] or old.get("updated") != item["updated"] or old.get("assignee") != item["assignee"]:
                updated_items.append((old, item))
    return new_items, updated_items


def build_digest_payload(
    issues: list[dict[str, str]],
    project: str = DEFAULT_PROJECT,
    repo_url: str = "https://github.com/gainpacamara/hydration-prediction-system",
) -> dict[str, Any]:
    in_progress = [i for i in issues if i["status"] == "In Progress"]
    to_do = [i for i in issues if i["status"] == "To Do"]
    done = [i for i in issues if i["status"] == "Done"]

    def fmt_lines(items: list[dict[str, str]], max_items: int = 8) -> str:
        if not items:
            return "_None_"
        lines = [
            f"- [**{i['key']}**]({i['url']}) ({i['type']} · {i['priority']}) — {i['summary']} (*{i['assignee']}*)"
            for i in items[:max_items]
        ]
        if len(items) > max_items:
            lines.append(f"_...and {len(items) - max_items} more_")
        return "\n".join(lines)

    embed = {
        "title": f"Jira Board Snapshot — {project}",
        "description": (
            f"Live Jira sync connected for **Hydration Prediction System – New Development**.\n"
            f"Repository: {repo_url}"
        ),
        "color": STATUS_COLORS["In Progress"],
        "fields": [
            {"name": f"In Progress ({len(in_progress)})", "value": fmt_lines(in_progress), "inline": False},
            {"name": f"Next Up / To Do ({len(to_do)} shown of {len(to_do)})", "value": fmt_lines(to_do, max_items=6), "inline": False},
            {"name": f"Done ({len(done)})", "value": fmt_lines(done, max_items=5), "inline": False},
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "footer": {"text": "HPSND Jira Notifier"},
    }
    return {"username": "Jira Updates (HPSND)", "embeds": [embed]}


def build_change_payloads(
    new_items: list[dict[str, str]],
    updated_items: list[tuple[dict[str, str], dict[str, str]]],
) -> list[dict[str, Any]]:
    embeds: list[dict[str, Any]] = []
    for item in new_items[:10]:
        embeds.append(
            {
                "title": f"New Jira Task: {item['key']} — {item['summary']}",
                "url": item["url"],
                "color": 0x7C3AED,
                "fields": [
                    {"name": "Type", "value": item["type"], "inline": True},
                    {"name": "Priority", "value": item["priority"], "inline": True},
                    {"name": "Status", "value": item["status"], "inline": True},
                    {"name": "Assignee", "value": item["assignee"], "inline": True},
                ],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    for old, new in updated_items[:10]:
        changes = []
        if old.get("status") != new["status"]:
            changes.append(f"**Status:** `{old.get('status')}` -> **`{new['status']}`**")
        if old.get("assignee") != new["assignee"]:
            changes.append(f"**Assignee:** `{old.get('assignee')}` -> **`{new['assignee']}`**")
        if not changes:
            changes.append("Ticket fields or comments updated.")
        embeds.append(
            {
                "title": f"Updated Jira Task: {new['key']} — {new['summary']}",
                "url": new["url"],
                "description": "\n".join(changes),
                "color": STATUS_COLORS.get(new["status"], 0x2563EB),
                "fields": [
                    {"name": "Status", "value": new["status"], "inline": True},
                    {"name": "Assignee", "value": new["assignee"], "inline": True},
                ],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    if not embeds:
        return []
    return [{"username": "Jira Updates (HPSND)", "embeds": embeds[:10]}]


def post_discord_webhook(webhook_url: str, payload: dict[str, Any]) -> int:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "HPSND-Jira-Notifier/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.status)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send HPSND Jira updates to Discord via webhook.")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Jira project key (default: HPSND).")
    parser.add_argument("--site", default=DEFAULT_SITE, help="Atlassian site hostname.")
    parser.add_argument("--mode", choices=("digest", "diff"), default="diff", help="Send a board snapshot (digest) or only new/changed tasks (diff).")
    parser.add_argument("--state-file", type=Path, default=Path(".jira_discord_state.json"), help="Local state file for diff mode (gitignored).")
    parser.add_argument("--dry-run", action="store_true", help="Print payload JSON without posting to Discord.")
    args = parser.parse_args(argv)

    webhook_url = os.environ.get("DISCORD_JIRA_WEBHOOK_URL", "").strip()
    if not webhook_url and not args.dry_run:
        print("Error: set DISCORD_JIRA_WEBHOOK_URL environment variable first.", file=sys.stderr)
        return 1

    raw_issues = fetch_jira_issues(project=args.project, site=args.site)
    issues = [normalize_issue(r) for r in raw_issues]

    if args.mode == "digest":
        payloads = [build_digest_payload(issues, project=args.project)]
    else:
        prev: dict[str, dict[str, str]] = {}
        if args.state_file.is_file():
            prev = json.loads(args.state_file.read_text(encoding="utf-8"))
        new_items, updated_items = diff_issues(prev, issues)
        payloads = build_change_payloads(new_items, updated_items)

    if args.dry_run:
        print(json.dumps(payloads, indent=2))
    else:
        for p in payloads:
            status = post_discord_webhook(webhook_url, p)
            print(f"Posted Discord notification (HTTP {status}).")

    # Save current snapshot locally so future diff runs detect changes
    args.state_file.write_text(
        json.dumps({i["key"]: i for i in issues}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
