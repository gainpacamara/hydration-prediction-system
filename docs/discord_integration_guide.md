# Discord Server & Webhook Integration Guide (`HPSND`)

**Discord Server:** `Hydration Prediction System (HPSND)`  
**Channels:**
- `#announcements` — Milestones, sprint reviews, and team announcements
- `#jira-updates` — New Jira tasks, status changes, and board snapshots
- `#github-activity` — Real-time GitHub pushes, pull requests, issues, CI runs, and releases
- `#data-and-ml` — Data pipeline, EDA, and model discussion
- `#general` — General team chat

> **Security Note:** Never commit Discord Webhook URLs into this public repository. Keep them in GitHub repo settings, Jira Automation rules, or local environment variables.

---

## 1. GitHub → `#github-activity` (Already Active)

Configured directly in GitHub (`Settings → Webhooks`) using Discord's native `/github` endpoint:
- **Events enabled:** `push`, `pull_request`, `issues`, `issue_comment`, `workflow_run`, `release`
- Every commit pushed to `main`, PR opened/merged, or GitHub Actions CI run automatically posts a formatted card to `#github-activity`.

---

## 2. Jira → `#jira-updates`

### Option A: Real-Time Jira Automation (Recommended — Automatic 24/7)
In Jira (`student-hydration.atlassian.net` → **Project Settings → Automation → Create Rule**):
1. **Trigger:** Choose **Issue created** (or create a second rule for **Issue transitioned** / **Issue commented**).
2. **Action:** Choose **Send web request**:
   - **Web request URL:** Paste your `#jira-updates` Discord Webhook URL.
   - **HTTP method:** `POST`
   - **Web request body:** `Custom data`
   - **Custom data (JSON):**
     ```json
     {
       "username": "Jira Updates (HPSND)",
       "embeds": [
         {
           "title": "{{issue.key}}: {{issue.summary}}",
           "url": "{{issue.url}}",
           "description": "**Status:** {{issue.status.name}} | **Priority:** {{issue.priority.name}} | **Assignee:** {{issue.assignee.displayName}}",
           "color": 2450411
         }
       ]
     }
     ```
3. **Turn on** the rule — every new task or status update in Jira will notify `#jira-updates` within seconds.

### Option B: On-Demand / Scheduled Board Sync via `src/notify_discord_jira.py`
You can also post a full board digest or incremental diff from your machine using `twg`:

```powershell
$env:DISCORD_JIRA_WEBHOOK_URL = "<paste-your-jira-updates-webhook-url>"

# Post a full board snapshot
python src/notify_discord_jira.py --mode digest

# Or post only newly created / changed tickets since last run
python src/notify_discord_jira.py --mode diff
```
