# HPSND Gemini AI & `/predict` Discord Bot Setup Guide

`src/discord_ai_bot.py` adds an interactive AI assistant to your **Hydration Prediction System (HPSND)** Discord server with:
- **`/predict`** — Runs live hydration intake predictions using your `HPSND-24` Ridge regression baseline model (`Test RMSE = 0.3072 L/day`, `R² = 0.8662`).
- **`/ask <question>`** & **`@mention`** — Answers team questions using **Gemini (`gemini-4-hydrogen`)** grounded in your HPSND data catalogue, EDA report, and model metrics.
- **`/status`** — Shows quick GitHub, Jira, dataset, and model links.

---

## Step 1: Create the Discord Bot (1 minute)
1. Go to https://discord.com/developers/applications and click **New Application** → name it **`HPSND AI`** → **Create**.
2. *(Optional)* Upload your custom HPSND droplet icon under **General Information → App Icon**.
3. Open **Bot** in the left sidebar:
   - Click **Reset Token** and copy the token (keep it private!).
   - Scroll to **Privileged Gateway Intents** and turn ON **Message Content Intent** → **Save Changes**.
4. Open **OAuth2 → URL Generator**:
   - **Scopes:** check `bot` and `applications.commands`
   - **Bot Permissions:** check `Send Messages`, `Read Message History`, `Embed Links`
   - Copy the generated URL at the bottom, open it in your browser, and invite **`HPSND AI`** to **Hydration Prediction System (HPSND)**.

## Step 2: Get a Free Gemini API Key (30 seconds)
1. Go to https://aistudio.google.com/apikey and click **Create API key**.
2. Copy the key.

## Step 3: Configure `.env` & Run Locally
1. Copy `.env.example` to `.env` (already in `.gitignore` — never commit `.env`!):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Paste your `DISCORD_BOT_TOKEN` and `GEMINI_API_KEY` into `.env`.
3. Install dependencies into the project virtual environment (if not already set up) and launch the bot:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   .\.venv\Scripts\python.exe src\discord_ai_bot.py
   ```
4. In Discord, try `/predict`, `/status`, `/ask`, or mention `@HPSND AI` in `#general` or `#data-and-ml`!
