"""Custom HPSND Gemini AI & Hydration Prediction Discord Bot.

Features:
- `/predict` — Live hydration intake prediction using the HPSND-24 Ridge baseline
  model (works locally even if GEMINI_API_KEY is unset).
- `/ask` & `@mention` — Team AI assistant powered by Gemini (`gemini-4-hydrogen`)
  via the official `google-genai` Interactions API, grounded in the HPSND project
  docs (data catalogue, EDA report, and baseline model metrics).
- `/status` — Quick snapshot of HPSND GitHub repo, Jira board, dataset & model metrics.

Security: Never hardcode tokens or API keys. Set DISCORD_BOT_TOKEN and
GEMINI_API_KEY in your local `.env` file (gitignored).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from hydration_predictor import HydrationPrediction, HydrationPredictor

try:
    import discord
    from discord import app_commands
except ImportError:  # Allow stdlib-only unit tests to run without discord.py installed
    discord = None  # type: ignore[assignment]
    app_commands = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DISCORD_MAX_MSG_LEN = 1900


def load_project_context(repo_root: Path = REPO_ROOT, max_chars: int = 30000) -> str:
    """Build concise HPSND project grounding context for the Gemini system prompt."""
    doc_paths = [
        repo_root / "docs" / "data_source_and_variable_catalogue.md",
        repo_root / "docs" / "eda_report.md",
        repo_root / "docs" / "baseline_model_report.md",
    ]
    sections = [
        "You are the HPSND AI Assistant for the 'Hydration Prediction System – New Development (HPSND)' university team Discord server.",
        "Team roles: MOHAMAD SYUKRI (Lead, Requirements & Backend API: HPSND-18,19,26,27,37), "
        "Asynawi / b032410320 (Data Foundation & Features: HPSND-20..23,38 - Done), "
        "b032410399 (Data Quality & ML Models: HPSND-24,25,32,39), "
        "Nur Aina Najihah (UI/UX & User Guide: HPSND-28,29,34,36), "
        "Izz Mikail (Integration, Testing & Deployment: HPSND-30,31,33,35).",
        "GitHub repo: https://github.com/gainpacamara/hydration-prediction-system",
        "Jira board: https://student-hydration.atlassian.net/jira/software/projects/HPSND/boards/35/backlog",
        "Keep Discord replies concise, accurate, friendly, and grounded in the project files below. "
        "Remind users that hydration estimates are educational/wellness estimates, not medical advice.",
    ]
    used = sum(len(s) for s in sections)
    for p in doc_paths:
        if p.is_file() and used < max_chars:
            text = p.read_text(encoding="utf-8")
            budget = max_chars - used
            snippet = text[:budget]
            sections.append(f"\n--- FILE: {p.name} ---\n{snippet}")
            used += len(snippet)
    return "\n".join(sections)


def chunk_discord_message(text: str, limit: int = DISCORD_MAX_MSG_LEN) -> list[str]:
    """Split long replies safely below Discord's 2,000-character limit."""
    cleaned = text.strip() or "(Empty response)"
    if len(cleaned) <= limit:
        return [cleaned]
    chunks: list[str] = []
    remaining = cleaned
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, limit)
        if split_at <= limit // 3:
            split_at = remaining.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    return chunks


def format_prediction_summary(pred: HydrationPrediction) -> str:
    return (
        f"**Recommended Daily Water Intake:** **{pred.predicted_liters_per_day:.2f} L/day** "
        f"(~**{pred.predicted_glasses_250ml:.1f}** glasses of 250 mL)\n"
        f"**30 mL/kg Baseline Reference:** `{pred.guideline_30ml_per_kg_liters:.2f} L/day`\n"
        f"**Inputs:** Age `{pred.age}` · Gender `{pred.gender}` · Weight `{pred.weight_kg} kg` · "
        f"Activity `{pred.activity_level}` · Weather `{pred.weather}`\n"
        f"_Model: {pred.model_name} (Test RMSE ±{pred.test_rmse_liters:.2f} L/day). "
        "Educational wellness estimate — not medical advice._"
    )


class GeminiAssistant:
    """Thin wrapper over `google-genai` Interactions API with per-channel memory."""

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL, system_instruction: str = "") -> None:
        from google import genai  # Lazy import so unit tests run without SDK installed

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.system_instruction = system_instruction
        self._channel_last_interaction: dict[int, str] = {}

    def ask_sync(self, channel_id: int, prompt: str) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": prompt,
            "system_instruction": self.system_instruction,
        }
        prev_id = self._channel_last_interaction.get(channel_id)
        if prev_id:
            kwargs["previous_interaction_id"] = prev_id

        try:
            interaction = self.client.interactions.create(**kwargs)
        except Exception:
            # If previous_interaction_id expired (>1d free tier), retry fresh turn once
            if "previous_interaction_id" in kwargs:
                kwargs.pop("previous_interaction_id", None)
                interaction = self.client.interactions.create(**kwargs)
            else:
                raise

        if getattr(interaction, "id", None):
            self._channel_last_interaction[channel_id] = interaction.id
        return interaction.output_text or "I couldn't generate a response for that."

    async def ask(self, channel_id: int, prompt: str) -> str:
        return await asyncio.to_thread(self.ask_sync, channel_id, prompt)


def run_bot() -> None:
    from dotenv import load_dotenv

    if discord is None or app_commands is None:
        raise RuntimeError("discord.py is not installed. Run `.venv\\Scripts\\pip.exe install -r requirements.txt`.")

    load_dotenv(REPO_ROOT / ".env")

    token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "DISCORD_BOT_TOKEN is not set. Copy .env.example to .env and add your Discord Bot Token."
        )

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    predictor = HydrationPredictor(REPO_ROOT / "data" / "processed")
    context = load_project_context(REPO_ROOT)
    assistant = GeminiAssistant(api_key=gemini_key, model=gemini_model, system_instruction=context) if gemini_key else None

    intents = discord.Intents.default()
    intents.message_content = True

    class HPSNDBot(discord.Client):
        def __init__(self) -> None:
            super().__init__(intents=intents)
            self.tree = app_commands.CommandTree(self)

        async def setup_hook(self) -> None:
            guild_id_str = os.environ.get("DISCORD_GUILD_ID", "").strip()
            if guild_id_str.isdigit():
                guild = discord.Object(id=int(guild_id_str))
                self.tree.copy_global_to(guild=guild)
                await self.tree.sync(guild=guild)
            else:
                await self.tree.sync()

    client = HPSNDBot()

    @client.event
    async def on_ready() -> None:
        print(f"HPSND AI Bot logged in as {client.user} (Gemini enabled: {assistant is not None}, model: {gemini_model})")

    @client.tree.command(name="predict", description="Predict recommended daily water intake using the HPSND model")
    @app_commands.describe(
        age="Age in years (1-120)",
        gender="Male or Female",
        weight_kg="Body weight in kg (20-250)",
        activity="Physical activity level",
        weather="Current weather condition",
    )
    @app_commands.choices(
        gender=[
            app_commands.Choice(name="Male", value="Male"),
            app_commands.Choice(name="Female", value="Female"),
        ],
        activity=[
            app_commands.Choice(name="Low", value="Low"),
            app_commands.Choice(name="Moderate", value="Moderate"),
            app_commands.Choice(name="High", value="High"),
        ],
        weather=[
            app_commands.Choice(name="Cold", value="Cold"),
            app_commands.Choice(name="Normal", value="Normal"),
            app_commands.Choice(name="Hot", value="Hot"),
        ],
    )
    async def predict_cmd(
        interaction: discord.Interaction,
        age: int,
        gender: app_commands.Choice[str],
        weight_kg: float,
        activity: app_commands.Choice[str],
        weather: app_commands.Choice[str],
    ) -> None:
        try:
            pred = predictor.predict(
                age=age,
                gender=gender.value,
                weight_kg=weight_kg,
                activity_level=activity.value,
                weather=weather.value,
            )
            embed = discord.Embed(
                title="Hydration Prediction (HPSND Baseline Model)",
                description=format_prediction_summary(pred),
                color=0x22D3EE,
            )
            await interaction.response.send_message(embed=embed)
        except ValueError as exc:
            await interaction.response.send_message(f"Invalid input: {exc}", ephemeral=True)

    @client.tree.command(name="ask", description="Ask the HPSND Gemini AI Assistant about the project or hydration")
    @app_commands.describe(question="Your question for the HPSND AI Assistant")
    async def ask_cmd(interaction: discord.Interaction, question: str) -> None:
        if assistant is None:
            await interaction.response.send_message(
                "Gemini AI is not configured yet (`GEMINI_API_KEY` missing in `.env`). `/predict` and `/status` still work!",
                ephemeral=True,
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            answer = await assistant.ask(interaction.channel_id or 0, question)
            chunks = chunk_discord_message(answer)
            await interaction.followup.send(chunks[0])
            for extra in chunks[1:]:
                await interaction.followup.send(extra)
        except Exception as exc:
            await interaction.followup.send(f"Sorry, Gemini returned an error: `{type(exc).__name__}: {exc}`")

    @client.tree.command(name="status", description="Show HPSND repository, Jira board, and baseline model summary")
    async def status_cmd(interaction: discord.Interaction) -> None:
        embed = discord.Embed(
            title="Hydration Prediction System (HPSND) — Quick Status",
            color=0x2563EB,
            description=(
                "**GitHub:** https://github.com/gainpacamara/hydration-prediction-system\n"
                "**Jira Board:** https://student-hydration.atlassian.net/jira/software/projects/HPSND/boards/35/backlog"
            ),
        )
        embed.add_field(
            name="Dataset & Splits",
            value="30,000 raw → 29,662 clean rows (`20,763` train / `4,450` val / `4,449` test)",
            inline=False,
        )
        embed.add_field(
            name="Baseline Model (HPSND-24)",
            value=f"Ridge (`alpha={predictor.selected_alpha}`) · Test RMSE `{predictor.test_rmse:.4f} L/day` · R² `0.8662`",
            inline=False,
        )
        await interaction.response.send_message(embed=embed)

    @client.event
    async def on_message(message: discord.Message) -> None:
        if message.author.bot or client.user is None:
            return
        if client.user not in message.mentions:
            return
        cleaned_prompt = message.content.replace(f"<@{client.user.id}>", "").replace(f"<@!{client.user.id}>", "").strip()
        if not cleaned_prompt:
            await message.reply("Hi! Ask me anything about **HPSND**, or try `/predict`, `/ask`, or `/status`!")
            return
        if assistant is None:
            await message.reply("Gemini AI isn't configured yet (`GEMINI_API_KEY` missing in `.env`), but you can still use `/predict` and `/status`!")
            return
        async with message.channel.typing():
            try:
                answer = await assistant.ask(message.channel.id, cleaned_prompt)
                for chunk in chunk_discord_message(answer):
                    await message.reply(chunk)
            except Exception as exc:
                await message.reply(f"Sorry, Gemini returned an error: `{type(exc).__name__}: {exc}`")

    client.run(token)


if __name__ == "__main__":
    run_bot()
