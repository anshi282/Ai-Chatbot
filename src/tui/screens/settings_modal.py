"""
src/tui/screens/settings_modal.py — API Key & Model Configuration Modal.

Allows users to set LLM provider, model names, and API keys at runtime.
Changes are written back to the .env file.
"""
from __future__ import annotations

from pathlib import Path
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static
from textual.containers import Vertical, Horizontal
from src.config import settings


class SettingsModal(ModalScreen[bool]):
    """Runtime configuration modal for LLM provider and API keys."""

    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close", show=True),
    ]

    CSS = """
    SettingsModal {
        align: center middle;
    }
    #settings-dialog {
        background: #0d1117;
        border: solid #7c3aed;
        padding: 2 3;
        width: 72;
        height: auto;
        max-height: 42;
    }
    #settings-title {
        color: #7c3aed;
        text-style: bold;
        text-align: center;
        margin-bottom: 2;
    }
    .field-label {
        color: #94a3b8;
        margin-top: 1;
        margin-bottom: 0;
        height: 1;
    }
    .field-input {
        width: 1fr;
        background: #111827;
        color: #e2e8f0;
        border: solid #2d3748;
        padding: 0 1;
        height: 3;
    }
    .field-input:focus { border: solid #7c3aed; }
    #save-row {
        layout: horizontal;
        height: 3;
        margin-top: 2;
        align: right middle;
    }
    #info-bar {
        color: #64748b;
        height: 1;
        margin-top: 1;
        text-align: center;
    }
    """

    PROVIDERS = [
        ("🌐  Google Gemini", "gemini"),
        ("⚡  Groq (ultra-fast)", "groq"),
        ("🤖  OpenAI / GPT", "openai"),
        ("🏠  Ollama (local)", "ollama"),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Label("⚙️   Settings", id="settings-title")

            yield Label("LLM Provider:", classes="field-label")
            yield Select(
                options=self.PROVIDERS,
                value=settings.llm_provider,
                id="provider-select",
            )

            yield Label("Model Name:", classes="field-label")
            yield Input(
                value=settings.active_model_name(),
                placeholder="e.g. gemini-1.5-flash",
                id="model-input",
                classes="field-input",
            )

            yield Label("API Key:", classes="field-label")
            yield Input(
                value=settings.active_api_key(),
                placeholder="Paste your API key here",
                id="api-key-input",
                password=True,
                classes="field-input",
            )

            yield Label("Embedding Model (HF):", classes="field-label")
            yield Input(
                value=settings.hf_embedding_model,
                placeholder="e.g. all-MiniLM-L6-v2",
                id="embed-model-input",
                classes="field-input",
            )

            yield Label("ChromaDB Collection:", classes="field-label")
            yield Input(
                value=settings.chroma_collection,
                placeholder="e.g. ai_chatbot",
                id="collection-input",
                classes="field-input",
            )

            yield Static(
                "[dim]Changes are saved to [bold].env[/bold] and take effect on next query.[/dim]",
                id="info-bar",
                markup=True,
            )

            with Horizontal(id="save-row"):
                yield Button("Cancel", id="btn-cancel", classes="btn-secondary")
                yield Button("Save Settings", id="btn-save", classes="btn-primary", variant="primary")

    def action_dismiss_modal(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-cancel")
    def cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-save")
    def save_settings(self) -> None:
        provider = self.query_one("#provider-select", Select).value
        model = self.query_one("#model-input", Input).value.strip()
        api_key = self.query_one("#api-key-input", Input).value.strip()
        embed_model = self.query_one("#embed-model-input", Input).value.strip()
        collection = self.query_one("#collection-input", Input).value.strip()

        # Write to .env file
        env_path = Path(".env")
        self._update_env(env_path, provider, model, api_key, embed_model, collection)

        # Update settings object at runtime (best-effort)
        settings.llm_provider = provider  # type: ignore
        settings.chroma_collection = collection

        self.app.notify("Settings saved to .env ✓", severity="information")
        self.dismiss(True)

    @staticmethod
    def _update_env(
        env_path: Path,
        provider: str,
        model: str,
        api_key: str,
        embed_model: str,
        collection: str,
    ) -> None:
        """Write/update key-value pairs in the .env file."""
        lines: list[str] = []
        if env_path.exists():
            lines = env_path.read_text(encoding="utf-8").splitlines()

        key_map = {
            "LLM_PROVIDER": provider,
            "HF_EMBEDDING_MODEL": embed_model,
            "CHROMA_COLLECTION": collection,
        }
        # Map provider-specific model & key
        model_keys = {"gemini": "GEMINI_MODEL", "openai": "OPENAI_MODEL", "groq": "GROQ_MODEL", "ollama": "OLLAMA_MODEL"}
        api_keys = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}

        if provider in model_keys:
            key_map[model_keys[provider]] = model
        if provider in api_keys and api_key:
            key_map[api_keys[provider]] = api_key

        existing_keys = {line.split("=")[0]: i for i, line in enumerate(lines) if "=" in line and not line.startswith("#")}

        for k, v in key_map.items():
            if k in existing_keys:
                lines[existing_keys[k]] = f"{k}={v}"
            else:
                lines.append(f"{k}={v}")

        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
