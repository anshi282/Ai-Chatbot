"""
src/tui/app.py — Textual Application Root.

Mounts the MainScreen and applies the global TUI theme.
Also provides the CLI entry-point callable `launch_tui()`.
"""
from __future__ import annotations

from pathlib import Path
from textual.app import App
from textual.binding import Binding

from src.tui.screens.main_screen import MainScreen

_THEME_PATH = Path(__file__).parent / "styles" / "theme.tcss"


class AIChatbotApp(App):
    """
    Generative AI Assistant — TUI powered by Textual + LangChain + ChromaDB.

    Keyboard Shortcuts:
      Ctrl+I  → Open document ingestion dialog
      Ctrl+S  → Inspect last retrieved sources
      Ctrl+,  → Open settings (API keys, model, collection)
      Ctrl+L  → Clear chat history & memory
      Ctrl+E  → Export chat transcript to Markdown
      Ctrl+Q  → Quit
    """

    TITLE = "◈  AI Chatbot  —  RAG • ChromaDB • LangChain"
    SUB_TITLE = "Generative AI Assistant"
    CSS_PATH = _THEME_PATH
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", priority=True, show=False),
    ]

    def on_mount(self) -> None:
        self.push_screen(MainScreen())


def launch_tui() -> None:
    """Launch the TUI application."""
    AIChatbotApp().run()


if __name__ == "__main__":
    launch_tui()
