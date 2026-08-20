"""
src/tui/screens/main_screen.py — Main TUI Screen.

Layout:
  ┌──────────────────────────────────────┬────────────────────┐
  │  CHAT HISTORY (scrollable)           │  SIDEBAR           │
  │  [user bubble]                       │  [📂 Ingest]       │
  │  [assistant bubble + sources]        │  [🔍 Sources]      │
  │                                      │  [⚙ Settings]      │
  │                                      │  [🗑 Clear Chat]   │
  │                                      │──────────────────  │
  │                                      │  VectorDB Stats    │
  ├──────────────────────────────────────┤                    │
  │  [Input Box]              [Send ▶]   │                    │
  └──────────────────────────────────────┴────────────────────┘
"""
from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, Label, Static
from textual.containers import Horizontal, Vertical, VerticalScroll

from src.tui.screens.ingest_modal import IngestModal
from src.tui.screens.sources_modal import SourcesModal
from src.tui.screens.settings_modal import SettingsModal


class MessageBubble(Static):
    """A styled chat message bubble."""

    def __init__(self, role: str, content: str, timestamp: str = "") -> None:
        ts = f" [dim]{timestamp}[/dim]" if timestamp else ""
        if role == "user":
            label = f"[bold #a78bfa]▶ You[/bold #a78bfa]{ts}"
            border_style = "user-bubble"
        else:
            label = f"[bold #22d3ee]◈ Assistant[/bold #22d3ee]{ts}"
            border_style = "assistant-bubble"

        formatted = f"{label}\n{content}"
        super().__init__(formatted, markup=True, classes=f"message-bubble {border_style}")


class MainScreen(Screen):
    """Primary chat screen with sidebar controls."""

    BINDINGS = [
        Binding("ctrl+i", "open_ingest", "📂 Ingest", show=True),
        Binding("ctrl+s", "open_sources", "🔍 Sources", show=True),
        Binding("ctrl+comma", "open_settings", "⚙ Settings", show=True),
        Binding("ctrl+l", "clear_chat", "🗑 Clear", show=True),
        Binding("ctrl+q", "quit", "Quit", show=True),
        Binding("ctrl+e", "export_chat", "Export", show=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._last_sources: list[dict] = []
        self._is_thinking = False
        self._stats: dict[str, Any] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Horizontal(id="main-container"):
            # ── Chat Panel ────────────────────────────────────────────────
            with Vertical(id="chat-panel"):
                with VerticalScroll(id="chat-history"):
                    yield Static(
                        "[bold #7c3aed]◈ AI Assistant[/bold #7c3aed]  [dim]RAG • ChromaDB • LangChain[/dim]\n"
                        "[dim]──────────────────────────────────────────────[/dim]\n"
                        "[dim]Start by ingesting documents (Ctrl+I), then ask questions.[/dim]",
                        markup=True,
                        id="welcome-msg",
                        classes="message-bubble assistant-bubble",
                    )

                with Horizontal(id="chat-input-area"):
                    yield Input(
                        placeholder="Ask anything about your documents...  (Enter to send)",
                        id="chat-input",
                    )
                    yield Button("Send ▶", id="send-btn")

            # ── Sidebar ────────────────────────────────────────────────────
            with Vertical(id="sidebar"):
                yield Label("◈  Controls", classes="sidebar-section-title")
                yield Button("📂  Ingest Documents", id="btn-ingest-sidebar", classes="sidebar-btn")
                yield Button("🔍  View Sources", id="btn-sources-sidebar", classes="sidebar-btn")
                yield Button("⚙   Settings", id="btn-settings-sidebar", classes="sidebar-btn")
                yield Button("🗑   Clear Chat", id="btn-clear-sidebar", classes="sidebar-btn")
                yield Button("💾  Export Chat", id="btn-export-sidebar", classes="sidebar-btn")

                yield Label("◈  Vector Store", classes="sidebar-section-title")
                yield Static(
                    "[dim]Loading stats...[/dim]",
                    id="stats-panel",
                    markup=True,
                )

        yield Footer()

    def on_mount(self) -> None:
        """Set focus to input and load initial stats."""
        self.query_one("#chat-input", Input).focus()
        self._refresh_stats()

    # ── Message sending ───────────────────────────────────────────────────────

    @on(Input.Submitted, "#chat-input")
    @on(Button.Pressed, "#send-btn")
    def handle_send(self, event=None) -> None:
        """Handle Enter key or Send button press."""
        input_widget = self.query_one("#chat-input", Input)
        query = input_widget.value.strip()
        if not query or self._is_thinking:
            return

        input_widget.value = ""
        self._is_thinking = True
        self.query_one("#send-btn", Button).disabled = True

        # Add user bubble
        self._add_bubble("user", query)

        # Add thinking placeholder
        thinking_id = f"thinking-{id(query)}"
        placeholder = Static(
            "[bold #22d3ee]◈ Assistant[/bold #22d3ee]\n[dim blink]⠋ Thinking...[/dim blink]",
            markup=True,
            id=thinking_id,
            classes="message-bubble assistant-bubble",
        )
        self.query_one("#chat-history").mount(placeholder)
        self._scroll_to_bottom()
        self._run_rag(query, thinking_id)

    @work(thread=True)
    def _run_rag(self, query: str, thinking_id: str) -> None:
        """Run RAG query in background thread."""
        try:
            from src.core.rag_chain import get_rag_chain
            chain = get_rag_chain()
            response = chain.get_answer(query)

            self._last_sources = response.sources
            answer = response.answer or "[dim]No answer returned.[/dim]"

        except Exception as exc:
            answer = f"[red]Error:[/red] {exc}"
            self._last_sources = []

        self.app.call_from_thread(self._replace_thinking, thinking_id, answer)

    def _replace_thinking(self, thinking_id: str, answer: str) -> None:
        """Replace thinking placeholder with the real answer bubble."""
        try:
            old = self.query_one(f"#{thinking_id}")
            ts = datetime.now().strftime("%H:%M")
            new_bubble = MessageBubble("assistant", answer, ts)
            old.replace_with(new_bubble)
        except Exception:
            self._add_bubble("assistant", answer)

        self._is_thinking = False
        self.query_one("#send-btn", Button).disabled = False
        self.query_one("#chat-input", Input).focus()
        self._scroll_to_bottom()
        self._refresh_stats()

        # Notify sources available
        if self._last_sources:
            self.app.notify(
                f"{len(self._last_sources)} source(s) retrieved. Press Ctrl+S to inspect.",
                severity="information",
                timeout=4,
            )

    def _add_bubble(self, role: str, content: str) -> None:
        ts = datetime.now().strftime("%H:%M")
        bubble = MessageBubble(role, content, ts)
        self.query_one("#chat-history").mount(bubble)
        self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        history = self.query_one("#chat-history", VerticalScroll)
        history.scroll_end(animate=False)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def _refresh_stats(self) -> None:
        """Refresh vector store statistics in sidebar."""
        try:
            from src.core.vector_store import get_vector_store_manager
            vm = get_vector_store_manager()
            stats = vm.get_stats()
            self._stats = stats
            self.query_one("#stats-panel", Static).update(
                f"[dim]Collection:[/dim]  [cyan]{stats['collection']}[/cyan]\n"
                f"[dim]Chunks     :[/dim]  [bold cyan]{stats['total_chunks']}[/bold cyan]\n"
                f"[dim]Persist Dir:[/dim]  [dim]{stats['persist_dir'][:20]}...[/dim]"
            )
        except Exception:
            pass

    # ── Actions ───────────────────────────────────────────────────────────────

    def action_open_ingest(self) -> None:
        def on_close(success: bool | None) -> None:
            if success:
                self._refresh_stats()

        self.app.push_screen(IngestModal(), on_close)

    def action_open_sources(self) -> None:
        self.app.push_screen(SourcesModal(self._last_sources))

    def action_open_settings(self) -> None:
        self.app.push_screen(SettingsModal())

    def action_clear_chat(self) -> None:
        """Clear chat history and RAG memory."""
        history = self.query_one("#chat-history", VerticalScroll)
        for child in list(history.children):
            if child.id != "welcome-msg":
                child.remove()

        try:
            from src.core.rag_chain import get_rag_chain
            get_rag_chain().clear_memory()
        except Exception:
            pass

        self._last_sources = []
        self.app.notify("Chat history and memory cleared.", severity="warning")

    def action_export_chat(self) -> None:
        """Export the chat history to a markdown file."""
        try:
            history = self.query_one("#chat-history", VerticalScroll)
            lines = ["# AI Chatbot — Chat Export\n"]
            lines.append(f"_Exported at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n\n---\n")
            for child in history.children:
                if isinstance(child, (Static, MessageBubble)):
                    text = child.renderable if hasattr(child, "renderable") else str(child)
                    lines.append(str(text) + "\n\n")

            export_path = Path(f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
            export_path.write_text("\n".join(lines), encoding="utf-8")
            self.app.notify(f"Chat exported to: {export_path.name}", severity="information")
        except Exception as exc:
            self.app.notify(f"Export failed: {exc}", severity="error")

    # ── Sidebar button aliases ─────────────────────────────────────────────────

    @on(Button.Pressed, "#btn-ingest-sidebar")
    def sb_ingest(self) -> None:
        self.action_open_ingest()

    @on(Button.Pressed, "#btn-sources-sidebar")
    def sb_sources(self) -> None:
        self.action_open_sources()

    @on(Button.Pressed, "#btn-settings-sidebar")
    def sb_settings(self) -> None:
        self.action_open_settings()

    @on(Button.Pressed, "#btn-clear-sidebar")
    def sb_clear(self) -> None:
        self.action_clear_chat()

    @on(Button.Pressed, "#btn-export-sidebar")
    def sb_export(self) -> None:
        self.action_export_chat()
