"""
src/tui/screens/sources_modal.py — RAG Source Chunk Inspector.

Displays retrieved context chunks with source name, page, chunk index,
and content preview for the last query result.
"""
from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static
from textual.containers import Vertical, Horizontal, VerticalScroll


class SourcesModal(ModalScreen[None]):
    """Inspector modal showing retrieved RAG source chunks."""

    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close", show=True),
        Binding("q", "dismiss_modal", "Close", show=False),
    ]

    CSS = """
    SourcesModal {
        align: center middle;
    }
    #sources-dialog {
        background: #0d1117;
        border: solid #06b6d4;
        padding: 2 3;
        width: 80;
        height: 40;
    }
    #sources-title {
        color: #06b6d4;
        text-style: bold;
        text-align: center;
        margin-bottom: 2;
    }
    #sources-scroll {
        height: 1fr;
        border: solid #1e293b;
        padding: 0 1;
    }
    .src-card {
        background: #111827;
        border-left: solid #06b6d4;
        padding: 1 2;
        margin-bottom: 1;
    }
    .src-card-title {
        color: #22d3ee;
        text-style: bold;
    }
    .src-card-meta {
        color: #64748b;
        margin-top: 0;
    }
    .src-card-preview {
        color: #94a3b8;
        margin-top: 1;
    }
    #no-sources {
        color: #64748b;
        text-align: center;
        margin: 4 0;
    }
    #close-row {
        layout: horizontal;
        height: 3;
        margin-top: 1;
        align: right middle;
    }
    """

    def __init__(self, sources: list[dict]) -> None:
        super().__init__()
        self._sources = sources

    def compose(self) -> ComposeResult:
        with Vertical(id="sources-dialog"):
            yield Label(f"🔍  Retrieved Sources ({len(self._sources)} chunks)", id="sources-title")

            with VerticalScroll(id="sources-scroll"):
                if not self._sources:
                    yield Static(
                        "[dim]No sources found. Ask a question first.[/dim]",
                        id="no-sources",
                        markup=True,
                    )
                else:
                    for i, src in enumerate(self._sources, 1):
                        yield self._make_card(i, src)

            with Horizontal(id="close-row"):
                yield Button("Close", variant="default", id="btn-close", classes="btn-secondary")

    def _make_card(self, index: int, src: dict) -> Static:
        source = src.get("source", "Unknown")
        page = src.get("page", "N/A")
        chunk_idx = src.get("chunk_index", "N/A")
        preview = src.get("preview", "")
        score = src.get("score", None)

        score_str = f"  •  Score: [bold cyan]{score:.3f}[/bold cyan]" if score is not None else ""

        content = (
            f"[bold cyan]#{index}  {source}[/bold cyan]\n"
            f"[dim]Page: {page}  •  Chunk: #{chunk_idx}{score_str}[/dim]\n\n"
            f"[white]{preview}[/white]"
            + ("..." if len(src.get("preview", "")) >= 300 else "")
        )
        return Static(content, markup=True, classes="src-card")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-close")
    def close(self) -> None:
        self.dismiss(None)
