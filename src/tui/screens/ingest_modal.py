"""
src/tui/screens/ingest_modal.py — Document Ingestion Modal.

Allows users to type a file or folder path, then shows ingestion progress
and a summary of chunks added to ChromaDB.
"""
from __future__ import annotations

from pathlib import Path
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, ProgressBar, Static
from textual.containers import Vertical, Horizontal


class IngestModal(ModalScreen[bool]):
    """Modal dialog for document ingestion."""

    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close", show=True),
    ]

    CSS = """
    IngestModal {
        align: center middle;
    }
    #ingest-dialog {
        background: #0d1117;
        border: solid #7c3aed;
        padding: 2 3;
        width: 70;
        height: auto;
        max-height: 36;
    }
    #ingest-title {
        color: #7c3aed;
        text-style: bold;
        text-align: center;
        margin-bottom: 2;
    }
    #path-label { color: #94a3b8; margin-bottom: 0; }
    #path-input {
        width: 1fr;
        background: #111827;
        color: #e2e8f0;
        border: solid #2d3748;
        padding: 0 1;
        height: 3;
        margin-bottom: 1;
    }
    #path-input:focus { border: solid #7c3aed; }
    #status-area {
        height: auto;
        min-height: 4;
        padding: 1;
        background: #111827;
        color: #94a3b8;
        margin-bottom: 1;
    }
    #ingest-progress { margin-top: 1; }
    #btn-row {
        layout: horizontal;
        height: 3;
        margin-top: 1;
        align: right middle;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._ingesting = False

    def compose(self) -> ComposeResult:
        with Vertical(id="ingest-dialog"):
            yield Label("📂  Document Ingestion", id="ingest-title")
            yield Label("File or folder path:", id="path-label")
            yield Input(
                placeholder="e.g. ./sample_data  or  C:/docs/manual.pdf",
                id="path-input",
            )
            yield Static(
                "[dim]Enter a path and click Ingest to embed documents into ChromaDB.[/dim]",
                id="status-area",
                markup=True,
            )
            yield ProgressBar(total=100, id="ingest-progress", show_eta=False)
            with Horizontal(id="btn-row"):
                yield Button("Cancel", variant="default", id="btn-cancel", classes="btn-secondary")
                yield Button("Ingest ▶", variant="primary", id="btn-ingest", classes="btn-primary")

    def action_dismiss_modal(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-cancel")
    def cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-ingest")
    def start_ingest(self) -> None:
        if self._ingesting:
            return
        path_str = self.query_one("#path-input", Input).value.strip()
        if not path_str:
            self._set_status("[red]Please enter a file or folder path.[/red]")
            return
        path = Path(path_str)
        if not path.exists():
            self._set_status(f"[red]Path not found:[/red] {path_str}")
            return
        self._ingesting = True
        self.query_one("#btn-ingest", Button).disabled = True
        self._do_ingest(path)

    @work(thread=True)
    def _do_ingest(self, path: Path) -> None:
        """Run ingestion in a background thread."""
        from src.core.document_loader import ingest_path
        from src.core.vector_store import get_vector_store_manager

        try:
            self.app.call_from_thread(
                self._set_status,
                f"[cyan]Loading documents from:[/cyan] {path.name}\n[dim]Please wait...[/dim]",
            )
            self.app.call_from_thread(
                self.query_one("#ingest-progress", ProgressBar).update, progress=25
            )

            chunks, stats = ingest_path(path)

            self.app.call_from_thread(
                self._set_status,
                f"[cyan]Embedding {stats['total_chunks']} chunks...[/cyan]",
            )
            self.app.call_from_thread(
                self.query_one("#ingest-progress", ProgressBar).update, progress=60
            )

            vm = get_vector_store_manager()
            vm.add_documents(chunks)

            self.app.call_from_thread(
                self.query_one("#ingest-progress", ProgressBar).update, progress=100
            )

            summary = (
                f"[green]✓ Ingestion complete![/green]\n\n"
                f"  Files loaded   : [bold]{stats['files_loaded']}[/bold]\n"
                f"  Raw pages      : [bold]{stats['raw_pages']}[/bold]\n"
                f"  Chunks indexed : [bold]{stats['total_chunks']}[/bold]\n"
                f"  Chunk size     : [bold]{stats['chunk_size']}[/bold] chars "
                f"(overlap {stats['chunk_overlap']})"
            )
            self.app.call_from_thread(self._set_status, summary)
            self.app.call_from_thread(self._finish_ingest, True)

        except Exception as exc:
            self.app.call_from_thread(
                self._set_status, f"[red]Error during ingestion:[/red]\n{exc}"
            )
            self.app.call_from_thread(self._finish_ingest, False)

    def _set_status(self, text: str) -> None:
        self.query_one("#status-area", Static).update(text)

    def _finish_ingest(self, success: bool) -> None:
        self._ingesting = False
        self.query_one("#btn-ingest", Button).disabled = False
        if success:
            # Show success notification and auto-close after a short delay
            self.app.notify("Documents ingested successfully! ✓", severity="information")
            self.dismiss(True)
