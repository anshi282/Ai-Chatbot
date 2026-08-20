"""
main.py — CLI Entrypoint for the AI Chatbot.

Usage:
  python main.py              → Launch TUI (default)
  python main.py --tui        → Launch interactive TUI
  python main.py --server     → Launch REST API server
  python main.py --ingest <path>  → Ingest documents (headless)
  python main.py --query "..."    → One-shot query (headless)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        handlers=[
            logging.FileHandler("chatbot.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def cmd_tui(args: argparse.Namespace) -> None:
    """Launch the interactive TUI."""
    setup_logging(args.verbose)
    from src.tui.app import launch_tui
    launch_tui()


def cmd_server(args: argparse.Namespace) -> None:
    """Launch the FastAPI REST server."""
    setup_logging(args.verbose)
    from src.api.server import launch_server
    launch_server()


def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest documents from a path (headless)."""
    setup_logging(args.verbose)
    import io
    from rich.console import Console
    from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn
    from src.core.document_loader import ingest_path
    from src.core.vector_store import get_vector_store_manager

    # Force UTF-8 output on Windows to support Rich formatting
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    console = Console(file=sys.stdout)
    path = Path(args.path)
    if not path.exists():
        console.print(f"[red]Error:[/red] Path not found: {path}")
        sys.exit(1)

    console.print(f"\n[bold #7c3aed]>>> AI Chatbot -- Document Ingestion[/bold #7c3aed]")
    console.print(f"[dim]Path: {path.resolve()}[/dim]\n")

    with Progress(
        TextColumn("[bold #7c3aed]{task.description}[/bold #7c3aed]"),
        BarColumn(bar_width=40, style="#7c3aed"),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Loading & chunking documents...", total=100)
        chunks, stats = ingest_path(path)
        progress.update(task, advance=50)

        progress.update(task, description="Embedding & indexing into ChromaDB...")
        vm = get_vector_store_manager()
        vm.add_documents(chunks)
        progress.update(task, completed=100)

    console.print("\n[green]>>> Ingestion complete![/green]")
    console.print(f"  Files loaded   : [bold]{stats['files_loaded']}[/bold]")
    console.print(f"  Raw pages      : [bold]{stats['raw_pages']}[/bold]")
    console.print(f"  Chunks indexed : [bold cyan]{stats['total_chunks']}[/bold cyan]")
    console.print(f"  Collection     : [bold cyan]{vm.collection_name}[/bold cyan]")
    console.print(f"\n[dim]Run [bold]python main.py tui[/bold] to start chatting.[/dim]\n")



def cmd_query(args: argparse.Namespace) -> None:
    """One-shot query (headless, for scripting/testing)."""
    setup_logging(args.verbose)
    from rich.console import Console
    from rich.markdown import Markdown
    from src.core.rag_chain import get_rag_chain

    console = Console(force_terminal=True, highlight=False)
    query = args.query

    console.print(f"\n[bold #7c3aed]* AI Chatbot -- Query[/bold #7c3aed]")
    console.print(f"[bold #a78bfa]> You:[/bold #a78bfa] {query}\n")

    with console.status("[#22d3ee]Retrieving context and generating answer...[/#22d3ee]"):
        chain = get_rag_chain()
        response = chain.get_answer(query)

    console.print(f"[bold #22d3ee]> Assistant:[/bold #22d3ee]")
    console.print(Markdown(response.answer))

    if response.sources:
        console.print(f"\n[dim]── Sources ({len(response.sources)}) ────────────────────[/dim]")
        for i, src in enumerate(response.sources, 1):
            console.print(
                f"  [cyan]#{i}[/cyan] {src['source']}  "
                f"[dim]Page {src['page']}  Chunk #{src['chunk_index']}[/dim]"
            )
    console.print()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ai-chatbot",
        description=(
            "Generative AI Assistant -- RAG + LangChain + ChromaDB\n"
            "A domain-specific conversational AI with semantic document retrieval."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose debug logging."
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # TUI command
    tui_parser = subparsers.add_parser("tui", help="Launch the interactive TUI (default).")

    # Server command
    server_parser = subparsers.add_parser("server", help="Launch the FastAPI REST API server.")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into ChromaDB (headless).")
    ingest_parser.add_argument("path", help="File or directory path to ingest.")

    # Query command
    query_parser = subparsers.add_parser("query", help="One-shot RAG query (headless).")
    query_parser.add_argument("query", help="The question to ask.")

    args = parser.parse_args()

    # Default to TUI if no subcommand given
    if args.command is None or args.command == "tui":
        cmd_tui(args)
    elif args.command == "server":
        cmd_server(args)
    elif args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
