"""CLI application for DuiZhang - commands and REPL."""

import argparse
import datetime
import json
import sys
from typing import List, Optional

from rich.console import Console
from rich.table import Table

from .core.config import Config
from .core.constants import APP_NAME, APP_VERSION, DIRECTIONS
from .core.ollama_client import OllamaClient
from .evaluator.evaluator import CoupletEvaluator
from .pdf_rag.pipeline import PDFRAGPipeline

console = Console()


def cli_main(args: Optional[List[str]] = None, config: Optional[Config] = None):
    """Main CLI application with subcommands."""
    config = config or Config()
    config.ensure_directories()

    parser = argparse.ArgumentParser(prog="duizhang", description=f"{APP_NAME} CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    _add_eval_parser(subparsers)
    _add_pdf_parser(subparsers)
    _add_kb_parser(subparsers)
    _add_config_parser(subparsers)
    _add_models_parser(subparsers)
    _add_run_parser(subparsers)

    parsed = parser.parse_args(args)

    if not parsed.command:
        parser.print_help()
        return

    commands = {
        "eval": cmd_eval,
        "pdf": cmd_pdf,
        "kb": cmd_kb,
        "config": cmd_config,
        "models": cmd_models,
        "run": cmd_run,
    }

    handler = commands.get(parsed.command)
    if handler:
        handler(parsed, config)


def _add_eval_parser(subparsers):
    p = subparsers.add_parser("eval", help="Evaluate LLM couplet generation")
    p.add_argument("--model", type=str, required=True, help="Model name (comma-separated for multiple)")
    p.add_argument("--samples", type=int, default=10, help="Number of samples")
    p.add_argument("--direction", type=str, default="mixed", choices=DIRECTIONS)
    p.add_argument("--max-samples", type=int, default=1000, help="Max dataset pairs to load")


def _add_pdf_parser(subparsers):
    p = subparsers.add_parser("pdf", help="Process PDF documents")
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--force-regenerate", action="store_true")
    p.add_argument("--force-report", action="store_true")


def _add_kb_parser(subparsers):
    p = subparsers.add_parser("kb", help="Knowledge base operations")
    p.add_argument("action", choices=["list", "search"], help="KB action")
    p.add_argument("--query", type=str, help="Search query")


def _add_config_parser(subparsers):
    p = subparsers.add_parser("config", help="Configuration management")
    p.add_argument("action", choices=["get", "set", "show"], help="Config action")
    p.add_argument("--key", type=str, help="Config key")
    p.add_argument("--value", type=str, help="Config value")


def _add_models_parser(subparsers):
    subparsers.add_parser("models", help="List available Ollama models")


def _add_run_parser(subparsers):
    p = subparsers.add_parser("run", help="Run a quick couplet generation")
    p.add_argument("--model", type=str, required=True, help="Model name")
    p.add_argument("--input", type=str, required=True, help="Input couplet line")
    p.add_argument("--direction", type=str, default="first_to_second", choices=["first_to_second", "second_to_first"])


def cmd_eval(args, config: Config):
    """Run couplet evaluation."""
    config.evaluation.max_samples = args.max_samples
    evaluator = CoupletEvaluator(config)

    if not evaluator.couplet_pairs:
        console.print("[red]No valid couplet pairs found. Please check data/couplet/in.txt and out.txt.[/red]")
        return

    models = [m.strip() for m in args.model.split(",")]
    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

    for model in models:
        console.print(f"\n[bold blue]Evaluating: {model}[/bold blue]")
        evaluator.current_model = model
        result = evaluator.generate_and_evaluate(model, args.samples, args.direction)
        if result:
            evaluator.save_results(timestamp)

    evaluator.visualize(models, timestamp)
    console.print("\n[bold green]Evaluation completed![/bold green]")


def cmd_pdf(args, config: Config):
    """Process PDF documents."""
    pipeline = PDFRAGPipeline(config)
    pipeline.run(
        force_rebuild=args.force_rebuild,
        force_regenerate=args.force_regenerate,
        force_report=args.force_report,
    )


def cmd_kb(args, config: Config):
    """Knowledge base operations."""
    from .core.kb_builder import KnowledgeBaseBuilder
    kb = KnowledgeBaseBuilder(config)

    if args.action == "list":
        mapping_file = config.paths.kb_dir + "/filename_mapping.json"
        import os
        if os.path.exists(mapping_file):
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            table = Table(title="Knowledge Bases")
            table.add_column("ID", style="cyan")
            table.add_column("Name", style="green")
            for kb_id, name in mapping.items():
                table.add_row(kb_id, name)
            console.print(table)
        else:
            console.print("[yellow]No knowledge bases found.[/yellow]")

    elif args.action == "search":
        if not args.query:
            console.print("[red]Please provide a search query with --query[/red]")
            return
        console.print(f"[yellow]Search not yet implemented for query: {args.query}[/yellow]")


def cmd_config(args, config: Config):
    """Configuration management."""
    if args.action == "show":
        table = Table(title="Configuration")
        table.add_column("Section", style="cyan")
        table.add_column("Key", style="green")
        table.add_column("Value", style="yellow")
        table.add_row("ollama", "base_url", config.ollama.base_url)
        table.add_row("ollama", "chat_model", config.ollama.chat_model)
        table.add_row("ollama", "embed_model", config.ollama.embed_model)
        table.add_row("pdf_rag", "chunk_size", str(config.pdf_rag.chunk_size))
        table.add_row("pdf_rag", "chunk_overlap", str(config.pdf_rag.chunk_overlap))
        table.add_row("evaluation", "max_samples", str(config.evaluation.max_samples))
        table.add_row("evaluation", "eval_samples", str(config.evaluation.eval_samples))
        console.print(table)

    elif args.action == "get":
        if not args.key:
            console.print("[red]Please provide a key with --key[/red]")
            return
        console.print(f"[yellow]{args.key}[/yellow]")

    elif args.action == "set":
        if not args.key or not args.value:
            console.print("[red]Please provide --key and --value[/red]")
            return
        config.save()
        console.print(f"[green]Config saved.[/green]")


def cmd_models(args, config: Config):
    """List available Ollama models."""
    client = OllamaClient(config.ollama.base_url)
    try:
        models = client.list_models()
        if models:
            table = Table(title="Available Ollama Models")
            table.add_column("#", style="cyan")
            table.add_column("Model", style="green")
            for i, model in enumerate(models, 1):
                table.add_row(str(i), model)
            console.print(table)
        else:
            console.print("[yellow]No models found. Run 'ollama pull qwen2.5:7b' to download a model.[/yellow]")
    except Exception as e:
        console.print(f"[red]Failed to connect to Ollama: {e}[/red]")


def cmd_run(args, config: Config):
    """Run a quick couplet generation."""
    import ollama
    direction = args.direction
    if direction == "first_to_second":
        prompt = f"你是中国古代对联专家。请根据给定的上联创作一个工整的下联。上联：{args.input}"
    else:
        prompt = f"你是中国古代对联专家。请根据给定的下联创作一个工整的上联。下联：{args.input}"

    console.print(f"[bold blue]Model:[/bold blue] {args.model}")
    console.print(f"[bold blue]Input:[/bold blue] {args.input}")
    console.print(f"[bold blue]Direction:[/bold blue] {direction}")
    console.print("\n[bold]Generating...[/bold]\n")

    try:
        response = ollama.chat(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": config.evaluation.gen_temperature},
            stream=False,
        )
        generated = response["message"]["content"].strip()
        console.print(f"[bold green]Generated:[/bold green] {generated}")
    except Exception as e:
        console.print(f"[red]Generation failed: {e}[/red]")
