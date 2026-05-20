"""CLI entry point for AutonomousAgent.

Provides commands for running workflows, inspecting state, viewing execution
history, and displaying system statistics.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

app = typer.Typer(
    name="autonomous-agent",
    help="Multi-agent AI workflow automation engine",
    no_args_is_help=True,
)
console = Console()


def _run_async(coro):
    """Run an async function from synchronous CLI context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


@app.command()
def run(
    workflow: str = typer.Argument(..., help="Path to workflow YAML file"),
    variables: Optional[str] = typer.Option(
        None, "--var", "-v", help="Variables as key=value pairs (repeatable)"
    ),
    parallel: int = typer.Option(5, "--parallel", "-p", help="Max parallel steps"),
    retries: int = typer.Option(3, "--retries", "-r", help="Max retries per step"),
    dry_run: bool = typer.Option(False, "--dry-run", "-d", help="Parse without executing"),
    verbose: bool = typer.Option(False, "--verbose", help="Enable verbose output"),
) -> None:
    """Run a workflow from a YAML definition file."""
    from src.orchestrator import Orchestrator

    workflow_path = Path(workflow)
    if not workflow_path.exists():
        console.print(f"[red]Error: Workflow file not found: {workflow}[/red]")
        raise typer.Exit(1)

    # Parse variables
    var_dict = {}
    if variables:
        for pair in variables.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                var_dict[k.strip()] = v.strip()

    async def _execute():
        orchestrator = Orchestrator(
            max_parallel=parallel,
            max_retries=retries,
        )
        await orchestrator.initialize()

        try:
            if dry_run:
                console.print("[yellow]Dry run mode — parsing only[/yellow]")
                from src.agents.workflow_parser import WorkflowParserAgent
                result = await orchestrator.parser.execute({
                    "file_path": str(workflow_path),
                    "validate": True,
                })
                _display_parse_result(result)
            else:
                console.print(f"[bold blue]Running workflow: {workflow}[/bold blue]")
                with console.status("[bold green]Executing workflow..."):
                    result = await orchestrator.run_workflow(
                        workflow_path=str(workflow_path),
                        variables=var_dict,
                    )
                _display_execution_result(result, verbose)
        finally:
            await orchestrator.shutdown()

    _run_async(_execute())


@app.command()
def inspect(
    workflow_id: str = typer.Argument(..., help="Workflow execution ID to inspect"),
) -> None:
    """Inspect a running or completed workflow execution."""
    from src.orchestrator import Orchestrator

    async def _inspect():
        orchestrator = Orchestrator()
        await orchestrator.initialize()
        try:
            result = await orchestrator.inspect_workflow(workflow_id)
            _display_inspect_result(result)
        finally:
            await orchestrator.shutdown()

    _run_async(_inspect())


@app.command()
def history(
    limit: int = typer.Option(10, "--limit", "-n", help="Number of records to show"),
) -> None:
    """Show workflow execution history."""
    from src.orchestrator import Orchestrator

    async def _history():
        orchestrator = Orchestrator()
        await orchestrator.initialize()
        try:
            records = orchestrator.get_execution_history()
            _display_history(records[-limit:])
        finally:
            await orchestrator.shutdown()

    _run_async(_history())


@app.command()
def stats() -> None:
    """Display system statistics and agent health."""
    from src.orchestrator import Orchestrator

    async def _stats():
        orchestrator = Orchestrator()
        await orchestrator.initialize()
        try:
            data = orchestrator.get_stats()
            _display_stats(data)
        finally:
            await orchestrator.shutdown()

    _run_async(_stats())


def _display_parse_result(result: dict) -> None:
    """Display workflow parse results."""
    dag_info = result.get("dag", {})
    tree = Tree(f"[bold]{result.get('workflow_name', 'Workflow')}[/bold]")
    tree.add(f"ID: {result.get('workflow_id', 'N/A')}")
    tree.add(f"Steps: {result.get('step_count', 0)}")
    dag_branch = tree.add("DAG")
    dag_branch.add(f"Nodes: {dag_info.get('nodes', 0)}")
    dag_branch.add(f"Roots: {dag_info.get('roots', [])}")
    dag_branch.add(f"Leaves: {dag_info.get('leaves', [])}")
    dag_branch.add(f"Layers: {len(dag_info.get('layers', []))}")
    dag_branch.add(f"Has Cycle: {dag_info.get('has_cycle', False)}")

    errors = result.get("validation_errors", [])
    if errors:
        err_branch = tree.add("[red]Validation Errors[/red]")
        for e in errors:
            err_branch.add(f"[red]{e}[/red]")
    else:
        tree.add("[green]✓ No validation errors[/green]")

    console.print(Panel(tree, title="Workflow Parse Result"))


def _display_execution_result(result: dict, verbose: bool = False) -> None:
    """Display workflow execution results."""
    status = result.get("status", "unknown")
    color = "green" if status == "completed" else "red"

    table = Table(title="Workflow Execution Result")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Workflow", result.get("workflow_name", "N/A"))
    table.add_row("ID", result.get("workflow_id", "N/A"))
    table.add_row("Status", f"[{color}]{status}[/{color}]")
    table.add_row("Duration", f"{result.get('duration_seconds', 0):.2f}s")
    table.add_row("Steps", str(result.get("step_count", 0)))

    exec_results = result.get("results", {})
    table.add_row("Completed Steps", str(exec_results.get("completed_steps", 0)))
    table.add_row("Failed Steps", str(exec_results.get("failed_steps", 0)))

    console.print(table)

    if verbose and "summary" in result:
        summary = result["summary"]
        console.print(Panel(str(summary), title="Execution Summary"))


def _display_inspect_result(data: dict) -> None:
    """Display workflow inspection data."""
    tree = Tree(f"[bold]Workflow: {data.get('workflow_id', 'N/A')}[/bold]")

    info = data.get("info", {})
    if info:
        info_branch = tree.add("Info")
        for k, v in info.items():
            info_branch.add(f"{k}: {v}")

    state = data.get("state", {})
    if state.get("success"):
        tree.add(f"State Keys: {len(state.get('state', {}))}")

    checkpoints = data.get("checkpoints", {})
    if checkpoints.get("success"):
        tree.add(f"Checkpoints: {checkpoints.get('count', 0)}")

    console.print(Panel(tree, title="Workflow Inspection"))


def _display_history(records: list) -> None:
    """Display execution history table."""
    if not records:
        console.print("[dim]No execution history found[/dim]")
        return

    table = Table(title="Execution History")
    table.add_column("Workflow", style="bold")
    table.add_column("ID")
    table.add_column("Status")
    table.add_column("Duration")
    table.add_column("Steps")

    for rec in records:
        status = rec.get("status", "unknown")
        color = "green" if status == "completed" else "red"
        table.add_row(
            rec.get("workflow_name", "N/A"),
            rec.get("workflow_id", "N/A")[:8],
            f"[{color}]{status}[/{color}]",
            f"{rec.get('duration_seconds', 0):.2f}s",
            str(rec.get("step_count", 0)),
        )

    console.print(table)


def _display_stats(data: dict) -> None:
    """Display system statistics."""
    table = Table(title="System Statistics")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Total Executions", str(data.get("total_executions", 0)))
    table.add_row("Successful", str(data.get("successful_executions", 0)))
    table.add_row("Failed", str(data.get("failed_executions", 0)))
    table.add_row("Active Workflows", str(data.get("active_workflows", 0)))
    console.print(table)

    agent_stats = data.get("agent_stats", {})
    if agent_stats:
        at = Table(title="Agent Health")
        at.add_column("Agent", style="bold")
        at.add_column("Status")
        at.add_column("Tasks Done")
        at.add_column("Failed")
        at.add_column("Error Rate")
        for name, stats in agent_stats.items():
            at.add_row(
                name,
                stats.get("status", "N/A"),
                str(stats.get("tasks_completed", 0)),
                str(stats.get("tasks_failed", 0)),
                f"{stats.get('error_rate', 0):.1%}",
            )
        console.print(at)


if __name__ == "__main__":
    app()
