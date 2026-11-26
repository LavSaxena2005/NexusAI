"""Command-line entrypoint for NexusAI – Autonomous Research Agent."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from agent.controller import ResearchController
from config import load_config


def _print_event(event_type: str, payload: dict[str, Any]) -> None:
    """Stream concise progress updates to stdout during CLI execution."""
    if event_type == "phase":
        print(f"\n[{payload['phase']}] {payload['detail']}")
    elif event_type == "plan":
        plan = payload["plan"]
        print("Execution Plan:")
        for task in plan.tasks:
            print(f"  - {task.task_id} ({task.required_tool.value}): {task.description}")
    elif event_type == "execution":
        rec = payload["record"]
        print(f"  -> {rec.task_id} [{rec.tool_name}] {rec.status} ({rec.execution_time_seconds:.2f}s)")
        if rec.error:
            print(f"     Error [{rec.error.category.value}]: {rec.error.message}")
    elif event_type == "recovery":
        att = payload["attempt"]
        state = "SUCCEEDED" if att.succeeded else "FAILED"
        print(f"  -> Recovery for {att.task_id}: {state} — {att.outcome_message}")
    elif event_type == "evaluation":
        ev = payload["evaluation"]
        print(f"  -> Evaluation sufficient={ev.is_sufficient} | sources={ev.source_count} | {ev.reasoning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nexusai",
        description="NexusAI – Autonomous Research Agent CLI",
    )
    parser.add_argument(
        "goal",
        nargs="?",
        help="High-level research goal to investigate.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write Markdown/JSON reports into outputs/.",
    )
    args = parser.parse_args(argv)

    config = load_config()
    validation = config.validate_credentials()
    if not validation.is_valid:
        print(f"Configuration error: {validation.message}", file=sys.stderr)
        return 1

    goal = (args.goal or "").strip()
    if not goal:
        try:
            goal = input("Enter research goal: ").strip()
        except EOFError:
            goal = ""

    if not goal:
        print("Error: Research goal cannot be empty.", file=sys.stderr)
        return 1

    controller = ResearchController(config=config)
    result = controller.run(goal, save_outputs=not args.no_save, on_event=_print_event)

    if result.status != "completed" or result.report is None:
        err_msg = result.error.message if result.error else "Unknown error."
        print(f"\nRun failed: {err_msg}", file=sys.stderr)
        return 1

    print("\n" + "=" * 72)
    print(f"Report Title: {result.report.title}")
    print(f"Sources Cited: {len(result.report.source_references)}")
    if result.markdown_path and result.json_path:
        print(f"Saved Markdown: {result.markdown_path}")
        print(f"Saved JSON:     {result.json_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
