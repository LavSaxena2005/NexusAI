"""Markdown and JSON report formatting and persistence utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from models.schemas import ResearchReport


class ReportGenerator:
    """Generates formatted Markdown and JSON files from a validated ResearchReport."""

    def __init__(self, outputs_dir: Path | str = Path("outputs")) -> None:
        self.outputs_dir = Path(outputs_dir)

    def to_markdown(self, report: ResearchReport) -> str:
        """Render a ResearchReport into a structured, citation-backed Markdown document."""
        lines: list[str] = [
            f"# {report.title}",
            "",
            f"*Generated at: {report.generated_at} | Model: `{report.model_used or 'N/A'}`*",
            "",
            "## 1. Research Objective",
            "",
            report.objective,
            "",
            "## 2. Execution Plan",
            "",
        ]

        if report.execution_plan:
            lines.extend(
                [
                    "| Task ID | Description | Tool | Status |",
                    "| :--- | :--- | :--- | :--- |",
                ]
            )
            for item in report.execution_plan:
                tid = item.get("task_id", "")
                desc = str(item.get("description", "")).replace("|", "\\|")
                tool = item.get("required_tool", "")
                status = item.get("status", "")
                lines.append(f"| {tid} | {desc} | `{tool}` | {status} |")
            lines.append("")
        else:
            lines.extend(["No execution plan steps recorded.", ""])

        lines.extend(["## 3. Methodology", "", report.methodology, "", "## 4. Key Findings", ""])

        if report.key_findings:
            for idx, finding in enumerate(report.key_findings, start=1):
                urls_md = (
                    " ".join(f"[Source]({url})" for url in finding.supporting_urls)
                    if finding.supporting_urls
                    else "_No external URL cited_"
                )
                lines.append(
                    f"{idx}. **{finding.finding}** *(Confidence: {finding.confidence})* — {urls_md}"
                )
            lines.append("")
        else:
            lines.extend(["No key findings recorded.", ""])

        lines.extend(["## 5. Detailed Analysis", "", report.detailed_analysis, "", "## 6. Tool Usage Summary", ""])

        if report.tool_usage_summary:
            lines.extend(
                [
                    "| Task | Tool | Status | Duration (s) | Notes |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for entry in report.tool_usage_summary:
                tid = entry.get("task_id", "")
                tname = entry.get("tool_name", "")
                status = entry.get("status", "")
                duration = entry.get("execution_time_seconds", 0.0)
                notes = str(entry.get("notes", "")).replace("|", "\\|")
                if notes and not notes.startswith("Original Error"):
                    notes = f"Original Error: {notes}"
                lines.append(f"| {tid} | `{tname}` | {status} | {duration:.2f} | {notes} |")
            # add a blank line after the table
            lines.append("")
        else:
            lines.extend(["No tool invocations recorded.", ""])

        if report.recovery_summary or report.recovery_status in ("partial", "failed"):
            lines.extend(["## Failure Recovery Summary", ""])
            if report.recovery_status_message:
                lines.append(
                    f"**Overall Recovery Status (`{report.recovery_status}`):** {report.recovery_status_message}"
                )
                lines.append("")
            lines.extend(["### Recovery Strategy", ""])

            for rec in report.recovery_summary:
                outcome_label = "Succeeded" if rec.succeeded else "Failed"
                alt = rec.alternative_tool or "none"
                alt_args = json.dumps(rec.alternative_input, ensure_ascii=False) if rec.alternative_input else "{}"
                lines.append(
                    f"- **Task {rec.task_id}** (`{rec.failed_tool}` -> `{alt}`, **{outcome_label}**): "
                    f"{rec.outcome_message}"
                )
                lines.append(f"  - Original Error (`{rec.error_category.value}`): {rec.error_message}")
                lines.append(f"  - Recovery Strategy: {rec.strategy}")
                lines.append(f"  - Alternative Tool Input: `{alt_args}`")
            lines.append("")

        lines.extend(["## 7. Source References", ""])
        if report.source_references:
            for idx, src in enumerate(report.source_references, start=1):
                score_txt = f" (score: {src.score:.2f})" if src.score is not None else ""
                lines.append(f"{idx}. [{src.title or src.url}]({src.url}){score_txt}")
            lines.append("")
        else:
            lines.extend(["No external sources retrieved.", ""])

        lines.extend(["## 8. Limitations", ""])
        if report.limitations:
            for lim in report.limitations:
                lines.append(f"- {lim}")
            lines.append("")
        else:
            lines.extend(["- No specific limitations noted.", ""])

        lines.extend(["## 9. Conclusion", "", report.conclusion, ""])
        return "\n".join(lines)

    def to_json(self, report: ResearchReport) -> str:
        """Serialize a ResearchReport into pretty-printed JSON."""
        return json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)

    def save_report(
        self,
        report: ResearchReport,
        timestamp: str | None = None,
    ) -> tuple[Path, Path]:
        """Save both Markdown and JSON versions of the report and return their paths."""
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        md_path = self.outputs_dir / f"report_{stamp}.md"
        json_path = self.outputs_dir / f"report_{stamp}.json"

        md_path.write_text(self.to_markdown(report), encoding="utf-8")
        json_path.write_text(self.to_json(report), encoding="utf-8")
        return md_path, json_path
