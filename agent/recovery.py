"""Phase 6 (Failure Recovery) module that diagnoses tool errors and executes honest fallbacks."""

from __future__ import annotations

import logging
import re
from typing import Optional
from urllib.parse import urlparse

from agent.executor import TaskExecutor, ToolRegistry
from agent.validation import validate_task_input
from models.schemas import (
    ErrorCategory,
    PlanTask,
    RecoveryAttempt,
    RecoveryProposal,
    SourceReference,
    StructuredError,
    TaskStatus,
    ToolExecutionRecord,
    ToolName,
    ToolResult,
)
from services.gemini_service import GeminiService
from utils.retry import is_fatal_or_rate_limit_error

_UNRECOVERABLE_CATEGORIES = {
    ErrorCategory.MISSING_API_KEY,
    ErrorCategory.INVALID_API_KEY,
    ErrorCategory.QUOTA_EXHAUSTED,
    ErrorCategory.VALIDATION_ERROR,
}

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_BOILERPLATE_PHRASES_RE = re.compile(
    r"\b("
    r"and\s+recover\s+by\s+searching\s+for|"
    r"recover\s+by\s+searching\s+for|"
    r"using\s+an?\s+alternative\s+source|"
    r"and\s+recover|"
    r"read\s+unreachable\s+webpage|"
    r"unreachable\s+(?:webpage|page|url|site)|"
    r"webpage\s+reader\s+failed|"
    r"fetch\s+(?:the\s+)?(?:webpage|page|url)|"
    r"read\s+(?:the\s+)?(?:webpage|page|url)|"
    r"open\s+(?:the\s+)?(?:webpage|page|url)|"
    r"and\s+summarize|"
    r"and\s+explain"
    r")\b",
    re.IGNORECASE,
)
_GENERIC_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "at", "by", "from",
    "with", "about", "as", "into", "via", "using", "use", "read", "fetch", "open",
    "load", "get", "summarize", "summary", "analyze", "inspect", "research", "search",
    "find", "recover", "page", "webpage", "website", "site", "url", "link", "article",
    "report", "unreachable", "failed", "invalid", "error", "alternative", "source",
    "sources", "information", "details", "www", "http", "https", "com", "org", "net",
    "io", "html", "htm", "php", "index", "blog", "post", "posts", "articles",
}


def _meaningful_tokens(text: str) -> list[str]:
    """Return deduplicated non-stopword alphanumeric tokens preserving order."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9+-]*", text or "")
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if len(low) <= 1 and not low.isdigit():
            continue
        if low in _GENERIC_STOPWORDS or low in seen:
            continue
        seen.add(low)
        out.append(tok)
    return out


_GENERIC_QUERY_WORDS = {
    "general", "generic", "latest", "news", "info", "information", "overview",
    "website", "webpage", "internet", "online", "article", "summary", "details",
    "help", "stuff", "things", "topic", "today", "current", "recent", "update", "updates",
}


def _extract_url_tokens(url: str) -> list[str]:
    """Extract meaningful topic tokens from a URL path or hostname."""
    if not url:
        return []
    parsed = urlparse(url.strip())
    path_tokens = _meaningful_tokens(parsed.path.replace("/", " ").replace("-", " ").replace("_", " "))
    host_parts = [p for p in (parsed.hostname or "").split(".") if p.lower() not in _GENERIC_STOPWORDS]
    host_tokens = [
        t for t in _meaningful_tokens(" ".join(host_parts))
        if t.lower() not in {"nonexistent", "test", "domain", "404", "example", "localhost"}
    ]
    return path_tokens or host_tokens


def extract_topic_query(
    goal: str,
    url: str = "",
    task_description: str = "",
    research_topic: str = "",
) -> str:
    """Extract the original research topic from the user's goal, URL context, and task metadata."""
    cleaned_goal = _URL_RE.sub(" ", goal or "")
    cleaned_goal = _BOILERPLATE_PHRASES_RE.sub(" ", cleaned_goal)
    cleaned_goal = re.sub(r"\s+", " ", cleaned_goal).strip(" .,:;-")

    goal_tokens = _meaningful_tokens(cleaned_goal)
    url_tokens = _extract_url_tokens(url)

    topic_tokens = _meaningful_tokens(research_topic)
    desc_cleaned = _BOILERPLATE_PHRASES_RE.sub(" ", _URL_RE.sub(" ", task_description or ""))
    desc_tokens = _meaningful_tokens(desc_cleaned)

    if goal_tokens:
        # Preserve the natural phrasing from the cleaned goal when it carries real topic words.
        candidate = " ".join(goal_tokens)
        # Enrich with URL slug terms not already present if goal is very short.
        if len(goal_tokens) < 3 and url_tokens:
            extra = [t for t in url_tokens if t.lower() not in {g.lower() for g in goal_tokens}]
            if extra:
                candidate = f"{candidate} {' '.join(extra)}"
        return candidate[:200]

    if topic_tokens and url_tokens:
        merged = list(topic_tokens)
        seen = {t.lower() for t in merged}
        for t in url_tokens:
            if t.lower() not in seen:
                merged.append(t)
                seen.add(t.lower())
        return " ".join(merged)[:200]

    if topic_tokens:
        return research_topic.strip()[:200]

    if url_tokens:
        return " ".join(url_tokens)[:200]

    if desc_tokens:
        return " ".join(desc_tokens)[:200]

    fallback = (goal or task_description or "").strip()
    return fallback[:200]


def _is_generic_or_unrelated_query(
    query: str,
    *,
    goal: str,
    url: str,
    research_topic: str,
) -> bool:
    """Return True if a proposed recovery search query is empty, generic boilerplate, or off-topic."""
    cleaned = (query or "").strip()
    if not cleaned:
        return True
    if _BOILERPLATE_PHRASES_RE.fullmatch(cleaned):
        return True
    query_tokens = _meaningful_tokens(cleaned)
    if not query_tokens:
        return True
    if all(t.lower() in _GENERIC_QUERY_WORDS for t in query_tokens):
        return True

    url_tokens = _extract_url_tokens(url)
    topic_tokens = _meaningful_tokens(research_topic)
    if url_tokens or topic_tokens:
        expected_topic = extract_topic_query(goal=goal, url=url, research_topic=research_topic)
        expected_tokens = {t.lower() for t in _meaningful_tokens(expected_topic)}
        if expected_tokens and not ({t.lower() for t in query_tokens} & expected_tokens):
            return True
    return False


class FailureRecoveryManager:
    """Captures tool failures, classifies errors, selects alternatives, and logs honest outcomes."""

    def __init__(
        self,
        registry: ToolRegistry,
        gemini_service: Optional[GeminiService] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.registry = registry
        self.gemini_service = gemini_service
        self.logger = logger or logging.getLogger("nexusai.recovery")

    def attempt_recovery(
        self,
        goal: str,
        failed_task: PlanTask,
        failed_record: ToolExecutionRecord,
        executions: list[ToolExecutionRecord],
        *,
        research_topic: str = "",
    ) -> tuple[RecoveryAttempt, Optional[ToolExecutionRecord], list[SourceReference]]:
        """Attempt recovery for a failed task; never pretend recovery succeeded if it failed."""
        error = failed_record.error or StructuredError(
            category=ErrorCategory.UNKNOWN,
            message="Unknown tool failure.",
            retryable=False,
            source=failed_record.tool_name,
        )

        self.logger.warning(
            "Phase 6: Attempting recovery for task %s (tool=%s, category=%s).",
            failed_task.task_id,
            failed_record.tool_name,
            error.category.value,
        )

        if error.category in _UNRECOVERABLE_CATEGORIES:
            attempt = RecoveryAttempt(
                task_id=failed_task.task_id,
                failed_tool=failed_record.tool_name,
                error_category=error.category,
                error_message=error.message,
                strategy="Aborted recovery due to non-recoverable credential, quota, or validation error.",
                alternative_tool=None,
                alternative_input=None,
                succeeded=False,
                outcome_message=f"Recovery skipped: {error.message}",
            )
            return attempt, None, []

        proposal = self._get_recovery_proposal(
            goal,
            failed_task,
            error,
            executions,
            failed_record=failed_record,
            research_topic=research_topic,
        )
        if not proposal.can_recover:
            attempt = RecoveryAttempt(
                task_id=failed_task.task_id,
                failed_tool=failed_record.tool_name,
                error_category=error.category,
                error_message=error.message,
                strategy=proposal.strategy_description,
                alternative_tool=None,
                alternative_input=None,
                succeeded=False,
                outcome_message="Recovery determined not feasible; failure preserved honestly.",
            )
            return attempt, None, []

        target_tool_name: Optional[ToolName] = None
        target_input: dict[str, object] = {}
        if proposal.alternative_tool is not None:
            target_tool_name = proposal.alternative_tool
            target_input = dict(proposal.alternative_input)
        elif proposal.should_retry_same_tool and error.retryable:
            target_tool_name = failed_task.required_tool
            target_input = dict(failed_task.tool_input)

        if target_tool_name is None or target_tool_name == ToolName.REPORT_GENERATION:
            attempt = RecoveryAttempt(
                task_id=failed_task.task_id,
                failed_tool=failed_record.tool_name,
                error_category=error.category,
                error_message=error.message,
                strategy=proposal.strategy_description,
                alternative_tool=None,
                alternative_input=None,
                succeeded=False,
                outcome_message="No valid alternative tool or retryable path was available.",
            )
            return attempt, None, []

        input_err = validate_task_input(target_tool_name, target_input, registry=self.registry)
        if input_err is not None:
            attempt = RecoveryAttempt(
                task_id=failed_task.task_id,
                failed_tool=failed_record.tool_name,
                error_category=error.category,
                error_message=error.message,
                strategy=proposal.strategy_description,
                alternative_tool=target_tool_name.value,
                alternative_input=target_input,
                succeeded=False,
                outcome_message=f"Recovery aborted due to invalid alternative tool input: {input_err.message}",
            )
            return attempt, None, []

        tool = self.registry.get(target_tool_name)
        if tool is None:
            attempt = RecoveryAttempt(
                task_id=failed_task.task_id,
                failed_tool=failed_record.tool_name,
                error_category=error.category,
                error_message=error.message,
                strategy=proposal.strategy_description,
                alternative_tool=target_tool_name.value,
                alternative_input=target_input,
                succeeded=False,
                outcome_message=f"Recovery tool '{target_tool_name.value}' is unavailable.",
            )
            return attempt, None, []

        recovery_result: ToolResult = tool.execute(**target_input)
        recovered_sources = TaskExecutor._extract_sources(tool.name, recovery_result)

        if recovery_result.success:
            failed_task.status = TaskStatus.RECOVERED
            recovery_record = ToolExecutionRecord(
                task_id=f"{failed_task.task_id}_recovery",
                tool_name=tool.name,
                tool_reason=f"Recovery: {proposal.strategy_description}",
                input_args=target_input,
                execution_time_seconds=recovery_result.execution_time_seconds,
                output=recovery_result.data,
                status="recovered",
                error=None,
            )
            attempt = RecoveryAttempt(
                task_id=failed_task.task_id,
                failed_tool=failed_record.tool_name,
                error_category=error.category,
                error_message=error.message,
                strategy=proposal.strategy_description,
                alternative_tool=tool.name,
                alternative_input=target_input,
                succeeded=True,
                outcome_message=(
                    f"Recovered using '{tool.name}' after '{failed_record.tool_name}' failed."
                ),
            )
            return attempt, recovery_record, recovered_sources

        # Recovery attempt itself failed: report honestly.
        failed_task.status = TaskStatus.FAILED
        rec_err = recovery_result.error or StructuredError(
            category=ErrorCategory.TOOL_EXECUTION_ERROR,
            message="Alternative tool execution also failed.",
            retryable=False,
            source=tool.name,
        )
        recovery_record = ToolExecutionRecord(
            task_id=f"{failed_task.task_id}_recovery",
            tool_name=tool.name,
            tool_reason=f"Recovery attempt: {proposal.strategy_description}",
            input_args=target_input,
            execution_time_seconds=recovery_result.execution_time_seconds,
            output=None,
            status="failed",
            error=rec_err,
        )
        attempt = RecoveryAttempt(
            task_id=failed_task.task_id,
            failed_tool=failed_record.tool_name,
            error_category=error.category,
            error_message=error.message,
            strategy=proposal.strategy_description,
            alternative_tool=tool.name,
            alternative_input=target_input,
            succeeded=False,
            outcome_message=f"Recovery via '{tool.name}' failed: {rec_err.message}",
        )
        return attempt, recovery_record, []

    def _get_recovery_proposal(
        self,
        goal: str,
        failed_task: PlanTask,
        error: StructuredError,
        executions: list[ToolExecutionRecord],
        *,
        failed_record: Optional[ToolExecutionRecord] = None,
        research_topic: str = "",
    ) -> RecoveryProposal:
        """Obtain a recovery strategy from Gemini, enforcing topic alignment and safe fallbacks."""
        failed_url = str(
            failed_task.tool_input.get("url")
            or (failed_record.input_args.get("url") if failed_record else "")
            or ""
        ).strip()
        topic_query = extract_topic_query(
            goal=goal,
            url=failed_url,
            task_description=failed_task.description,
            research_topic=research_topic,
        )

        if self.gemini_service is not None:
            try:
                proposal = self.gemini_service.propose_recovery(goal, failed_task, error, executions)
                if isinstance(proposal, RecoveryProposal):
                    return self._sanitize_proposal(
                        proposal,
                        failed_task=failed_task,
                        failed_url=failed_url,
                        topic_query=topic_query,
                        goal=goal,
                        research_topic=research_topic,
                    )
            except Exception as exc:  # noqa: BLE001 - fall back to rule-based recovery if non-auth error
                if is_fatal_or_rate_limit_error(exc):
                    raise
                self.logger.warning("Gemini recovery proposal failed (%s); checking rule-based fallback.", exc)

        # Deterministic rule-based fallback if webpage_reader fails or web_search was empty.
        if failed_task.required_tool == ToolName.WEBPAGE_READER:
            return RecoveryProposal(
                should_retry_same_tool=False,
                alternative_tool=ToolName.WEB_SEARCH,
                alternative_input={"query": topic_query, "max_results": 5},
                strategy_description=(
                    f"Webpage reader failed for '{failed_url or 'target URL'}'; extracted topic "
                    f"'{topic_query}' to search Tavily for alternative sources."
                ),
                can_recover=bool(topic_query.strip()),
            )

        if failed_task.required_tool == ToolName.WEB_SEARCH and error.retryable:
            broader_query = topic_query or goal[:150]
            return RecoveryProposal(
                should_retry_same_tool=False,
                alternative_tool=ToolName.WEB_SEARCH,
                alternative_input={"query": broader_query, "max_results": 5},
                strategy_description="Retry web search using a broader topic-aligned query.",
                can_recover=bool(broader_query.strip()),
            )

        return RecoveryProposal(
            should_retry_same_tool=False,
            alternative_tool=None,
            alternative_input={},
            strategy_description="No deterministic recovery available for this tool error.",
            can_recover=False,
        )

    @staticmethod
    def _sanitize_proposal(
        proposal: RecoveryProposal,
        *,
        failed_task: PlanTask,
        failed_url: str,
        topic_query: str,
        goal: str,
        research_topic: str,
    ) -> RecoveryProposal:
        """Ensure Gemini recovery proposals never retry broken URLs or run empty/off-topic searches."""
        if not proposal.can_recover:
            return proposal

        if failed_task.required_tool == ToolName.WEBPAGE_READER:
            # Never retry the same failing URL with webpage_reader.
            proposed_url = str(proposal.alternative_input.get("url") or "").strip()
            retrying_same_url = (
                proposal.should_retry_same_tool
                or (proposal.alternative_tool == ToolName.WEBPAGE_READER and (not proposed_url or proposed_url == failed_url))
            )
            if retrying_same_url or proposal.alternative_tool is None:
                if topic_query.strip():
                    return RecoveryProposal(
                        should_retry_same_tool=False,
                        alternative_tool=ToolName.WEB_SEARCH,
                        alternative_input={"query": topic_query, "max_results": 5},
                        strategy_description=(
                            f"Switched from failing webpage_reader to Tavily web_search for topic '{topic_query}'."
                        ),
                        can_recover=True,
                    )
                return RecoveryProposal(
                    should_retry_same_tool=False,
                    alternative_tool=None,
                    alternative_input={},
                    strategy_description="Could not determine a valid recovery search topic after webpage_reader failure.",
                    can_recover=False,
                )

            if proposal.alternative_tool == ToolName.WEB_SEARCH:
                proposed_query = str(proposal.alternative_input.get("query") or "").strip()
                if _is_generic_or_unrelated_query(
                    proposed_query,
                    goal=goal,
                    url=failed_url,
                    research_topic=research_topic,
                ) and topic_query.strip():
                    updated_input = dict(proposal.alternative_input)
                    updated_input["query"] = topic_query
                    updated_input.setdefault("max_results", 5)
                    return RecoveryProposal(
                        should_retry_same_tool=False,
                        alternative_tool=ToolName.WEB_SEARCH,
                        alternative_input=updated_input,
                        strategy_description=(
                            f"{proposal.strategy_description} (Refined query to match goal/URL topic: '{topic_query}')"
                        ),
                        can_recover=True,
                    )

        if proposal.alternative_tool == ToolName.WEB_SEARCH:
            proposed_query = str(proposal.alternative_input.get("query") or "").strip()
            if not proposed_query and topic_query.strip():
                updated_input = dict(proposal.alternative_input)
                updated_input["query"] = topic_query
                updated_input.setdefault("max_results", 5)
                return RecoveryProposal(
                    should_retry_same_tool=False,
                    alternative_tool=ToolName.WEB_SEARCH,
                    alternative_input=updated_input,
                    strategy_description=proposal.strategy_description,
                    can_recover=True,
                )

        return proposal
