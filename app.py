
"""NexusAI - Premium dark Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import streamlit as st

from agent.controller import ResearchController
from config import AppConfig, load_config
from models.schemas import (
    AgentRunResult,
    ErrorCategory,
    EvaluationResult,
    RecoveryAttempt,
    ResearchPlan,
    StructuredError,
    ToolExecutionRecord,
)
from utils.report_generator import ReportGenerator


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="NexusAI | Autonomous Research",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# PREMIUM DARK THEME
# ---------------------------------------------------------

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(101, 62, 180, .16), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(30, 110, 200, .12), transparent 35%),
        #080b14;
    color: #edf0ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

section[data-testid="stSidebar"] {
    background: #0d1220;
    border-right: 1px solid rgba(145, 155, 190, .15);
}

section[data-testid="stSidebar"] * {
    color: #e6e9f5;
}

h1, h2, h3 {
    color: #f4f5ff !important;
    font-weight: 750 !important;
}

p, label, .stMarkdown {
    color: #b8c0d8;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #151c30, #101626);
    border: 1px solid rgba(147, 132, 255, .22);
    padding: 20px;
    border-radius: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #aab5d0;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
}

.stButton > button {
    background: linear-gradient(110deg, #7048ed, #3679e9);
    color: white;
    border: 0;
    border-radius: 11px;
    min-height: 45px;
    font-weight: 700;
    transition: .2s ease;
}

.stButton > button:hover {
    border: 1px solid #a99aff;
    box-shadow: 0 0 22px rgba(112, 72, 237, .35);
    color: white;
}

.stButton > button:disabled {
    background: #30364a;
    color: #929bb1;
}

.stTextArea textarea, .stTextInput input {
    background: #11192a !important;
    color: #f2f4ff !important;
    border: 1px solid #303b5b !important;
    border-radius: 12px !important;
}

div[data-testid="stExpander"] {
    background: #111827;
    border: 1px solid rgba(140, 150, 190, .18);
    border-radius: 12px;
}

div[data-baseweb="select"] > div {
    background: #11192a;
    border-color: #303b5b;
    border-radius: 10px;
}

hr {
    border-color: rgba(145, 155, 190, .16);
}

.nexus-hero {
    background: linear-gradient(120deg, rgba(112,72,237,.22), rgba(43,119,220,.13));
    border: 1px solid rgba(147,132,255,.28);
    border-radius: 22px;
    padding: 28px;
    margin-bottom: 22px;
}

.nexus-brand {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -.7px;
    color: #ffffff;
}

.nexus-gradient {
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.nexus-caption {
    color: #aab5d0;
    font-size: 14px;
}

.nexus-card {
    background: linear-gradient(145deg, #151c30, #101626);
    border: 1px solid rgba(147, 132, 255, .20);
    border-radius: 16px;
    padding: 20px;
    min-height: 115px;
}

.nexus-card-title {
    color: #9eabc8;
    font-size: 13px;
}

.nexus-card-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.nexus-section {
    color: #a78bfa;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 7px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------
# SCENARIO PRESETS
# ---------------------------------------------------------

SCENARIO_PRESETS = {
    "Custom Goal": "",
    "Agentic AI Trends": (
        "Research the latest developments in Agentic AI "
        "and identify five important trends."
    ),
    "Cloud Hosting Cost Analysis": (
        "Research three cloud hosting pricing options and "
        "calculate the approximate monthly cost."
    ),
    "Failure Recovery Demonstration": (
        "Read https://nonexistent-nexusai-test-domain-404.invalid/research-report "
        "and recover by searching for the latest open-source LLM agent benchmarks."
    ),
}


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

def init_session_state() -> None:
    defaults = {
        "goal_input": "",
        "last_preset": "Custom Goal",
        "last_result": None,
        "live_plan": None,
        "live_executions": [],
        "live_evaluations": [],
        "live_recoveries": [],
        "last_phase": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def format_rate_limit_message(error: StructuredError) -> str:
    """Build a clear message for Gemini API rate-limit errors."""

    wait_hint = (
        f" Please wait about **{error.retry_after_seconds:.0f}s** before retrying."
        if error.retry_after_seconds is not None
        else " Please wait briefly before retrying."
    )

    return (
        f"**Gemini API rate limit reached (HTTP 429).**{wait_hint} "
        "Retries stopped safely after reaching the configured retry limit "
        "so API quotas are not bypassed. "
        "Your research goal and any completed steps/sources have been "
        "preserved—use **Retry Preserved Run** when ready."
    )


def render_section_title(title: str, subtitle: str = "") -> None:
    st.markdown(f"### {title}")

    if subtitle:
        st.caption(subtitle)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

def render_sidebar(
    config: AppConfig,
    controller: ResearchController,
) -> None:

    with st.sidebar:

        st.markdown(
            '<div class="nexus-brand">🔬 Nexus<span class="nexus-gradient">AI</span></div>',
            unsafe_allow_html=True,
        )

        st.caption("AUTONOMOUS RESEARCH PLATFORM")
        st.divider()

        st.markdown("### Navigation")
        st.caption("Use the workspace tabs to navigate the dashboard.")

        status = config.get_public_status()

        st.divider()
        st.markdown("### System Status")

        if status["is_ready"]:
            st.success("System credentials configured")
        else:
            st.warning("Some API credentials are missing")

        st.markdown(
            f"""
- Gemini: **{'Connected' if status['gemini_configured'] else 'Missing'}**
- Tavily: **{'Connected' if status['tavily_configured'] else 'Missing'}**
- Model: `{status['gemini_model']}`
- Max retries: `{status['max_retries']}`
- Follow-up iterations: `{status['max_additional_iterations']}`
"""
        )

        st.divider()
        st.markdown("### Available Tools")

        for tool in controller.registry.list_tools():
            with st.expander(tool["name"]):
                st.caption(tool["description"])

        st.divider()
        st.caption("NexusAI | Autonomous Research Agent")
        st.caption("Powered by Gemini + Tavily")


# ---------------------------------------------------------
# PLAN
# ---------------------------------------------------------

def render_plan(
    plan: ResearchPlan | None,
    current_task_id: str | None = None,
) -> None:

    render_section_title(
        "Execution Plan",
        "Dynamic tasks generated by the research agent.",
    )

    if not plan or not plan.tasks:
        st.info("Your research plan will appear here after execution begins.")
        return

    if current_task_id:
        st.info(f"Currently executing: **{current_task_id}**")

    rows = []

    for task in plan.tasks:
        rows.append(
            {
                "Task": task.task_id,
                "Description": task.description,
                "Tool": task.required_tool.value,
                "Status": task.status.value.upper(),
                "Reason": task.tool_reason,
            }
        )

    st.dataframe(rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# EXECUTIONS
# ---------------------------------------------------------

def render_executions(
    executions: list[ToolExecutionRecord],
) -> None:

    render_section_title(
        "Live Tool Execution",
        "Actual execution records from your agent.",
    )

    if not executions:
        st.info("No tool executions recorded yet.")
        return

    for rec in executions:

        success = rec.status in ("completed", "recovered")
        icon = "✅" if success else "❌"

        with st.expander(
            f"{icon} Task {rec.task_id} | {rec.tool_name} | "
            f"{rec.execution_time_seconds:.2f}s",
            expanded=not success,
        ):

            st.markdown(f"**Status:** {rec.status.upper()}")
            st.markdown(f"**Reason:** {rec.tool_reason or 'N/A'}")

            st.markdown("**Input Arguments**")
            st.json(rec.input_args)

            if rec.error:
                st.error(
                    f"{rec.error.category.value}: {rec.error.message}"
                )

            if rec.output is not None:
                st.markdown("**Output**")
                st.json(rec.output)


# ---------------------------------------------------------
# EVALUATIONS
# ---------------------------------------------------------

def render_evaluations(
    evaluations: list[EvaluationResult],
    iterations_used: int,
) -> None:

    render_section_title("Research Evaluation")

    if not evaluations:
        st.info("Evaluation results will appear after task execution.")
        return

    st.caption(f"Additional iterations used: {iterations_used}")

    for index, ev in enumerate(evaluations, start=1):

        if ev.is_sufficient:
            st.success(f"Evaluation {index}: Research sufficient")
        else:
            st.warning(
                f"Evaluation {index}: Additional research required"
            )

        col1, col2, col3 = st.columns(3)

        col1.metric("Relevance", f"{ev.relevance_score:.2f}")
        col2.metric("Sources", ev.source_count)
        col3.metric("Supported Findings", ev.findings_supported)

        st.write(ev.reasoning)

        if ev.missing_information:
            st.warning(
                "Missing: " + "; ".join(ev.missing_information)
            )

        if ev.unreliable_findings:
            st.error(
                "Concerns: " + "; ".join(ev.unreliable_findings)
            )


# ---------------------------------------------------------
# RECOVERY
# ---------------------------------------------------------

def render_recoveries(
    recoveries: list[RecoveryAttempt],
) -> None:

    render_section_title(
        "Failure Recovery",
        "How NexusAI handles tool failures.",
    )

    if not recoveries:
        st.success("No recovery actions recorded.")
        return

    for rec in recoveries:

        with st.expander(
            f"Task {rec.task_id} | {rec.failed_tool} → "
            f"{rec.alternative_tool or 'No alternative'}",
            expanded=True,
        ):

            st.markdown(f"**Error:** {rec.error_message}")
            st.markdown(f"**Strategy:** {rec.strategy}")

            if rec.alternative_input:
                st.markdown("**Alternative input**")
                st.json(rec.alternative_input)

            if rec.succeeded:
                st.success(rec.outcome_message)
            else:
                st.error(rec.outcome_message)


# ---------------------------------------------------------
# REPORT
# ---------------------------------------------------------

def render_report(
    result: AgentRunResult | None,
    generator: ReportGenerator,
) -> None:

    render_section_title(
        "Final Research Report",
        "Your sourced research output.",
    )

    if result is None:
        st.info("Your final report will appear here after research.")
        return

    if result.status == "failed" and result.error:

        if result.error.category == ErrorCategory.RATE_LIMIT:
            st.warning(format_rate_limit_message(result.error))
        else:
            st.error(
                f"{result.error.category.value}: {result.error.message}"
            )

        return

    if result.status != "completed" or result.report is None:
        st.warning("The research report is not complete.")
        return

    report = result.report

    markdown_text = generator.to_markdown(report)
    json_text = generator.to_json(report)

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "⬇ Download Markdown",
            markdown_text,
            "nexusai_report.md",
            "text/markdown",
            use_container_width=True,
        )

    with col2:
        st.download_button(
            "⬇ Download JSON",
            json_text,
            "nexusai_report.json",
            "application/json",
            use_container_width=True,
        )

    st.divider()
    st.markdown(markdown_text)

    if report.source_references:

        st.markdown("### Verified Sources")

        for index, source in enumerate(
            report.source_references,
            start=1,
        ):
            st.markdown(
                f"{index}. [{source.title}]({source.url})"
            )


# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------

def main() -> None:

    init_session_state()

    config = load_config()

    controller = ResearchController(config=config)
    generator = ReportGenerator(config.outputs_dir)

    render_sidebar(config, controller)

    # Hero section

    st.markdown(
        """
<div class="nexus-hero">
    <div class="nexus-section">AI RESEARCH WORKSPACE</div>
    <h1>Your Autonomous Research <span class="nexus-gradient">Workspace</span></h1>
    <p class="nexus-caption">
        Give NexusAI a goal. Let it plan, research, evaluate and generate
        a cited report automatically.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    validation = config.validate_credentials()

    if not validation.is_valid:
        st.warning(
            f"{validation.message} Add your API credentials to your .env file "
            "to execute live research."
        )

    result_before = st.session_state.last_result

    # Metrics

    executions = (
        result_before.executions
        if result_before is not None
        else []
    )

    completed_count = sum(
        1
        for item in executions
        if item.status in ("completed", "recovered")
    )

    sources_count = 0

    if result_before and result_before.report:
        sources_count = len(
            result_before.report.source_references
        )

    iterations = (
        result_before.iterations_used
        if result_before is not None
        else 0
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Tasks Completed", completed_count)
    metric2.metric("Sources Collected", sources_count)
    metric3.metric("Research Iterations", iterations)
    metric4.metric("Tool Executions", len(executions))

    st.divider()

    # Workspace tabs

    (
        tab_research,
        tab_execution,
        tab_recovery,
        tab_report,
        tab_testing,
    ) = st.tabs(
        [
            "🚀 Research",
            "⚙️ Execution",
            "🛡️ Recovery",
            "📄 Report",
            "🧪 Tool Testing",
        ]
    )

    # -----------------------------------------------------
    # RESEARCH TAB
    # -----------------------------------------------------

    with tab_research:

        render_section_title(
            "Research Goal",
            "Describe what you want NexusAI to investigate.",
        )

        preset = st.selectbox(
            "Choose a research scenario",
            list(SCENARIO_PRESETS.keys()),
            key="scenario_selector",
        )

        if preset != st.session_state.last_preset:

            st.session_state.last_preset = preset

            if preset != "Custom Goal":
                st.session_state.goal_input = SCENARIO_PRESETS[preset]

        goal = st.text_area(
            "Research objective",
            key="goal_input",
            height=140,
            placeholder=(
                "Example: Research Agentic AI applications in banking, "
                "compare leading frameworks and summarize key findings..."
            ),
        )

        persisted_before: AgentRunResult | None = (
            st.session_state.last_result
        )

        can_resume = (
            persisted_before is not None
            and persisted_before.status == "failed"
            and persisted_before.goal.strip() == goal.strip()
            and (
                persisted_before.goal_analysis is not None
                or persisted_before.plan is not None
                or bool(persisted_before.executions)
            )
        )

        button1, button2 = st.columns(2)

        with button1:

            run_clicked = st.button(
                "🚀 Run Research Agent",
                type="primary",
                use_container_width=True,
                disabled=not validation.is_valid,
            )

        with button2:

            retry_clicked = st.button(
                "↻ Retry Preserved Run",
                use_container_width=True,
                disabled=not validation.is_valid or not can_resume,
            )

        status_box = st.empty()
        plan_placeholder = st.empty()
        execution_placeholder = st.empty()
        evaluation_placeholder = st.empty()
        recovery_placeholder = st.empty()

        if run_clicked or retry_clicked:

            cleaned_goal = goal.strip()

            if not cleaned_goal:

                st.error("Please enter a research objective.")

            else:

                prior_state = (
                    persisted_before
                    if retry_clicked and can_resume
                    else None
                )

                if prior_state:

                    st.session_state.live_plan = prior_state.plan

                    st.session_state.live_executions = list(
                        prior_state.executions
                    )

                    st.session_state.live_evaluations = list(
                        prior_state.evaluations
                    )

                    st.session_state.live_recoveries = list(
                        prior_state.recoveries
                    )

                else:

                    st.session_state.last_result = None
                    st.session_state.live_plan = None
                    st.session_state.live_executions = []
                    st.session_state.live_evaluations = []
                    st.session_state.live_recoveries = []

                current_task = {"id": None}

                # Event callback

                def on_event(
                    event_type: str,
                    payload: dict[str, Any],
                ) -> None:

                    if event_type == "phase":

                        current_task["id"] = payload.get(
                            "current_task_id"
                        )

                        phase = payload.get("phase", "Working")
                        detail = payload.get("detail", "")

                        status_box.info(
                            f"**{phase}** — {detail}"
                        )

                        with plan_placeholder.container():

                            render_plan(
                                st.session_state.live_plan,
                                current_task["id"],
                            )

                    elif event_type == "plan":

                        st.session_state.live_plan = payload["plan"]

                        with plan_placeholder.container():

                            render_plan(
                                st.session_state.live_plan,
                                current_task["id"],
                            )

                    elif event_type == "execution":

                        st.session_state.live_executions.append(
                            payload["record"]
                        )

                        with execution_placeholder.container():

                            render_executions(
                                st.session_state.live_executions
                            )

                    elif event_type == "evaluation":

                        st.session_state.live_evaluations.append(
                            payload["evaluation"]
                        )

                        with evaluation_placeholder.container():

                            render_evaluations(
                                st.session_state.live_evaluations,
                                payload.get("iteration", 0),
                            )

                    elif event_type == "recovery":

                        st.session_state.live_recoveries.append(
                            payload["attempt"]
                        )

                        if payload.get("record") is not None:

                            st.session_state.live_executions.append(
                                payload["record"]
                            )

                        with recovery_placeholder.container():

                            render_recoveries(
                                st.session_state.live_recoveries
                            )

                    elif event_type == "error":

                        error = payload.get("error")

                        if (
                            error
                            and error.category == ErrorCategory.RATE_LIMIT
                        ):

                            status_box.warning(
                                format_rate_limit_message(error)
                            )

                        elif error:

                            status_box.error(
                                f"{error.category.value}: {error.message}"
                            )

                # Execute agent

                with st.status(
                    "NexusAI is researching your goal...",
                    expanded=True,
                ) as agent_status:

                    result = controller.run(
                        cleaned_goal,
                        save_outputs=True,
                        on_event=on_event,
                        prior_result=prior_state,
                    )

                    st.session_state.last_result = result

                    if result.status == "completed":

                        agent_status.update(
                            label="Research workflow completed",
                            state="complete",
                            expanded=False,
                        )

                    else:

                        agent_status.update(
                            label="Research workflow stopped",
                            state="error",
                            expanded=True,
                        )

                # Final status

                if result.status == "completed":

                    if (
                        result.recovery_status in ("partial", "failed")
                        or result.unsuccessful_required_tasks
                    ):

                        status_box.warning(
                            result.recovery_status_message
                            or "Report generated with some unsuccessful tasks."
                        )

                    else:

                        status_box.success(
                            "Research completed successfully!"
                        )

                elif result.error:

                    if result.error.category == ErrorCategory.RATE_LIMIT:

                        status_box.warning(
                            format_rate_limit_message(result.error)
                        )

                    else:

                        status_box.error(result.error.message)

                else:

                    status_box.error(
                        "Research workflow did not complete."
                    )

        # Persisted results

        persisted: AgentRunResult | None = (
            st.session_state.last_result
        )

        if persisted:

            with plan_placeholder.container():
                render_plan(persisted.plan)

            with execution_placeholder.container():
                render_executions(persisted.executions)

            with evaluation_placeholder.container():

                render_evaluations(
                    persisted.evaluations,
                    persisted.iterations_used,
                )

            with recovery_placeholder.container():

                render_recoveries(persisted.recoveries)

    # -----------------------------------------------------
    # EXECUTION TAB
    # -----------------------------------------------------

    with tab_execution:

        if st.session_state.last_result:

            result = st.session_state.last_result

            render_plan(result.plan)
            render_executions(result.executions)

            render_evaluations(
                result.evaluations,
                result.iterations_used,
            )

        else:

            st.info(
                "Run a research goal to see execution details."
            )

    # -----------------------------------------------------
    # RECOVERY TAB
    # -----------------------------------------------------

    with tab_recovery:

        if st.session_state.last_result:

            render_recoveries(
                st.session_state.last_result.recoveries
            )

        else:

            st.info(
                "Recovery logs will appear here when needed."
            )

    # -----------------------------------------------------
    # REPORT TAB
    # -----------------------------------------------------

    with tab_report:

        render_report(
            st.session_state.last_result,
            generator,
        )

    # -----------------------------------------------------
    # TOOL TESTING TAB
    # -----------------------------------------------------

    with tab_testing:

        render_section_title(
            "Independent Tool Testing",
            "Test individual tools without running the complete Gemini agent.",
        )

        st.info(
            "This tab is a placeholder until your existing independent "
            "tool-testing implementation is connected. Do not use it to "
            "claim tests succeeded."
        )

        st.caption(
            "Connect your existing CalculatorTool, WebSearchTool and "
            "WebpageReaderTool test functions here."
        )


# ---------------------------------------------------------
# APPLICATION ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
