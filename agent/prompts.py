"""Structured prompt templates for each phase of the NexusAI autonomous agent."""

SYSTEM_INSTRUCTION = """You are NexusAI, an autonomous, evidence-driven research agent.
Rules you must strictly follow:
1. Ground every factual claim and recommendation in actual retrieved tool outputs and URLs.
2. Never fabricate citations, URLs, prices, statistics, or tool results.
3. If data is missing or a tool failed, state that honestly and transparently.
4. Keep tool arguments strictly aligned with the declared tool schemas.
5. Prefer concise, high-signal, structured outputs."""

GOAL_ANALYSIS_PROMPT = """Analyze the following user research goal and break down what is required.

User Goal:
{goal}

Return a structured analysis identifying:
- main_objective: concise statement of the goal
- research_topic: core subject domain
- expected_output: what the final deliverable should provide
- required_information: specific sub-questions, facts, or figures needed
- requires_calculations: true only if arithmetic, pricing math, or metric calculations are needed
- initial_search_queries: 2 to 4 focused web search queries to start gathering evidence"""

PLANNING_PROMPT = """Create a concrete step-by-step execution plan to accomplish the research goal.

User Goal:
{goal}

Goal Analysis:
{goal_analysis_json}

Available Tools and Internal Operations:
1. web_search: Search the live internet via Tavily. Arguments: query (non-empty str), max_results (int, 1-10).
2. webpage_reader: Fetch and extract readable text from a specific HTTP/HTTPS URL. Arguments: url (non-empty str).
3. calculator: Safely evaluate arithmetic and percentage expressions (e.g. "3 * 29.50 + 15% of 100"). Arguments: expression (non-empty str).
4. report_generation (internal agent operation, NOT an external tool): Synthesize the final cited research report from gathered evidence. Arguments: {{}}.

Rules:
- Create 2 to 6 focused tasks with task_id values T1, T2, ...
- Only use webpage_reader if the user goal explicitly provides a URL or you need to inspect a known specific URL; otherwise use web_search first.
- Every web_search task MUST have a non-empty, specific query. NEVER emit web_search with an empty query.
- Every webpage_reader task MUST have a non-empty HTTP/HTTPS url.
- Report generation is an internal agent operation: if you include a final report synthesis step, you MUST set required_tool to "report_generation" with empty tool_input {{}}, NEVER "web_search".
- If the goal requires calculations based on retrieved numbers (like pricing), include search task(s) first and a calculator task later (with a placeholder or initial formula such as "0" that will be refined dynamically during execution).
- For every task, explain clearly in tool_reason why that tool was chosen."""

TOOL_SELECTION_PROMPT = """Review the upcoming planned task and current gathered context, then finalize the best tool and exact input arguments.

Overall Goal:
{goal}

Planned Task:
{task_json}

Recent Gathered Evidence Summary:
{context_summary}

Available Tools:
- web_search: {{ "query": str (non-empty), "max_results": int }}
- webpage_reader: {{ "url": str (non-empty) }}
- calculator: {{ "expression": str (non-empty) }}

Strict Rules:
- NEVER select web_search with an empty query.
- NEVER select web_search for report generation; report generation is an internal agent operation.
- If this is a calculator task, extract the exact numeric values observed in the gathered evidence to build a valid arithmetic expression (e.g. "(24.0 + 48.0 + 12.0) * 1.0").
- Do not invent numbers not found in the evidence; if exact prices vary, pick clearly documented tiers and note assumptions."""

EVALUATION_PROMPT = """Evaluate whether the evidence gathered so far is sufficient to produce an accurate, well-sourced final report.

User Goal:
{goal}

Goal Analysis:
{goal_analysis_json}

Executed Tool Records:
{executions_json}

Collected Source URLs ({source_count} unique URLs):
{sources_json}

Current Additional Research Iteration: {iteration} of {max_iterations}

Check carefully:
1. Is the collected information directly relevant to the goal?
2. Are there enough credible sources?
3. Are key findings supported by retrieved URLs?
4. Is important required information still missing (including any required calculations)?
5. If important information is missing AND iteration < max_iterations, propose 1 to 3 targeted follow_up_tasks using web_search, webpage_reader, or calculator with complete non-empty inputs (NEVER report_generation and NEVER web_search with an empty query). Otherwise set follow_up_tasks to empty list."""

RECOVERY_PROMPT = """A tool execution failed during autonomous research. Propose a practical recovery action if possible.

User Goal:
{goal}

Failed Task:
{task_json}

Error Details:
{error_json}

Previous Executions Summary:
{history_summary}

Available Tools:
- web_search: {{ "query": str (non-empty), "max_results": int }}
- webpage_reader: {{ "url": str (non-empty) }}
- calculator: {{ "expression": str (non-empty) }}

Guidelines:
- If webpage_reader failed (unreachable, timeout, blocked URL, 403/404), do NOT retry the same unreachable URL; extract the original research topic from the user's goal and failed URL context, and switch to web_search with a targeted non-empty query for that exact topic (NEVER generic text like "unreachable webpage" or unrelated topics).
- If web_search failed due to an overly narrow query or empty results, propose a broader or rephrased non-empty web_search query on the same topic.
- Never propose web_search with an empty query.
- If recovery is impossible (e.g. invalid API key, quota exhausted, or unfixable validation error), set can_recover=false."""

REPORT_SYNTHESIS_PROMPT = """Synthesize a thorough, objective, citation-backed research report using ONLY the gathered evidence below.

User Goal:
{goal}

Goal Analysis:
{goal_analysis_json}

Execution Plan:
{plan_json}

Tool Execution Records:
{executions_json}

Recovery Attempts:
{recoveries_json}

Verified Source References (ONLY cite URLs from this list):
{sources_json}

Strict Requirements:
- Every item in key_findings MUST cite at least one exact URL from Verified Source References (unless no sources were retrieved at all, in which case state that clearly in limitations).
- NEVER invent or modify URLs.
- If calculations were performed, explain the inputs, assumptions, and results clearly in detailed_analysis.
- If any task failed or recovery was partial/unsuccessful, state every failed task, original error, recovery action, and honest outcome in limitations and detailed_analysis.
- NEVER claim complete recovery if any required task failed or remains unsuccessful.
- Provide clear, structured content for title, objective, methodology, key_findings, detailed_analysis, limitations, and conclusion."""
