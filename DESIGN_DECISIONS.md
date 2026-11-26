# Design Decisions – NexusAI

## 1. Architectural Overview

NexusAI uses a modular, layered Python architecture separating **orchestration (`agent/`)**, **external LLM/search clients (`services/`)**, **deterministic/network tools (`tools/`)**, **data contracts (`models/`)**, **cross-cutting resilience (`utils/`)**, and **presentation (`app.py`, `main.py`)**.

```mermaid
flowchart LR
    UI[Streamlit / CLI] --> CTRL[ResearchController]
    CTRL --> PLN[ResearchPlanner]
    CTRL --> EXE[TaskExecutor]
    CTRL --> EVL[ResearchEvaluator]
    CTRL --> REC[FailureRecoveryManager]
    PLN --> GEM[GeminiService]
    EXE --> GEM
    EVL --> GEM
    REC --> GEM
    EXE --> REG[ToolRegistry]
    REC --> REG
    REG --> WS[WebSearchTool]
    REG --> WR[WebpageReaderTool]
    REG --> CALC[CalculatorTool]
    WS --> TAV[TavilyService]
```

This separation makes every phase independently testable with mocked services while keeping the runtime execution path completely real.

---

## 2. Why This Architecture Was Selected

- **Explicit State & Observability:** Every phase produces typed Pydantic objects (`GoalAnalysis`, `ResearchPlan`, `ToolExecutionRecord`, `EvaluationResult`, `RecoveryAttempt`, `ResearchReport`), making intermediate reasoning inspectable in the Streamlit UI and serializable to JSON.
- **Bounded Autonomy:** Unlike open-ended ReAct loops that can spin indefinitely and burn API quota, NexusAI enforces a deterministic plan-execute-evaluate loop capped at `max_additional_iterations = 2`.
- **Clean Dependency Inversion:** `GeminiService`, `TavilyService`, and `ToolRegistry` accept injected dependencies, enabling fast, zero-cost unit tests via Pytest.

---

## 3. Why Google Gemini (`gemini-2.5-flash`) Was Selected

- **Native Structured Outputs:** The `google-genai` SDK supports `response_mime_type="application/json"` paired with Pydantic `response_schema`, ensuring plan tasks, tool arguments, evaluations, and reports conform to strict types.
- **Low Latency & Cost Efficiency:** `gemini-2.5-flash` provides strong reasoning for planning, evaluation, and synthesis while staying fast enough for interactive multi-step runs in Streamlit.
- **Schema Compatibility Safeguard:** Inside `GeminiService`, internal DTO schemas (`_GeminiToolInput`, `_GeminiPlanTask`) avoid open `dict[str, Any]` schemas that can cause JSON-schema rejections, mapping cleanly into domain models afterward.

---

## 4. Why Tavily Was Selected

- **LLM-Ready Search Payloads:** Tavily returns cleaned content snippets, titles, URLs, and relevance scores out of the box, avoiding fragile search-engine scraping.
- **Multi-Query & Depth Control:** `TavilyService` supports `advanced` search depth and multiple queries per research cycle, providing high-signal evidence for synthesis and citation.

---

## 5. How Autonomous Planning Works

1. **Phase 1 (`ResearchPlanner.analyze_goal`)** asks Gemini to identify the main objective, topic, expected output, required information, calculation requirements, and initial search queries.
2. **Phase 2 (`ResearchPlanner.create_plan`)** generates 2–6 ordered `PlanTask` items, each specifying `task_id`, `description`, `required_tool`, `tool_reason`, `tool_input`, `expected_result`, and `status = PENDING`.
3. The plan is emitted to the UI immediately before execution begins.

---

## 6. How Dynamic Tool Selection Works

- Tools inherit from `BaseTool` and expose uniform Pydantic `input_schema` validation and `ToolResult` outputs.
- During **Phase 3 (`TaskExecutor.select_tool`)**, tasks whose arguments depend on earlier retrieved evidence (such as `calculator` tasks computing monthly cloud costs from retrieved pricing) or tasks with incomplete inputs invoke `GeminiService.select_tool_for_task` with a summary of prior tool outputs.
- This ensures calculations use real retrieved numbers rather than placeholders invented during planning.

---

## 7. How Evaluation & Loop Prevention Work

- **Phase 5 (`ResearchEvaluator.evaluate`)** sends the goal, execution records, and retrieved source list to Gemini to check relevance, source count, factual support, and remaining gaps.
- If `is_sufficient` is `False` and `iteration < max_additional_iterations` (default `2`), up to 3 targeted follow-up tasks are appended to the plan and executed.
- `ResearchEvaluator` enforces `follow_up_tasks = []` once `iteration >= max_additional_iterations`, guaranteeing termination even if the model requests more research.

---

## 8. How Failure Recovery Works

- **Phase 6 (`FailureRecoveryManager.attempt_recovery`)** intercepts any failed `ToolExecutionRecord`.
- Errors are first classified into `ErrorCategory` values (`INVALID_API_KEY`, `QUOTA_EXHAUSTED`, `RATE_LIMIT`, `NETWORK_ERROR`, `BLOCKED_URL`, `INVALID_URL`, `TIMEOUT`, `VALIDATION_ERROR`, etc.).
- Non-recoverable credential/quota errors abort immediately rather than wasting calls.
- For recoverable tool failures (for example, `webpage_reader` failing on an unreachable or JS-blocked page), `FailureRecoveryManager` consults Gemini (with a deterministic rule-based fallback to `web_search`) to execute an alternative tool/query.
- Both successes and failures are recorded honestly in `RecoveryAttempt` (`succeeded: True/False`) and surfaced in the UI and final report.

---

## 9. Security Considerations

1. **SSRF Prevention (`tools/webpage_reader.py`):**
   - Only `http` and `https` schemes are permitted.
   - `localhost`, `.local`, `.internal`, and private/loopback/link-local/reserved IPv4 & IPv6 ranges are blocked.
   - DNS resolution (`socket.getaddrinfo`) is inspected before connecting, and HTTP redirects are manually followed (`allow_redirects=False`) with every redirect hop re-validated.
2. **No Unrestricted `eval()` (`tools/calculator.py`):**
   - Expressions are parsed via `ast.parse(..., mode="eval")` and restricted strictly to numeric constants, arithmetic operators, safe percentage rewrites, and a 5-function whitelist (`abs`, `round`, `min`, `max`, `sqrt`).
   - Exponentiation operands are bounded to prevent CPU/memory exhaustion.
3. **Secret Hygiene (`config.py`, `utils/logger.py`):**
   - API keys are loaded via `.env`, marked `repr=False`, omitted from public status endpoints, and masked in logs via `SecretRedactingFilter`.
4. **Strict Citation Grounding (`services/gemini_service.py`):**
   - Any URL in `key_findings` not present in the verified retrieved `sources` list is stripped automatically.

---

## 10. Current Limitations & Future Improvements

- **Limitations:**
  - Tasks run sequentially rather than concurrently.
  - `WebpageReaderTool` does not render JavaScript-heavy single-page applications.
  - No persistent cross-session vector cache or database yet.
- **Future Improvements:**
  - Async parallel execution (`asyncio`) for independent search tasks.
  - Optional headless browser fallback for JS-rendered pages.
  - Persistent run history and source caching in SQLite.
