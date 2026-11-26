# Sample Execution Scenarios

This directory documents the three verification scenarios for **NexusAI – Autonomous Research Agent**.

> **Important Note on Integrity:** NexusAI never fabricates or hardcodes sample execution transcripts. Only save outputs produced by running `main.py` or `app.py` with valid `GEMINI_API_KEY` and `TAVILY_API_KEY` credentials as genuine sample runs.

## Scenario 1: Successful Research

- **Goal:**
  `"Research the latest developments in Agentic AI and identify five important trends."`
- **Expected Agent Behavior:**
  1. Goal analysis identifies topic (`Agentic AI`), required sub-questions, and initial queries.
  2. Execution plan schedules multiple `web_search` tasks (and optional `webpage_reader` tasks).
  3. Tavily retrieves live titles, URLs, snippets, and relevance scores.
  4. Phase 5 evaluation verifies source sufficiency.
  5. Final report lists five trends with supporting source URLs and saves `.md` and `.json` files to `outputs/`.

## Scenario 2: Research with Calculations

- **Goal:**
  `"Research three cloud hosting pricing options and calculate the approximate monthly cost using retrieved pricing information."`
- **Expected Agent Behavior:**
  1. Goal analysis sets `requires_calculations = True`.
  2. Execution plan runs `web_search` tasks first to retrieve current pricing for three cloud providers/tiers.
  3. Phase 3 dynamically populates the `calculator` task expression using the retrieved numbers.
  4. `CalculatorTool` safely computes monthly totals via AST evaluation.
  5. Final report documents retrieved prices, calculation assumptions, and cited URLs.

## Scenario 3: Failure and Honest Recovery

- **Goal:**
  `"Read https://nonexistent-nexusai-test-domain-404.invalid/research-report and recover by searching for the latest open-source LLM agent benchmarks using an alternative source."`
- **Expected Agent Behavior:**
  1. Initial plan attempts `webpage_reader` on the unreachable URL.
  2. `WebpageReaderTool` fails cleanly with a structured `NETWORK_ERROR`.
  3. Phase 6 `FailureRecoveryManager` classifies the error, switches to `web_search` via Tavily, and retrieves valid benchmark sources.
  4. The recovery log, UI, and final report honestly record both the initial webpage failure and the recovery outcome.

## Running Scenarios Locally

```powershell
python main.py "Research the latest developments in Agentic AI and identify five important trends."
```
