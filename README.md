# NexusAI – Autonomous Research Agent

> *"Give the agent a goal. It plans, uses tools, evaluates results, and writes a sourced report."*

## Overview

**NexusAI** is an autonomous, tool-using research agent built with Python 3.11+, Google Gemini (`google-genai`), Tavily Search, Pydantic, and Streamlit. Rather than acting as a single-turn text generator, NexusAI decomposes a high-level user goal into executable tasks, dynamically chooses and runs tools, evaluates whether gathered evidence is sufficient, recovers from tool failures transparently, and synthesizes a structured, citation-backed report in both Markdown and JSON formats.

## Problem Statement

Standard LLM chat interfaces frequently suffer from stale knowledge, hallucinated citations, lack of real-time pricing or factual verification, and fragile error handling when external web pages fail. NexusAI solves this through a bounded, inspectable agentic loop where every factual claim is grounded in live retrieved sources and arithmetic is performed deterministically via an AST-based calculator.

## Key Features

- **Autonomous 6-Phase Agentic Workflow**:
  1. **Goal Analysis** — Extracts research objective, topic, sub-questions, and calculation needs.
  2. **Dynamic Planning** — Generates an ordered task plan (`T1`, `T2`, ...) with explicit tool assignments and rationales.
  3. **Dynamic Tool Selection** — Selects or refines tool arguments (`web_search`, `webpage_reader`, `calculator`) using prior retrieved context.
  4. **Sequential Execution** — Executes tools while recording inputs, timings, outputs, and errors.
  5. **Evidence Evaluation** — Assesses sufficiency, source count, and gaps (bounded to at most 2 additional research iterations).
  6. **Failure Recovery** — Captures tool failures, classifies errors, selects alternative tools or queries, and records honest recovery outcomes.
- **Security-First Tooling**:
  - **Webpage Reader** validates `http`/`https` schemes, blocks `localhost`, private/loopback/link-local IPs, `.local`/`.internal` domains, and unsafe redirects (SSRF protection).
  - **Calculator** uses Python's `ast` module with strict node whitelisting and bounded exponents (never calls `eval()`).
  - **Secret Redaction** prevents API keys from leaking into logs or the UI.
- **Resilient Retry & Rate-Limit Handling**: Exponential backoff (max 3 attempts) for `429` and `5xx` errors, respecting `Retry-After` headers with a configurable max wait cap, and immediate failure on invalid keys or exhausted quota.
- **Dual Interfaces**: Modern Streamlit web dashboard (`app.py`) and CLI runner (`main.py`), exporting `outputs/report_<timestamp>.md` and `outputs/report_<timestamp>.json`.

## Architecture Diagram

```mermaid
flowchart TD
    U[User Goal via Streamlit / CLI] --> C[ResearchController]
    C --> P1[Phase 1: Goal Analysis - Gemini]
    P1 --> P2[Phase 2: Execution Planning - Gemini]
    P2 --> P3[Phase 3: Dynamic Tool Selection]
    P3 --> P4[Phase 4: Sequential Tool Execution]

    P4 --> T1[WebSearchTool - Tavily]
    P4 --> T2[WebpageReaderTool - Requests + BS4]
    P4 --> T3[CalculatorTool - Safe AST]

    P4 -->|Tool Error| P6[Phase 6: Failure Recovery]
    P6 -->|Alternative Tool / Query| P4
    P6 -->|Honest Recovery Status| P5

    P4 -->|Success| P5[Phase 5: Evidence Evaluation - Gemini]
    P5 -->|Gaps & Iterations < 2| P3
    P5 -->|Sufficient or Max Iterations Reached| R[Report Synthesis - Gemini]
    R --> OUT[Save & Download .md / .json Reports]
```

## Technology Stack

- **Language:** Python 3.11+
- **LLM SDK:** `google-genai` (default model: `gemini-2.5-flash`)
- **Web Search:** `tavily-python`
- **Web Extraction:** `requests`, `beautifulsoup4`
- **Validation & Schemas:** `pydantic` v2
- **UI:** `streamlit`
- **Configuration:** `python-dotenv`
- **Testing:** `pytest`

## Project Structure

```text
NexusAI/
├── app.py                     # Streamlit web interface
├── main.py                    # CLI entrypoint
├── config.py                  # Environment & credential validation
├── pytest.ini                 # Pytest configuration
├── requirements.txt           # Minimal pinned dependencies
├── .env.example               # Environment variable template
├── .gitignore
├── README.md
├── DESIGN_DECISIONS.md
├── agent/
│   ├── __init__.py
│   ├── controller.py          # End-to-end orchestrator (Phases 1-6 + report)
│   ├── planner.py             # Phase 1 & 2 goal analysis and planning
│   ├── executor.py            # Phase 3 & 4 tool selection and execution
│   ├── evaluator.py           # Phase 5 evaluation and loop bounds
│   ├── recovery.py            # Phase 6 error recovery
│   └── prompts.py             # Structured prompts
├── tools/
│   ├── __init__.py
│   ├── base_tool.py           # Common BaseTool interface
│   ├── web_search.py          # Tavily web search tool
│   ├── webpage_reader.py      # SSRF-safe webpage text extractor
│   └── calculator.py          # AST-safe arithmetic & percentage calculator
├── services/
│   ├── __init__.py
│   ├── gemini_service.py      # Google Gemini wrapper + structured outputs
│   └── tavily_service.py      # Tavily client wrapper
├── models/
│   ├── __init__.py
│   └── schemas.py             # Pydantic models for all phases & reports
├── utils/
│   ├── __init__.py
│   ├── retry.py               # Error classification & exponential backoff
│   ├── logger.py              # Secret-redacting logger
│   └── report_generator.py    # Markdown & JSON report writer
├── tests/
│   ├── test_calculator.py
│   ├── test_planner.py
│   ├── test_tools.py
│   ├── test_retry.py
│   ├── test_recovery.py
│   └── test_report.py
├── outputs/
│   └── .gitkeep
└── sample_runs/
    └── README.md
```

## Prerequisites

- Python **3.11** or higher
- A **Google Gemini API key** (from Google AI Studio)
- A **Tavily API key** (from Tavily)

## Installation (Windows)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## `.env` Setup

Copy `.env.example` to `.env` and add your API keys:

```powershell
copy .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
TAVILY_API_KEY=your_actual_tavily_api_key
```

> **Note:** The application loads cleanly even without `.env` keys and displays a clear configuration message in the UI and CLI instead of crashing.

## How to Run

### Streamlit Web UI

```powershell
streamlit run app.py
```

### Command-Line Interface

```powershell
python main.py "Research the latest developments in Agentic AI and identify five important trends."
```

## Example Research Goals

1. **General Sourced Research:**
   `"Research the latest developments in Agentic AI and identify five important trends."`
2. **Research + Cost Calculations:**
   `"Research three cloud hosting pricing options and calculate the approximate monthly cost using retrieved pricing information."`
3. **Failure & Honest Recovery:**
   `"Read https://nonexistent-nexusai-test-domain-404.invalid/research-report and recover by searching for the latest open-source LLM agent benchmarks using an alternative source."`

## Testing Instructions

### Unit Tests (No Paid API Keys Required)

All unit tests mock Gemini and Tavily external calls:

```powershell
pytest -v
```

### Live Integration Testing (With Real API Keys)

1. Ensure valid `GEMINI_API_KEY` and `TAVILY_API_KEY` values are present in `.env`.
2. Run a live CLI check on Scenario 1:
   ```powershell
   python main.py "Research the latest developments in Agentic AI and identify five important trends."
   ```
3. Verify generated files in `outputs/report_<timestamp>.md` and `outputs/report_<timestamp>.json` contain real retrieved URLs and structured findings.

## Troubleshooting

- **`Missing required API credential(s)`**: Ensure `.env` exists in the `NexusAI/` root directory and placeholder strings were replaced with real keys.
- **Rate limit (`429`) errors**: NexusAI retries up to 3 times with exponential backoff and respects `Retry-After` up to 15 seconds (`NEXUS_MAX_RETRY_WAIT`). If the requested wait is longer, it fails gracefully and asks you to retry later.
- **Webpage Reader blocked URL**: Private/internal IP addresses (`127.0.0.1`, `10.x.x.x`, `192.168.x.x`, `localhost`) and non-HTTP schemes are intentionally blocked for security.

## Limitations

- Sequential task execution prioritizes traceability over concurrency.
- `WebpageReaderTool` parses static HTML (`requests` + `BeautifulSoup`) and cannot execute client-side JavaScript on SPA-only sites; in those cases, Phase 6 recovery falls back to Tavily search.
- Live end-to-end research quality depends on external Tavily search coverage and Gemini API quota availability.
