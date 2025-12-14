# AGENTS.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Open Deep Research is a configurable deep research agent built on LangGraph that automates multi-step research with parallel processing and report generation. It supports multiple LLM providers (OpenAI, Anthropic, Google, Groq, DeepSeek) and search APIs (Tavily, OpenAI/Anthropic native search, DuckDuckGo, Exa).

## Development Commands

```bash
# Setup: copy environment template and fill in API keys
cp .env.example .env

# Install dependencies
uv sync

# Start LangGraph dev server (opens Studio UI at http://127.0.0.1:2024)
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking

# Run evaluations against Deep Research Bench (costs ~$20-100)
python tests/run_evaluate.py

# Extract results for benchmark submission
python tests/extract_langsmith_data.py --project-name "EXPERIMENT_NAME" --model-name "model-name" --dataset-name "deep_research_bench"

# Linting and type checking
ruff check
mypy
```

## Architecture

The system uses a hierarchical agent architecture with three LangGraph subgraphs that coordinate parallel research:

```
User Input → clarify_with_user → write_research_brief → research_supervisor → final_report_generation → Report
                                                              ↓
                                                    [Multiple researcher_subgraph instances in parallel]
                                                              ↓
                                                        compress_research
```

### Main Graph (`deep_researcher`)
Entry point defined in `src/open_deep_research/deep_researcher.py`. Flow:
1. `clarify_with_user` - Optional clarification phase (can be disabled via `allow_clarification`)
2. `write_research_brief` - Transforms user input into structured research brief
3. `research_supervisor` - Supervisor subgraph that coordinates research
4. `final_report_generation` - Synthesizes findings into final report

### Supervisor Subgraph
Manages research delegation using three tools:
- `ConductResearch` - Delegates tasks to researcher subgraph (runs in parallel via `asyncio.gather`, limited by `max_concurrent_research_units`)
- `ResearchComplete` - Signals research phase completion
- `think_tool` - Strategic reflection between research rounds

### Researcher Subgraph
Individual researcher agents that:
1. Use configured search tools (Tavily, native web search, MCP tools) to gather information
2. Loop through `researcher` → `researcher_tools` until max iterations or `ResearchComplete`
3. Compress findings via `compress_research` node using the compression model

### State Management
- `AgentState` - Main state with messages, research brief, notes, final report
- `SupervisorState` - Tracks supervisor messages and research iterations
- `ResearcherState` - Tracks researcher messages and tool call iterations
- Uses `override_reducer` pattern (in `state.py`) to allow state value replacement vs accumulation

### Configuration
All settings in `src/open_deep_research/configuration.py` can be set via:
- Environment variables (uppercase field names, e.g., `RESEARCH_MODEL`)
- LangGraph Studio UI
- `configurable` dict in RunnableConfig

Key model configuration: `summarization_model` (summarizes search results), `research_model` (powers researcher agents), `compression_model` (compresses findings), `final_report_model` (writes final report)

## Key Files

- `src/open_deep_research/deep_researcher.py` - Main graph, subgraphs, and all node implementations
- `src/open_deep_research/configuration.py` - Configuration schema with defaults and UI metadata
- `src/open_deep_research/state.py` - State definitions, structured output schemas (ConductResearch, ResearchComplete, ClarifyWithUser)
- `src/open_deep_research/prompts.py` - All prompt templates
- `src/open_deep_research/utils.py` - Tool setup (tavily_search, think_tool), token limit handling, MCP client integration
- `src/security/auth.py` - Authentication handler for LangGraph Platform deployments
- `langgraph.json` - Graph entry point configuration
- `tests/run_evaluate.py` - Evaluation runner (modify model/config parameters at top of file for experiments)
- `tests/evaluators.py` - LLM-as-judge evaluators for quality, relevance, structure, correctness, groundedness, completeness
