# LLM Cost Autopilot
Routes each LLM request to the cheapest model that meets a quality bar.

## Setup (Windows)
    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    copy .env.example .env

## Status
Phase 1 done: unified model interface, model registry and baseline run.
Models run through Ollama (local) and Groq. Copy `.env.example` to `.env` and add your Groq key.