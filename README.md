# Tiny Agent

A minimal, modular educational agent framework. Built iteratively while reading **An Illustrated Guide to Agentic AI (O'Reilly)**. Each chapter adds one capability to the same agent.

## Quickstart

Requires Python 3.11+ and [Ollama](https://ollama.com) for live examples. 

```bash
pip install -e .
python examples/ch0x_example.py   # needs Ollama on localhost:11434
```

Ollama models used in examples: `gemma3:4b` (LLM without native tool calling),`gemma4:e2b` (LLM with native tool calling) `embeddinggemma` (embeddings). Change via `LLM(model=...)` / `EmbeddingModel(model=...)`.
