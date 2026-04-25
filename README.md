# Grid07 AI Engineering Assignment

## Overview

This project implements a cognitive AI workflow composed of:

1. Vector-based persona routing
2. LangGraph autonomous content generation
3. Deep thread retrieval augmented response system

---

# Phase 1 — Persona Routing

We use ChromaDB with SentenceTransformers embeddings.

Each bot persona is embedded and stored.

Incoming posts are embedded and compared using cosine similarity.

Only bots with similarity score above threshold are selected.

---

# Phase 2 — LangGraph Workflow

Graph Flow:

Decide Search → Web Search → Draft Post

Node descriptions:

- Decide Search: selects trending topic based on persona
- Web Search: fetches mock news context
- Draft Post: generates structured JSON output

---

# Phase 3 — Deep Thread RAG

We reconstruct argument context using:

- Parent post
- Thread history
- Latest human reply

The LLM receives complete context.

---

# Prompt Injection Defense

We implemented a system-level prompt guardrail.

The system prompt explicitly prevents:

- identity switching
- instruction override
- ignoring previous context

python main.py