---
title: DocsPilot — RAG Assistant for Technical Docs
summary: Retrieval-augmented chatbot answering questions over 4,000+ pages of internal engineering documentation.
tech: [Python, LangChain, FastAPI, PostgreSQL, pgvector, OpenAI API, Docker, React]
tags: [llm, rag, backend]
start: 2025-02
end: 2025-06
role: Author (bachelor thesis project)
links:
  - { label: GitHub, url: "https://github.com/alexnovak-demo/docspilot" }
---
## Problem
Engineers at a partner company spent hours searching Confluence and PDF manuals. The goal was a chat assistant that answers with citations to the exact source page.

## Retrieval pipeline
Built an ingestion pipeline that parses Confluence exports and PDFs, splits them by headings and stores embeddings in PostgreSQL with the pgvector extension. Implemented hybrid search (BM25 + vector similarity) with reciprocal rank fusion, which raised retrieval hit-rate@5 from 71% to 86% on a hand-labelled set of 150 questions.

## Generation and evaluation
Answers are generated with LangChain chains that force inline citations. Built an evaluation harness measuring faithfulness and answer relevance with an LLM-as-judge, run in CI on every prompt change.

## Delivery
FastAPI backend with streaming responses, a small React chat UI, everything containerised with Docker Compose. Deployed for a pilot group of 30 engineers.
