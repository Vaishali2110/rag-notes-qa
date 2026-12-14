# rag-notes-qa

A Question Answering system over my own notes, built step by step from a simple RAG pipeline to an agent with tools.

Built with LangChain, ChromaDB, sentence-transformers and the Groq LLM API. Runs in Google Colab.

## Project versions

| Version | What it adds |
|---------|--------------|
| v1 | Basic RAG pipeline (LangChain, ChromaDB, sentence-transformers) |
| v2 | Hybrid search + re-ranker + Groq LLM |
| v3 | Evaluation with my own 14-question test set |
| v4 | Agent with two tools |

## v4: Agent with two tools

- The agent reads the question and decides which tool to use.
- Tool 1: search_notes (RAG), answers questions from my notes.
- Tool 2: Calculator, does math.

## Repository files
- Data
- `combined_notes.txt`

- RAG v1 to v4 notebooks
- `app.py`
- `Dockerfile`
- `requirements.txt`
- `README.md`

## How to run (Google Colab)

1. Open a notebook in Google Colab.
2. Install packages: `pip install -r requirements.txt`
3. Get a free API key from [Groq](https://console.groq.com) and add it as `GROQ_API_KEY`.
4. Run all cells.

## Docker

`app.py` and `Dockerfile` are included and ready. The image is not built yet and there is no live deployment.

## Tech stack

Python, LangChain, ChromaDB, sentence-transformers, Groq API, Google Colab, Docker

## Author

Vaishali
