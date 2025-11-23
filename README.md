(# Pakistan Constitution RAG — Backend)

This repository contains the backend for the "Constitution Bot":
- A FastAPI service that loads a RAG (Retrieval-Augmented Generation) chain using a large language model and a vector store (Pinecone).
- A local ingestion script that processes the Constitution PDF, splits text into chunks, creates/uses a Pinecone index, and uploads vectors.

Frontend (UI) repository: https://github.com/farhan32742/HEC_Hackathon_project_frontend.git

---

## Contents

- `app.py` — FastAPI application exposing the HTTP API used by the frontend.
- `ingestion.py` / `legal_Rag_with_pinecone.py` — scripts to create or populate the Pinecone index from the PDF source.
- `requirements.txt` — Python dependencies.
- `Dockerfile` — image to run the FastAPI app with `uvicorn`.

## Features / Overview

- On startup, the FastAPI app (`app.py`) initializes a RAG chain that:
	- loads a chat model (Groq LLM as configured in code),
	- uses Google generative embeddings for vectorization,
	- connects to an existing Pinecone index (`constitution-index`) and builds a retriever,
	- composes a prompt template tailored to answer questions strictly from the constitution context.

- The ingestion script (`legal_Rag_with_pinecone.py`) will create the Pinecone index (if missing), split the PDF into chunks, compute embeddings, and upsert vectors.

## Requirements

- Python 3.10+
- An account and API keys for:
	- Groq (LLM used in examples) — `GROQ_API_KEY`
	- Google Generative AI Embeddings — `GOOGLE_API_KEY`
	- Pinecone — `PINECONE_API_KEY`

Note: Replace `Groq/Google/Pinecone` with the providers you use or follow your organization's secrets management.

## Quickstart (Local)

1. Create a virtual environment and activate it:

```powershell
cd "D:\GENERATIVE AI\HEC_HACKATHON\legal-rag-backend"
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Create a file named `.env` in this folder and set the required keys (do NOT commit this file):

```
GROQ_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

4. Populate Pinecone index (ingestion):

Edit `legal_Rag_with_pinecone.py` and update `pdf_path` to point to a local copy of the Constitution PDF, then run:

```powershell
python legal_Rag_with_pinecone.py
```

This script will create the `constitution-index` (if missing) and upload vectors.

5. Run the API server:

```powershell
uvicorn app:app --reload --host 0.0.0.0 --port 7860
```

The app listens on port `7860` by default (see `Dockerfile`).

## API Endpoints

- `GET /` — Health endpoint. Returns status and message.
- `POST /ask` — Query endpoint. Request body must be JSON with a `question` field. Example:

```bash
curl -X POST "http://localhost:7860/ask" -H "Content-Type: application/json" -d '{"question": "What does Article 62 say?"}'
```

Response format:

```json
{ "answer": "..." }
```

Notes:
- The server builds the RAG chain during startup. If keys or index are missing, the app will raise an error.

## Docker

To run with Docker:

```powershell
docker build -t constitution-rag-backend .
docker run -e GROQ_API_KEY=... -e GOOGLE_API_KEY=... -e PINECONE_API_KEY=... -p 7860:7860 constitution-rag-backend
```

Set environment variables via your container orchestrator / secrets store instead of passing keys on the command line in production.

## Environment & Security Best Practices

- Never commit secrets (`.env`) to the repository. Add a `.env` to your `.gitignore` (already present).
- Create a `.env.example` containing placeholder names (no real values) so other contributors know which variables are required.
- Rotate any keys that were accidentally committed or exposed.
- Use a secret manager for production deployments (GitHub Secrets, AWS Secrets Manager, GCP Secret Manager, or HashiCorp Vault).

## Troubleshooting

- Push to this repo may be blocked by GitHub push protection if secrets were committed. If that happens, remove secrets from the repo history and rotate keys.
- If the app crashes on startup, check that `GROQ_API_KEY`, `GOOGLE_API_KEY`, and `PINECONE_API_KEY` are present in the environment.
- If Pinecone index creation fails, ensure your Pinecone key has the required permissions and that your Pinecone account supports the chosen spec/region.

## Contributing

If you want me to add:
- a `.env.example`,
- CI for tests/deploy (GitHub Actions),
- automated ingestion script improvements,
tell me which and I will add them and push the change.

---

Frontend (UI) repository: https://github.com/farhan32742/HEC_Hackathon_project_frontend.git

