# LLM User Service — User Query & RAG Service

This repository implements the User Query & RAG Service: a FastAPI application
that accepts user questions, retrieves relevant document context (hybrid
retrieval), and produces LLM-powered answers. It is designed to run as a
standalone service or inside Kubernetes (EKS).

Key responsibilities:
- Accept user chat and query requests
- Perform hybrid retrieval (semantic search + optional reranking)
- Call an LLM via OpenRouter for final answer generation
- Serve a small frontend UI for chat and history
- Expose health and metrics endpoints for orchestration

## High-level Architecture
- FastAPI application exposing JSON APIs under `/api/user/*`.
- Router modules implement API endpoints (no new route files were added).
- PostgreSQL (with `pgvector`) stores embeddings and document chunks.
- OpenRouter (configured via `OPENROUTER_API_KEY`) is used for LLM calls.

## API Endpoints (namespaced)
All API endpoints are available under the `/api/user` prefix.

- `GET  /api/user/health` — Lightweight health check (suitable for liveness/readiness probes).
- `POST /api/user/chat` — Chat endpoint (RAG pipeline; returns answer only).
- `POST /api/user/query` — Full RAG pipeline (returns answer + chunks + metadata).
- `GET  /api/user/history` — Recent queries and responses (JSON).
- `GET  /api/user/metrics` — Small, inexpensive operational metrics (queries last 30 days, chunk count).
- `GET  /api/user/info` — Service info.

## UI Endpoints
The UI is served under `/api/user/ui` to keep frontend routes namespaced from APIs:

- `GET /api/user/ui/chat` — Chat UI (HTML)
- `GET /api/user/ui/history` — History UI (HTML)

Note: The application root (`/`) redirects to `/api/user/ui/chat`.

## Environment Variables
Create a `.env` file or set environment variables in your deployment.

Required:
- `DATABASE_URL` — PostgreSQL connection string (pgvector enabled). Example:
  `postgresql://user:pass@host:5432/dbname`
- `OPENROUTER_API_KEY` — API key for OpenRouter (used for LLM calls).

Optional:
- `OPENROUTER_MODEL` — LLM model to use (default set in code).

## Run Locally
Install dependencies and start the service using the included launcher:

```bash
pip install -r requirements.txt
python run.py
```

The UI will be reachable at `http://localhost:8001/api/user/ui/chat`.

## Monitoring & Additional Endpoints
The project exposes a small monitoring UI and a few lightweight JSON endpoints used by that UI.

- Monitor UI:
  - `/monitor` (legacy)
  - `/api/user/monitor` (namespaced)

- Monitoring JSON endpoints (available under both legacy and namespaced paths):
  - `/api/metrics/system` and `/api/user/metrics/system` — realtime system snapshot (CPU/memory/disk).
  - `/api/metrics/system-info` and `/api/user/metrics/system-info` — static system info (CPU counts, memory, uptime).
  - `/api/metrics/performance` and `/api/user/metrics/performance` — DB-derived performance metrics (total responses, avg latency, accuracy estimate, token totals).

These are intentionally lightweight and safe to poll frequently. `psutil` is used when available; otherwise the endpoints return safe default values.

## Kubernetes / EKS Notes
- Use `/api/user/health` for liveness and readiness probes. The endpoint is lightweight and returns HTTP 200 when the database connection check succeeds.
- Ensure the deployment sets `DATABASE_URL` and `OPENROUTER_API_KEY` as secrets or environment variables.
- Configure your Ingress to forward requests to the service; the application expects to be served under root, but all APIs are namespaced under `/api/user`.

Example probe configuration (Deployment YAML):

```yaml
livenessProbe:
  httpGet:
    path: /api/user/health
    port: 80
  initialDelaySeconds: 10
  periodSeconds: 10
readinessProbe:
  httpGet:
    path: /api/user/health
    port: 80
  initialDelaySeconds: 5
  periodSeconds: 10
```

## Notes and Best Practices
- This service is the "User Query & RAG Service" and should be paired with an ingestion pipeline that populates `document_chunks`.
- Keep `OPENROUTER_API_KEY` secret and rotate keys as needed.
- The `/api/user/metrics` endpoint is intentionally lightweight; for Prometheus metrics, integrate a proper metrics exporter.

