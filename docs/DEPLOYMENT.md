# MachineMind Deployment Guide

## 1. Deployment Overview

MachineMind consists of:

- Streamlit frontend
- FastAPI backend
- PostgreSQL database
- Machine-learning model artefacts
- ChromaDB document index
- Optional local Ollama service

This guide describes a local deployment. Production deployment requires additional security, monitoring, infrastructure, and engineering validation.

## 2. Prerequisites

Install:

- Python 3.11
- PostgreSQL
- Git

Ensure PostgreSQL is running and a database named `machinemind` is available.

## 3. Environment Setup

Clone the repository and open its root directory.

Create and activate a virtual environment.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### Linux/macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## 4. Configure Environment Variables

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Generate an API key:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Update `.env` with:

- PostgreSQL connection string
- Generated API key
- Upload size limit
- Optional Ollama connection settings

Never commit `.env` or expose API credentials.

## 5. Prepare Data and Models

Download and verify the AI4I 2020 dataset:

```powershell
python scripts/download_data.py
```

Generate the dataset splits:

```powershell
python scripts/make_split.py
```

Train the failure prediction model:

```powershell
python scripts/train.py --model rf
```

Train the anomaly detection model:

```powershell
python scripts/train_anomaly.py
```

The model artefacts are generated locally and are not included in the Git repository.

## 6. Build the Document Index

The synthetic maintenance documents are included in the repository.

Build the ChromaDB index:

```powershell
python scripts/build_index.py
```

This generates embeddings and stores the document index locally.

## 7. Initialize PostgreSQL

Create the PostgreSQL database and configure `DATABASE_URL` in `.env`.

Apply the database migrations:

```bash
alembic upgrade head
```

The application uses explicit migrations by default rather than automatically creating database tables.

## 8. Start the Backend

From the project root:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Available endpoints include:

- API documentation: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

Protected API routes require the configured API key.

The health endpoint reports basic database and resource availability. A healthy response does not guarantee that every application feature is operational.

## 9. Start the Frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/app.py
```

Open the local URL displayed in the terminal.

The dashboard communicates with the backend using the configured API URL.

## 10. Optional Ollama Integration

MachineMind can use a locally running Ollama service for optional LLM-assisted report generation.

The default model configuration is:

```text
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
```

Install and run Ollama separately if this feature is required.

Template-based report generation remains available without an LLM.

## 11. Troubleshooting

### Model artefacts missing

Run the dataset preparation and model training commands in Section 5.

### Document retrieval unavailable

Check that the ChromaDB index has been generated successfully.

### Database connection failure

Verify that PostgreSQL is running and `DATABASE_URL` contains the correct credentials and database name.

### API reports degraded health

Check database connectivity and whether the required model resources loaded successfully.

### Upload failures

Check the configured upload limit and the input dataset format.

## 12. Deployment Limitations

This guide describes a local development deployment, not a hardened production environment.

Before production use, additional work is required for:

- HTTPS and secure reverse-proxy configuration
- Secret management
- Database backups and recovery
- Access control and monitoring
- Resource and concurrency limits
- Production infrastructure testing
- Validation on representative industrial data

MachineMind is a decision-support prototype and must not be used as the sole basis for industrial maintenance or safety decisions.