# MachineMind - AI-Assisted Predictive Maintenance

MachineMind is an AI-assisted predictive maintenance and failure investigation system. It combines machine-learning models, anomaly detection, explainable AI, document retrieval, and an investigation agent to help users analyse machine sensor readings and understand potential maintenance risks.

> **Important:** MachineMind is a decision-support prototype. Its predictive models are trained and evaluated using the synthetic AI4I 2020 dataset. Results do not establish real-world industrial performance. It must not be used as the sole basis for machine operation, maintenance, or safety decisions.

## Features

- **Failure prediction:** Machine-learning models analyse sensor readings and estimate machine failure risk.
- **Anomaly detection:** Identifies unusual sensor patterns.
- **Explainable AI:** Uses SHAP-based explanations to show influential features.
- **AI investigation agent:** Coordinates prediction, anomaly detection, evidence checks, document retrieval, and report generation.
- **Document retrieval:** Uses embeddings and ChromaDB to retrieve relevant maintenance information.
- **Investigation reports:** Produces structured reports with evidence references and uncertainty statements.
- **REST API:** FastAPI backend with API-key authentication.
- **Interactive dashboard:** Streamlit interface for uploads, analysis, reports, document search, and investigation history.
- **Persistent records:** PostgreSQL database with Alembic migrations.

## Architecture

```text
                  User
                   |
          Streamlit Dashboard
                   |
              FastAPI API
                   |
       +-----------+-----------+
       |           |           |
   Prediction   Anomaly    Investigation
    Models     Detection       Agent
       |           |           |
       +-----------+-----------+
                   |
          Explainable AI (SHAP)
                   |
          Document Retrieval
          (Embeddings + ChromaDB)
                   |
          Evidence Validation
                   |
          Investigation Report
                   |
              PostgreSQL
```

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.11 |
| Machine Learning | pandas, NumPy, scikit-learn |
| Explainability | SHAP |
| Imbalanced Learning | imbalanced-learn |
| RAG | Sentence Transformers, ChromaDB |
| Agent Workflow | LangGraph |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit, Plotly |
| Database | PostgreSQL, SQLAlchemy |
| Migrations | Alembic |
| Testing | pytest |

## Project Structure

api/                 # FastAPI application and routes
db/                  # Database models and migrations
docs/                # Project documentation
frontend/            # Streamlit dashboard
src/machinemind/
  agent/             # Investigation workflow
  ml/                # Prediction and anomaly models
  rag/               # Document indexing and retrieval
  tools/             # Validation and shared resources
data/                # Dataset and generated data
documents/           # Maintenance reference documents
models/              # Trained model artefacts
reports/             # Evaluation results and reports
scripts/             # Training and evaluation scripts
tests/               # Automated tests
requirements.txt
requirements-lock.txt
pyproject.toml
alembic.ini

## Setup

### 1. Requirements

- Python 3.11
- PostgreSQL
- Git
- Windows, Linux, or macOS

### 2. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/machinemind.git
cd machinemind
```

Replace the repository URL with the actual public repository URL when available.

### 3. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 5. Configure environment variables

Create a local `.env` file:

```powershell
Copy-Item .env.example .env
```

Generate a secure API key:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Update `.env` with your database credentials and generated key:

```env
DATABASE_URL=postgresql+psycopg://machinemind:YOUR_PASSWORD@localhost:5432/machinemind
API_KEY=YOUR_GENERATED_API_KEY
MAX_UPLOAD_MB=5
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
LLM_TIMEOUT_S=180
API_URL=http://127.0.0.1:8000
```

Never commit `.env` or expose your API key.

### 6. Initialize the database

Create a PostgreSQL database named `machinemind` and configure the connection string in `.env`.

Apply migrations:

```bash
alembic upgrade head
```

## Running MachineMind

Open separate terminals from the project root.

### Terminal 1 - Start the API

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

API documentation:

- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/health

Protected API endpoints require the configured API key.

### Terminal 2 - Start the dashboard

```bash
streamlit run frontend/app.py
```

Open the local Streamlit URL shown in the terminal.

### Optional - Local LLM

MachineMind can connect to a locally running Ollama service for optional LLM-assisted report generation.

The default configuration uses `qwen2.5:1.5b`. The LLM integration is optional; template-based report generation remains available.


## Data Preparation and Model Setup

A fresh clone does not include the downloaded dataset, processed data splits, trained model artefacts, or ChromaDB index. Generate these locally before starting the API.

### 1. Download and prepare the dataset

```bash
python scripts/download_data.py
python scripts/make_split.py
```

This downloads and verifies the UCI AI4I 2020 dataset, then creates the training, validation, and test splits.

### 2. Train the prediction and anomaly models

```bash
python scripts/train.py
python scripts/train_anomaly.py
```

These scripts generate the model artefacts required by the application in the `models/` directory.

### 3. Build the document retrieval index

The synthetic maintenance documents and their source register are included in the repository.

```bash
python scripts/create_synthetic_corpus.py
python scripts/build_index.py
```

This creates the document corpus if necessary and builds the local ChromaDB index.

### 4. Run evaluation

After preparing the required datasets and model artefacts:

```bash
python scripts/compare_models.py
python scripts/eval_retrieval.py
python scripts/eval_agent.py
python scripts/eval_pipeline.py
```

Evaluation scripts may take additional time, particularly when loading machine-learning and embedding models.

**Note:** Model training and document indexing are local setup tasks. Their generated artefacts are not included in the Git repository.

## Testing

Run the automated test suite:

```bash
pytest -q
```

The latest recorded test run during project development:

- 122 passed, 1 skipped, 3 warnings

These results describe the local test environment at the time of execution.

## Evaluation and Limitations

Evaluation results are documented in [`reports/EVALUATION.md`](reports/EVALUATION.md), with additional measurements in the `reports/` directory.

The project uses the synthetic AI4I 2020 dataset (CC BY 4.0). Consequently:

- Model performance on synthetic data does not guarantee performance on real industrial equipment.
- Sensor distributions and failure patterns may differ across machines and operating environments.
- Risk scores are not calibrated probabilities unless explicitly validated as such.
- Anomaly detection identifies unusual patterns, not confirmed mechanical faults.
- Retrieved documents may not fully describe a particular machine or failure.
- Human review and independent engineering validation are required before maintenance decisions.

## Data Attribution

The AI4I 2020 Predictive Maintenance Dataset is used for experimentation and evaluation.

Dataset source: UCI Machine Learning Repository - AI4I 2020 Predictive Maintenance Dataset.

The dataset is licensed under CC BY 4.0. Refer to the dataset source and [`docs/DATA.md`](docs/DATA.md) for attribution and data-handling details.

## Future Improvements

- Validate models using real industrial sensor data.
- Improve probability calibration and threshold selection.
- Expand maintenance document coverage and retrieval evaluation.
- Improve deployment and monitoring workflows.
- Add continuous integration and automated quality checks.
- Evaluate performance across different machine types and operating conditions.

## License

Project licensing and third-party dependency notices should be reviewed before public distribution. Dataset licensing does not automatically determine the licence of this software project.

---

**MachineMind - AI-assisted predictive maintenance and evidence-based failure investigation.**
