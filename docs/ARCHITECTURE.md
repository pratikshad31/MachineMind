# MachineMind Architecture

## 1. Overview

MachineMind is an AI-assisted predictive maintenance and failure investigation prototype.

It combines machine-learning models, anomaly detection, explainability, document retrieval, and an investigation workflow behind a FastAPI backend with a Streamlit dashboard.

The application is designed to analyse uploaded machine sensor readings and generate structured investigation reports.

## 2. High-Level Architecture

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
       Service    Detection      Agent
          |           |           |
          +-----------+-----------+
                      |
              Explainability
                   (SHAP)
                      |
             Evidence Retrieval
                      |
             +--------+--------+
             |                 |
          ChromaDB         Similarity
        Document Index     Search (NN)
             |                 |
             +--------+--------+
                      |
              Evidence Validation
                      |
             Investigation Report
                      |
                 PostgreSQL
```

## 3. Main Components

### 3.1 Frontend

**Technology:** Streamlit and Plotly

The frontend provides:

- Dashboard and analysis overview
- Dataset upload and investigation
- Investigation report viewing
- Maintenance document search
- Investigation history

The frontend communicates with the backend through the API client.

### 3.2 Backend API

**Technology:** FastAPI and Pydantic

The API handles:

- API-key authentication for protected routes
- Dataset upload and validation
- Investigation requests
- Machine-related operations
- Document search
- Investigation history
- Health checks

The API loads shared model and retrieval resources through the `Resources` class.

### 3.3 Machine Learning

**Technology:** pandas, NumPy and scikit-learn

The machine-learning components include:

- Random Forest failure prediction
- Engineered sensor features
- Sigmoid probability calibration
- Validation-based decision threshold selection
- Isolation Forest anomaly detection

The failure model estimates risk from sensor readings. The anomaly detector identifies unusual patterns relative to its training reference data.

### 3.4 Explainable AI

**Technology:** SHAP

SHAP-based explanations help identify features that influence model predictions.

Explanations support investigation and should not be interpreted as proof of physical causation.

### 3.5 Investigation Agent

**Technology:** LangGraph

The investigation workflow coordinates the available tools and evidence.

Its steps can include:

1. Input validation
2. Failure prediction
3. Anomaly detection
4. Prediction explanation
5. Risk assessment
6. Measurement investigation
7. Document retrieval
8. Similarity search
9. Evidence validation
10. Report generation

The exact workflow can vary depending on the input and investigation conditions.

### 3.6 Retrieval-Augmented Generation

**Technology:** Sentence Transformers and ChromaDB

The retrieval system:

- Loads maintenance reference documents
- Splits documents into chunks
- Generates vector embeddings
- Stores embeddings in ChromaDB
- Retrieves relevant passages for investigation

The embedding model is `all-MiniLM-L6-v2`.

Optional Ollama integration supports local LLM-assisted narrative generation. Template-based reporting remains available.

### 3.7 Database

**Technology:** PostgreSQL, SQLAlchemy and Alembic

PostgreSQL stores persistent application records, including investigation-related information.

Alembic manages database schema migrations.

## 4. Shared Resources

The `Resources` class in `src/machinemind/tools/resources.py` loads shared resources:

- Failure prediction model
- Explainability pipeline
- Anomaly detection model
- Reference statistics
- Training reference observations

It also lazily initializes the SHAP explainer, document retriever, and nearest-neighbour index.

This avoids repeatedly loading expensive resources for every investigation.

## 5. Data Flow

A typical investigation follows this process:

1. A user uploads machine readings through the dashboard.
2. The frontend sends the request to the FastAPI backend.
3. The backend validates the input.
4. Prediction and anomaly detection analyse the readings.
5. Explainability and investigation tools examine relevant measurements.
6. Relevant maintenance documents and similar observations are retrieved.
7. Evidence validation checks the information used in the report.
8. The agent generates a structured investigation report.
9. Persistent investigation records are stored in PostgreSQL.

## 6. Security and Reliability

The application includes:

- API-key authentication for protected API operations
- Input validation and upload size limits
- PostgreSQL-backed persistence
- Database migrations
- Automated tests
- Evidence validation and uncertainty statements
- Template-based report fallback

These controls improve application reliability but do not make the prototype suitable for safety-critical deployment.

## 7. Important Limitations

MachineMind is trained and evaluated using synthetic AI4I 2020 data.

Its architecture demonstrates an end-to-end predictive maintenance workflow, but it does not establish real-world industrial accuracy, physical fault diagnosis, or operational safety.

Independent engineering validation and testing with representative real-world data are required before any operational deployment.