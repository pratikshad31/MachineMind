# Data Documentation

## 1. AI4I 2020 Predictive Maintenance Dataset

MachineMind uses the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository for model development and evaluation.

- **Source:** [UCI Machine Learning Repository - AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i)
- **Dataset size:** 10,000 observations
- **Data type:** Synthetic industrial predictive-maintenance data
- **Licence:** CC BY 4.0

The dataset contains machine operating conditions, sensor measurements, and failure labels. It is used to demonstrate predictive modelling and investigation workflows.

## 2. Download and Verification

From the project root, run:

```powershell
python scripts/download_data.py
```

The script:

1. Downloads the dataset from the UCI repository if it is not already present.
2. Extracts the CSV into `data/raw/ai4i2020.csv`.
3. Checks required columns.
4. Checks the expected row count of 10,000.
5. Calculates and displays the SHA-256 checksum.

To download the dataset again:

```powershell
python scripts/download_data.py --force
```

## 3. Data Preparation

Generate the training, validation, and test splits:

```powershell
python scripts/make_split.py
```

The current split configuration produces:

| Split | Rows |
|---|---:|
| Training | 7,000 |
| Validation | 1,500 |
| Test | 1,500 |
| **Total** | **10,000** |

The project uses a fixed random seed for reproducibility.

The training split is used for model fitting. The validation split supports model selection, calibration, and threshold selection. The test split is reserved for final evaluation.

## 4. Generated Model Artefacts

The following commands generate the model files required by the application:

```powershell
python scripts/train.py --model rf
python scripts/train_anomaly.py
```

Generated artefacts include:

- `models/failure_model.joblib`
- `models/failure_explain_pipeline.joblib`
- `models/failure_model_meta.json`
- `models/anomaly_iforest.joblib`
- `models/reference_stats.json`

These generated model files are excluded from Git and must be recreated locally.

## 5. Synthetic Maintenance Documents

MachineMind includes 14 original synthetic maintenance reference documents under `documents/`.

They cover topics such as:

- Tool wear and overheating
- Power and rotational speed
- Lubrication and bearings
- Anomaly triage
- Safety and operating limits
- Data quality and maintenance records

These documents are illustrative project material. They are not manufacturer manuals, certified maintenance procedures, or verified industrial operating standards.

The `documents/SOURCES.md` file provides the document source register.

Build the local ChromaDB index:

```powershell
python scripts/build_index.py
```

The indexing process chunks the documents, generates embeddings using `all-MiniLM-L6-v2`, and stores the resulting index in `chroma_db/`.

The index is generated locally and is excluded from Git.

## 6. Data Storage and Git

The following directories contain local or generated data and are excluded from version control:

- `data/raw/`
- `data/processed/` (except `.gitkeep`)
- `data/uploads/`
- `chroma_db/`
- Generated files under `models/`

Do not commit private, confidential, or personally identifiable data.

## 7. Limitations

The AI4I 2020 dataset is synthetic. It does not establish that the models will perform reliably on real industrial equipment.

Important limitations:

- Synthetic data distributions may differ from real sensor measurements.
- Failure patterns may vary across machine types and operating conditions.
- Model predictions and anomaly scores are estimates, not confirmed mechanical diagnoses.
- Retrieved synthetic documents do not replace manufacturer documentation or engineering procedures.
- Independent validation on representative real-world data is necessary before operational use.

MachineMind is a research and educational decision-support prototype, not a certified industrial safety or maintenance system.
