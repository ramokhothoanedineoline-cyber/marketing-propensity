# Architecture — Marketing Propensity MLOps

## System Overview

```
git push → Azure DevOps triggers azure-pipelines.yml
       │
  Stage 1: Code Quality & Tests        ← flake8 + ruff lint, py_compile, pytest
       │
  Stage 2: Infrastructure              ← Bicep deploys all Azure resources (main only)
       │                                   ├─ Storage Account
       │                                   │   ├─ batch-input/            (scoring input CSV)
       │                                   │   ├─ batch-predictions/      (predictions + monitoring)
       │                                   │   └─ (workspaceblobstore)    (AML managed)
       │                                   ├─ Azure ML Workspace
       │                                   │   └─ mktprop-devcompute      (scale-to-zero)
       │                                   ├─ Azure Container Registry
       │                                   └─ Azure Key Vault
       │
  Stage 3: Check Model in Registry     ← az ml model list → sets modelExists=true/false
       │
       ├── model already registered ──────────────────────────────┐
       │         (Stages 4+5 skipped)                             │
       │                                                          ▼
  Stage 4: Train Model                 ← AML job: pipeline_train.yml (skipped if exists)
       │                                   score_batch.py on mktprop-devcompute
       │                                   writes model.pkl → workspaceblobstore/paths/models/
       │
  Stage 5: Register Model              ← az ml model create → AML Model Registry
       │                                                          │
       └──────────────────────────────────────────────────────────┘
       ▼
  Stage 6: Batch Scoring               ← uploads score_data.csv → batch-input/
       │                                  AML job: pipeline_batch_score.yml
       │                                  score_batch.py on mktprop-devcompute
       │                                  writes predictions.csv →
       │                                    batch-predictions/predictions/predictions.csv
       ▼
  Stage 7: Model Monitoring            ← downloads predictions.csv from blob (account-key auth)
       │                                  runs monitor_model.py:
       │                                    · input drift (PSI, KS test, Jensen-Shannon)
       │                                    · prediction drift (score distribution)
       │                                    · performance metrics (accuracy, ROC-AUC, F1)
       │                                  uploads outputs → batch-predictions/monitoring/
       ▼
  monitoring_metrics_<ts>.json  →  Azure Blob Storage (batch-predictions/monitoring/)
  monitoring_report_<ts>.html   →  Azure Blob Storage (batch-predictions/monitoring/)
  monitoring-outputs artifact   →  Azure DevOps Pipeline Artifacts
```

---

## Component Descriptions

### Azure DevOps
Orchestrates all MLOps workflows via YAML pipeline definitions. Acts as the
single control plane for infrastructure deployment, model training, batch
scoring, and model monitoring. Uses a **self-hosted Linux agent** (`dineo-local-agent`
in the `self-hosted` pool) — no Microsoft-hosted agents are used.

### Azure ML Workspace (`mktprop-dev-mlw`)
- Stores experiments, runs, and job metrics (visible in AML Studio)
- Manages the model registry — versioned `marketing-propensity` model artefacts
- Hosts the compute cluster and the `batch_predictions_store` datastore

### AML Compute Cluster (`mktprop-devcompute`)
- Scale-to-zero: 0 nodes when idle (no cost between jobs)
- Used for both training (`pipeline_train.yml`) and batch scoring (`pipeline_batch_score.yml`)
- Automatically de-allocates after job completion

### AML Environment (`marketing-propensity-env`)
- Defined in `aml/environment.yml`
- Conda environment with Python 3.11, scikit-learn, pandas, numpy, joblib (pip-based deps)
- Docker image is built once by AML and cached; subsequent jobs reuse the cached image
- Version is bumped only when dependencies change

### Azure Blob Storage (`mktpropdevfq7lv6`)
Three containers serve distinct pipeline stages:

| Container | Purpose |
|---|---|
| `batch-input` | `score_data.csv` uploaded by Stage 6 before each AML scoring job |
| `batch-predictions` | `predictions/predictions.csv` written by AML job; `monitoring/` prefix holds monitoring outputs |
| *(workspaceblobstore)* | AML-managed; holds training data, model artefacts, and job outputs |

All blob operations in the pipeline authenticate with a **storage account key**
(retrieved via `az storage account keys list` using the SP's Contributor role).

### Azure Container Registry (`mktpropdevfq7lv6acr`)
Stores the Docker image built from `Dockerfile` by `deploy-pipeline.yml`.
AML workspace Managed Identity has AcrPull; no admin credentials are stored.

### Azure Key Vault
Holds workspace secrets. RBAC mode enabled (no legacy access policies).
AML Workspace SystemAssigned identity is granted access automatically by Bicep.

### AML Datastores
- **`workspaceblobstore`** — default AML datastore, used for training data and model outputs
- **`batch_predictions_store`** — registered in Stage 6; points to the `batch-predictions`
  blob container; `pipeline_batch_score.yml` writes predictions to
  `azureml://datastores/batch_predictions_store/paths/predictions/` (fixed path)

---

## Data Flow

### Training Flow
```
data/bank_marketing_data.csv
    │  (registered as bank-marketing-data AML data asset)
    ▼
AML pipeline job: pipeline_train.yml
    │  train.py on mktprop-devcompute
    ▼
workspaceblobstore/paths/models/model.pkl
    │  az ml model create
    ▼
AML Model Registry: marketing-propensity@<version>
```

### Batch Scoring Flow
```
data/score_data.csv
    │  az storage blob upload → batch-input/score_data.csv
    │  (registered as scoring-data AML data asset)
    ▼
AML pipeline job: pipeline_batch_score.yml
    │  score_batch.py on mktprop-devcompute
    │  reads marketing-propensity@latest from AML registry
    ▼
batch-predictions/predictions/predictions.csv
    │  az storage blob download (account-key auth)
    ▼
outputs/predictions.csv  (on the ADO agent)
```

### Monitoring Flow
```
outputs/predictions.csv          (from batch scoring above)
data/bank_marketing_data.csv     (reference distribution)
data/score_data.csv              (current batch input)
models/model.pkl                 (downloaded from AML registry)
    │
    ▼
monitor_model.py
    ├─ Input drift: PSI + KS test (numeric), Jensen-Shannon (categorical)
    ├─ Prediction drift: propensity_score distribution (mean, std, pos rate)
    └─ Performance: Accuracy, Precision, Recall, F1, ROC-AUC on eval set
    │
    ▼
monitoring_outputs/
    ├─ monitoring_metrics_<timestamp>.json
    └─ monitoring_report_<timestamp>.html
    │
    ▼
batch-predictions/monitoring/    (uploaded via az storage blob upload)
DevOps pipeline artifact: monitoring-outputs
```

---

## Security Design

- **Service principal (Contributor + User Access Administrator)** — used by Azure DevOps
  service connection; no client secrets stored in code or pipeline YAML
- **Storage account key auth** — blob upload/download uses `az storage account keys list`
  (SP has `Microsoft.Storage/storageAccounts/listKeys/action` via Contributor); avoids
  the need to grant Storage Blob Data Reader/Contributor RBAC separately
- **Key Vault RBAC mode** — access controlled via Azure RBAC, not access policies
- **`allowBlobPublicAccess: false`** — all blob containers are private
- **`minimumTlsVersion: TLS1_2`** — encrypted in transit
- **Non-root container** — Dockerfile uses a non-root `appuser`
- **No stored connection strings** — AML datastore credentials managed by AML workspace identity

---

## Mermaid Diagrams

### System Architecture

```mermaid
flowchart LR
    Developer[Developer] --> GitRepo[Git Repository]
    GitRepo --> DevOps[Azure DevOps CI/CD]
    DevOps --> Infra[Bicep Infrastructure Deployment]
    Infra --> AML[Azure ML Workspace]
    AML --> Training[Training Pipeline]
    Training --> Registry[Model Registry]
    Registry --> BatchScoring[Batch Scoring Pipeline]
    BatchScoring --> Predictions[Predictions in Blob Storage]
    Predictions --> Monitoring[Model Monitoring]
    Monitoring --> Metrics[Monitoring Metrics]
```

### Data Flow

```mermaid
flowchart LR
    TrainingData[Training Dataset] --> BlobTrain[Azure Blob Storage]
    BlobTrain --> TrainJob[Azure ML Training Job]
    TrainJob --> Model[Trained Model]
    Model --> Registry[Azure ML Model Registry]
    BatchInput[Batch Input Dataset] --> BatchJob[Azure ML Batch Scoring]
    Registry --> BatchJob
    BatchJob --> Predictions[Prediction Output]
    Predictions --> BlobPred[Azure Blob Storage]
```

### ML Lifecycle

```mermaid
flowchart TD
    DataCollection[Data Collection] --> DataPrep[Data Preparation]
    DataPrep --> Training[Model Training]
    Training --> Evaluation[Model Evaluation]
    Evaluation --> Registry[Model Registry]
    Registry --> Inference[Batch Inference]
    Inference --> PredictionStore[Prediction Storage]
    PredictionStore --> Monitoring[Model Monitoring]
    Monitoring --> DriftDetection[Drift Detection]
    DriftDetection --> Observability[Observability Dashboards]
```

### CI/CD Pipeline

```mermaid
flowchart LR
    CodePush[Code Push] --> Stage1[Code Quality & Tests]
    Stage1 --> Stage2[Infrastructure Deploy]
    Stage2 --> Stage3[Check Model Registry]
    Stage3 --> Stage4[Train Model]
    Stage4 --> Stage5[Register Model]
    Stage5 --> Stage6[Batch Scoring]
    Stage6 --> BatchPredictions[Predictions in Blob]
    BatchPredictions --> Monitoring[Model Monitoring]
```

### Model Monitoring Architecture

```mermaid
flowchart TD
    BatchScoring[Batch Scoring Job] --> PredictionFile[predictions.csv]
    PredictionFile --> BlobStorage[Azure Blob Storage]
    BlobStorage --> MonitorScript[monitor_model.py]
    MonitorScript --> InputDrift[Input Drift - PSI / KS / JS]
    MonitorScript --> PredictionDrift[Prediction Drift]
    MonitorScript --> PerformanceMetrics[Performance Metrics]
    InputDrift --> MonitoringMetrics[monitoring_metrics.json]
    PredictionDrift --> MonitoringMetrics
    PerformanceMetrics --> MonitoringMetrics
    MonitoringMetrics --> BlobMonitoring[batch-predictions/monitoring/]
    MonitoringMetrics --> Artifact[DevOps Pipeline Artifact]
```
