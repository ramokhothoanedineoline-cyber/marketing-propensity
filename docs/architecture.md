# Architecture — Marketing Propensity MLOps

## System Overview

```
Azure DevOps
│
├─[infra-pipeline.yml]────────► Bicep Templates → Azure Resource Group
│                                   ├─ Storage Account
│                                   │   ├─ training-data/       (input CSVs)
│                                   │   ├─ batch-input/         (scoring input)
│                                   │   ├─ batch-predictions/   (output CSVs)
│                                   │   └─ models/              (model artefacts)
│                                   ├─ Azure ML Workspace
│                                   │   └─ cpu-cluster          (scale-to-zero)
│                                   ├─ Azure Container Registry
│                                   ├─ Azure Key Vault
│                                   ├─ Application Insights
│                                   └─ AKS Cluster  (optional)
│
├─[train-pipeline.yml]────────► AML Training Job (cpu-cluster)
│                                   │
│                                   ▼
│                               model.pkl → AML Model Registry
│
├─[batch-score-pipeline.yml]──► Download Model from Registry
│                                   │
│                                   ▼
│                               score_batch.py  →  batch-predictions/
│
└─[deploy-pipeline.yml]──────► Docker Build → ACR → AKS (FastAPI /predict)
```

---

## Component Descriptions

### Azure DevOps
Orchestrates all MLOps workflows via YAML pipeline definitions. Acts as the
single control plane for infrastructure deployment, model training, batch
scoring, and container deployment.

### Azure ML Workspace
- Stores experiments, runs, and metrics
- Manages the model registry (versioned artefacts with tags)
- Provides the compute cluster for training and scoring jobs

### AML Compute Cluster (`cpu-cluster`)
- Scale-to-zero: 0 nodes when idle (no cost between jobs)
- Scales to up to 4 `Standard_DS3_v2` nodes during job execution
- Automatically de-allocates 120 seconds after job completion

### Azure Blob Storage
Four containers serve distinct pipeline stages:

| Container | Purpose |
|---|---|
| `training-data` | Raw CSV input for training jobs |
| `batch-input` | Data files uploaded before each batch scoring run |
| `batch-predictions` | Output prediction CSVs written by `score_batch.py` |
| `models` | Serialised `model.pkl` artefacts (backup; registry is authoritative) |

### Azure Container Registry
Stores Docker images for the FastAPI real-time scoring service. The
Managed Identity has AcrPull and AcrPush roles, so no admin credentials
are ever stored.

### Azure Key Vault
Holds workspace secrets. RBAC mode is enabled (no legacy access policies).
The AML Workspace's SystemAssigned identity is automatically granted access.

### Application Insights + Log Analytics
Model serving metrics, request logs, and infrastructure telemetry flow here.

### Managed Identity (User-Assigned)
The scoring service and CI/CD pipelines authenticate to Storage and ACR using
this identity. No client secrets or connection strings are stored anywhere.

### AKS (Optional)
Hosts the FastAPI real-time scoring endpoint. Enabled by setting
`deployAks = true` in `infra/parameters.json`.

---

## Data Flow

### Training Flow
```
ADO agent
    │ az ml data create (uploads CSV → AML datastore)
    ▼
AML Workspace
    │ az ml job create --file aml/job_train.yml
    ▼
AML Compute Cluster
    │ python src/train/train.py
    ▼
model.pkl → az ml model create → AML Model Registry
```

### Batch Scoring Flow
```
ADO agent
    │ az storage blob upload (batch_input.csv → batch-input container)
    ▼
ADO agent downloads model  ←  AML Model Registry
    │
    ▼
ADO agent: python src/score/score_batch.py
    │
    ▼
predictions.csv → az storage blob upload → batch-predictions container
```

### Real-Time Scoring Flow (optional)
```
Developer
    │ ADO deploy pipeline
    ▼
Docker build → az acr build → Azure Container Registry
    │
    ▼
kubectl apply → AKS Deployment
    │
    ▼
HTTP /predict → FastAPI (src/serve/app.py) → propensity score
```

---

## Security Design

- **No stored credentials** — all service-to-service auth uses Managed Identity
- **`DefaultAzureCredential`** — Python code auto-selects the right credential
  (CLI in development, Managed Identity in Azure)
- **Key Vault RBAC mode** — access controlled via Azure RBAC, not access policies
- **`allowBlobPublicAccess: false`** — all blob containers are private
- **`minimumTlsVersion: TLS1_2`** — encrypted in transit
- **Non-root container** — Dockerfile uses a non-root `appuser`
