# Marketing Propensity Model — End-to-End MLOps on Azure

Predicts the likelihood of a bank customer subscribing to a marketing offer.
Built as a **production-grade MLOps solution** using Azure Machine Learning, Azure DevOps, and Azure Kubernetes Service.

---

## Architecture Overview

```
GitHub (source control)
       │
       ▼
Azure DevOps CI Pipeline          ← runs on every push to main (lint + smoke tests)
       │
       ├─── pipelines/train-pipeline.yml       (on-demand retraining)
       │         │
       │         ▼
       │    Azure ML Workspace
       │    └── Compute Cluster (cpu-cluster, scale-to-zero)
       │         └── train.py  →  model.pkl  →  AML Model Registry
       │
       ├─── pipelines/batch-score-pipeline.yml  (scheduled / manual)
       │         │
       │         ▼
       │    Download model from AML Registry
       │    └── score_batch.py  →  predictions.csv  →  Azure Blob Storage
       │
       └─── pipelines/deploy-pipeline.yml       (manual)
                 │
                 ▼
            Docker build  →  Azure Container Registry
                              └── kubectl apply  →  AKS (FastAPI /predict endpoint)
```

---

## Repository Structure

```
marketing-propensity/
│
├── .gitignore                  # Excludes venv/, *.pkl, outputs/, __pycache__/
├── .dockerignore               # Excludes data/, models/model.pkl, venv/ from image
├── Dockerfile                  # FastAPI inference service (python:3.10-slim)
├── README.md
├── requirements.txt            # Pinned dependencies
│
├── data/
│   └── bank_marketing_data.csv # Bank Marketing Dataset (UCI)
│
├── src/
│   ├── train/
│   │   └── train.py            # Training pipeline (load → validate → fit → save)
│   ├── score/
│   │   └── score_batch.py      # Batch scoring script (argparse CLI)
│   ├── serve/
│   │   └── app.py              # FastAPI real-time inference endpoint
│   ├── register_model.py       # Registers model with AML Model Registry
│   └── utils/
│       └── blob_utils.py       # Azure Blob Storage upload / download helpers
│
├── models/                     # Generated artifacts (model.pkl excluded from git)
│   ├── metrics.json
│   ├── classification_report.json
│   └── model_card.json
│
├── outputs/                    # Local batch scoring output (excluded from git)
│   └── predictions.csv
│
├── aml/
│   ├── environment.yml         # Azure ML conda environment definition
│   └── job_train.yml           # Azure ML command job for training
│
├── infra/
│   ├── main.bicep              # Bicep: Storage, Key Vault, ACR, AML, AKS (optional)
│   └── parameters.json         # Deployment parameters (dev defaults)
│
├── pipelines/│   ├── infra-pipeline.yml       # Azure DevOps: Bicep validation + deployment to ml-project-rg│   ├── train-pipeline.yml      # Azure DevOps: on-demand training pipeline
│   ├── batch-score-pipeline.yml # Azure DevOps: batch scoring (scheduled / manual)
│   └── deploy-pipeline.yml     # Azure DevOps: Docker build + AKS deployment
│
├── kubernetes/
│   ├── deployment.yaml         # AKS: Deployment with probes and resource limits
│   └── service.yaml            # AKS: LoadBalancer Service (port 80 → 5000)
│
└── azure-pipelines.yml         # CI: lint + smoke tests on every push to main
```

---

## Local Quick Start

### 1. Clone and set up

```bash
git clone https://github.com/ramokhothoanedineoline-cyber/marketing-propensity.git
cd marketing-propensity
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train the model

```bash
python src/train/train.py
# Artifacts saved to: models/model.pkl, metrics.json, classification_report.json, model_card.json
```

### 3. Run batch scoring

```bash
python src/score/score_batch.py
# Output saved to: outputs/predictions.csv
```

### 4. Run the real-time API locally

```bash
pip install fastapi uvicorn pydantic
uvicorn src.serve.app:app --host 0.0.0.0 --port 5000 --reload
# Docs: http://localhost:5000/docs
```

Sample request:

```bash
curl -s -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"instances": [{"age": 35, "balance": 2000, "day": 5, "campaign": 1,
        "pdays": -1, "previous": 0, "job": "admin.", "marital": "married",
        "education": "secondary", "default": "no", "housing": "yes",
        "loan": "no", "contact": "cellular", "month": "may", "poutcome": "unknown"}]}'
```

---

## Azure Deployment

### Step 1 — Provision Infrastructure

All resources deploy into the existing resource group **`ml-project-rg`**.

```bash
# One-time manual deploy (or let the infra-pipeline.yml ADO pipeline handle it)
az deployment group create \
  --resource-group ml-project-rg \
  --template-file  infra/main.bicep \
  --parameters     infra/parameters.json
```

Resources provisioned:
| Resource | Purpose |
|---|---|
| Storage Account | 4 containers: `training-data`, `batch-scoring-input`, `batch-prediction-outputs`, `models` |
| User-Assigned Managed Identity | Passwordless auth between AML, ACR, and Storage |
| Key Vault | Workspace secrets |
| Application Insights | Monitoring + logging |
| Container Registry | Docker images for inference |
| AML Workspace | Model registry, experiments, compute |
| AML Compute Cluster | `cpu-cluster` — scale-to-zero for training |
| AKS Cluster | Real-time inference (set `deployAks: true` in parameters.json) |

To include AKS for real-time deployment, set `"deployAks": true` in [infra/parameters.json](infra/parameters.json).

### Step 2 — Configure Azure DevOps

1. Create a **Variable Group** named `mlops-secrets` in Azure DevOps → Pipelines → Library
2. Add the following secrets:

| Variable | Description |
|---|---|
| `AZURE_SERVICE_CONNECTION` | ADO service connection to your Azure subscription |
| `AZURE_SUBSCRIPTION_ID` | Azure subscription ID |
| `AZURE_RESOURCE_GROUP` | Resource group name |
| `AZURE_TENANT_ID` | Azure Active Directory tenant ID |
| `AZURE_CLIENT_ID` | Service principal app ID |
| `AZURE_CLIENT_SECRET` | Service principal secret (mark as secret) |
| `AML_WORKSPACE_NAME` | Azure ML workspace name (from Bicep output) |
| `STORAGE_ACCOUNT_NAME` | Storage account name (from Bicep output) |
| `ACR_NAME` | Container registry name (from Bicep output) |
| `AKS_CLUSTER_NAME` | AKS cluster name (if deployAks = true) |
| `MODEL_VERSION` | Current model version number |

3. Register each pipeline in Azure DevOps pointing to its YAML file:
   - **Infra** → `pipelines/infra-pipeline.yml` ← triggers on changes to `infra/`
   - **CI** → `azure-pipelines.yml`
   - **Train** → `pipelines/train-pipeline.yml`
   - **Batch Score** → `pipelines/batch-score-pipeline.yml`
   - **Deploy** → `pipelines/deploy-pipeline.yml`

### Step 3 — Register AML Environment

```bash
az ml environment create \
  --file aml/environment.yml \
  --workspace-name <AML_WORKSPACE_NAME> \
  --resource-group <RESOURCE_GROUP>
```

### Step 4 — Run Training Pipeline

Trigger manually in Azure DevOps → Pipelines → **Train Marketing Propensity Model**.

This will:
- Submit `aml/job_train.yml` to the `cpu-cluster` compute cluster
- Save artifacts to Azure Blob Storage
- Register the model in AML Model Registry with ROC-AUC and metadata tags

### Step 5 — Deploy to AKS (Real-Time)

Trigger manually: Azure DevOps → Pipelines → **Deploy Marketing Propensity**.

```bash
# Verify deployment
kubectl get pods -l app=marketing-propensity
kubectl get svc  marketing-propensity-service
```

### Step 6 — Run Batch Scoring

Trigger manually or wait for the Monday 06:00 UTC schedule.
Predictions are written to: `predictions/<YYYY-MM-DD>/predictions.csv` in Azure Blob Storage.

---

## Model

| Property | Value |
|---|---|
| Algorithm | Logistic Regression |
| Framework | scikit-learn 1.3.0 |
| Dataset | Bank Marketing Dataset (UCI) — 4,566 rows |
| Target | `target` (yes=1 / no=0, customer subscribes) |
| ROC-AUC | 0.704 |
| Class balance | 11.6% positive |
| Features | 6 numeric + 9 categorical (15 total) |
| Leakage dropped | `duration`, `post_campaign_action` |

### Features

| Feature | Type | Description |
|---|---|---|
| `age` | numeric | Customer age |
| `balance` | numeric | Average yearly balance (EUR) |
| `day` | numeric | Day of month last contacted |
| `campaign` | numeric | Contacts during this campaign |
| `pdays` | numeric | Days since last previous contact (-1 = never) |
| `previous` | numeric | Number of previous contacts |
| `job` | categorical | Job type |
| `marital` | categorical | Marital status |
| `education` | categorical | Education level |
| `default` | categorical | Has credit in default |
| `housing` | categorical | Has housing loan |
| `loan` | categorical | Has personal loan |
| `contact` | categorical | Contact communication type |
| `month` | categorical | Last contact month |
| `poutcome` | categorical | Outcome of previous campaign |

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness probe — always 200 |
| `/ready` | GET | Readiness probe — 200 when model loaded |
| `/predict` | POST | Inference — returns predictions + propensity scores |
| `/docs` | GET | Swagger UI (auto-generated) |

---

## Key Design Decisions

- **No automatic retraining** — training is triggered only on demand to maintain human oversight of new model versions
- **Model stored in AML Registry** — versioned, tagged with `version`, `training_date`, `dataset_version`, ROC-AUC and build metadata; never stored in git
- **Managed Identity (User-Assigned)** — the scoring service, AML workspace, and AKS all authenticate to Storage and ACR via the same managed identity; no stored credentials anywhere
- **`DefaultAzureCredential`** — no hard-coded secrets anywhere in the codebase; uses service principal in CI/CD, Managed Identity in Azure
- **Scale-to-zero compute** — AML compute cluster scales to 0 nodes when idle, minimising cost
- **Batch + real-time** — batch scoring for scheduled campaigns; FastAPI endpoint for real-time propensity lookups
