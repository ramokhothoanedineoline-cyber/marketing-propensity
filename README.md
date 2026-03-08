# Marketing Propensity — MLOps on Azure

A production-style MLOps solution for a binary classification model that predicts the likelihood of a bank customer subscribing to a term deposit.

Orchestrated end-to-end with **Azure DevOps** and **Azure Machine Learning**.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Repository Structure](#2-repository-structure)
3. [Model Summary](#3-model-summary)
4. [Local Quick Start](#4-local-quick-start)
5. [Assessment Deployment Guide](#5-assessment-deployment-guide)
   - [Prerequisites](#prerequisites)
   - [Step 1 — Fork and Clone](#step-1--fork-and-clone)
   - [Step 2 — Configure Infrastructure Parameters](#step-2--configure-infrastructure-parameters)
   - [Step 3 — Set Up Azure DevOps](#step-3--set-up-azure-devops)
   - [Step 4 — Deploy Infrastructure](#step-4--deploy-infrastructure)
   - [Step 5 — Update the Variable Group](#step-5--update-the-variable-group)
   - [Step 6 — Run the Training Pipeline](#step-6--run-the-training-pipeline)
   - [Step 7 — Run Batch Scoring](#step-7--run-batch-scoring)
   - [Step 8 — (Optional) Deploy Real-Time API](#step-8--optional-deploy-real-time-api)
6. [Variable Group Reference](#6-variable-group-reference)
7. [Pipeline Reference](#7-pipeline-reference)
8. [API Reference](#8-api-reference)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Architecture Overview

```
Azure DevOps
│
├─[infra-pipeline.yml]────────► Bicep Templates
│                                    │
│                                    ▼
│                             Azure Resource Group
│                             ├─ Storage Account
│                             │   ├─ training-data/         (input CSVs)
│                             │   ├─ batch-input/           (scoring queue)
│                             │   ├─ batch-predictions/     (output CSVs)
│                             │   └─ models/                (model artefacts)
│                             ├─ Azure ML Workspace
│                             │   └─ cpu-cluster (scale-to-zero)
│                             ├─ Azure Container Registry
│                             ├─ Azure Key Vault
│                             ├─ Application Insights
│                             └─ AKS Cluster  (optional)
│
├─[train-pipeline.yml]────────► AML Training Job
│                                    │
│                                    ▼
│                             model.pkl → AML Model Registry
│
├─[batch-score-pipeline.yml]──► Download Model from Registry
│                                    │
│                                    ▼
│                             score_batch.py → batch-predictions/
│
└─[deploy-pipeline.yml]──────► Docker Build → ACR → AKS
```

| Component | Role |
|---|---|
| Azure DevOps Pipelines | CI/CD orchestration |
| Azure ML Workspace | Experiment tracking, model registry, compute management |
| AML Compute Cluster | Scale-to-zero CPU cluster for training jobs |
| Azure Container Registry | Docker image store for the scoring service |
| Azure Blob Storage | Training data, batch inputs, prediction outputs, artefacts |
| Azure Key Vault | Workspace secrets |
| Application Insights | Monitoring and logging |
| AKS (optional) | Real-time inference endpoint (FastAPI) |
| Managed Identity | Passwordless auth — no stored credentials |

See [docs/architecture.md](docs/architecture.md) for detailed component descriptions.

---

## 2. Repository Structure

```
marketing-propensity/
│
├── infra/
│   ├── main.bicep                  # All Azure resources as Infrastructure as Code
│   └── parameters.json             # ← EDIT THIS before deploying
│
├── src/
│   ├── train/train.py              # Model training pipeline
│   ├── score/score_batch.py        # Batch scoring CLI script
│   ├── serve/app.py                # FastAPI real-time inference endpoint
│   ├── register_model.py           # AML Model Registry helper (local use)
│   └── utils/blob_utils.py         # Azure Blob Storage helpers
│
├── aml/
│   ├── environment.yml             # Conda environment for AML compute
│   └── job_train.yml               # AML command job definition
│
├── pipelines/
│   ├── infra-pipeline.yml          # ADO: deploy Bicep infrastructure
│   ├── train-pipeline.yml          # ADO: train and register model
│   ├── batch-score-pipeline.yml    # ADO: batch predictions (weekly + manual)
│   └── deploy-pipeline.yml         # ADO: build image and deploy to AKS
│
├── kubernetes/
│   ├── deployment.yaml             # AKS Deployment manifest
│   └── service.yaml                # AKS LoadBalancer Service
│
├── docs/
│   └── architecture.md             # Detailed architecture documentation
│
├── data/
│   └── bank_marketing_data.csv     # Bank Marketing Dataset (UCI, 4,566 rows)
│
├── models/                         # Generated artefacts (model.pkl not in git)
├── azure-pipelines.yml             # CI: lint + smoke tests on every push
├── Dockerfile                      # FastAPI scoring service image
├── requirements.txt                # Pinned Python dependencies
└── .amlignore                      # Files excluded from AML job uploads
```

---

## 3. Model Summary

| Property | Value |
|---|---|
| Algorithm | Logistic Regression (scikit-learn Pipeline) |
| Framework | scikit-learn 1.3.0 |
| Dataset | Bank Marketing (UCI) — 4,566 rows |
| Target | `target` (1 = subscribed, 0 = did not subscribe) |
| ROC-AUC | 0.704 |
| Class balance | ~11.6% positive |
| Features | 6 numeric + 9 categorical (15 total) |
| Leakage columns removed | `duration`, `post_campaign_action` |

---

## 4. Local Quick Start

No Azure account required to train and score locally.

```bash
# 1. Clone
git clone https://github.com/ramokhothoanedineoline-cyber/marketing-propensity.git
cd marketing-propensity

# 2. Create a virtual environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 3. Train the model
python src/train/train.py
# Output: models/model.pkl, models/metrics.json, models/classification_report.json

# 4. Run batch scoring
python src/score/score_batch.py
# Output: outputs/predictions.csv

# 5. Run the real-time API
uvicorn src.serve.app:app --host 0.0.0.0 --port 5000 --reload
# Docs: http://localhost:5000/docs
```

---

## 5. Assessment Deployment Guide

Follow these steps to reproduce the full MLOps solution in your own Azure subscription.

### Prerequisites

| Requirement | Notes |
|---|---|
| Azure subscription | Any tier — free account works for evaluation |
| Azure CLI ≥ 2.50 | `az --version` to check |
| Azure DevOps account | Free at [dev.azure.com](https://dev.azure.com) |
| Python 3.10 or 3.11 | For local steps |
| Git | Any recent version |

Install the Azure CLI on Ubuntu/Debian:

```bash
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
az login
```

---

### Step 1 — Fork and Clone

Fork this repository to your own GitHub account, then clone it:

```bash
git clone https://github.com/<your-username>/marketing-propensity.git
cd marketing-propensity
```

---

### Step 2 — Configure Infrastructure Parameters

Open `infra/parameters.json` and replace every `CHANGE_ME` placeholder with globally unique names.

```json
{
  "parameters": {
    "prefix":             { "value": "mktprop" },
    "location":           { "value": "eastus" },
    "storageAccountName": { "value": "mktpropYOURINITIALS123" },
    "keyVaultName":       { "value": "mktprop-kv-YOURINITIALS" },
    "acrName":            { "value": "mktpropYOURINITIALSacr" },
    "deployAks":          { "value": false }
  }
}
```

**Naming constraints — these resources must be globally unique across all of Azure:**

| Parameter | Constraints | Example |
|---|---|---|
| `storageAccountName` | 3–24 chars, **lowercase letters and digits only** (no hyphens) | `mktpropjd8f2` |
| `keyVaultName` | 3–24 chars, alphanumeric and hyphens | `mktprop-kv-jd8f` |
| `acrName` | 5–50 chars, **alphanumeric only** (no hyphens) | `mktpropjd8f2acr` |

**Tip:** Append your initials and a short random number to guarantee uniqueness.

> Set `"deployAks": true` only if you want to test real-time inference. This adds ~15 minutes of deploy time and incurs additional cost.

---

### Step 3 — Set Up Azure DevOps

#### 3a. Create an organisation and project

1. Go to [dev.azure.com](https://dev.azure.com) → **New organisation** (or reuse an existing one)
2. Create a new project: **marketing-propensity**

#### 3b. Create a Service Connection

Give Azure DevOps permission to deploy to your subscription:

1. **Project Settings → Service connections → New service connection**
2. Type: **Azure Resource Manager → Service principal (automatic)**
3. Scope: **Subscription** → select your subscription
4. Name it: **`azure-service-connection`**
5. Tick **Grant access permission to all pipelines → Save**

#### 3c. Create the Variable Group

1. **Pipelines → Library → + Variable group**
2. Name the group exactly: **`mlops-variables`**
3. Add these four variables now:

| Variable | Value |
|---|---|
| `AZURE_SERVICE_CONNECTION` | `azure-service-connection` |
| `AZURE_SUBSCRIPTION_ID` | Your subscription ID (`az account show --query id -o tsv`) |
| `AZURE_RESOURCE_GROUP` | Your chosen resource group name, e.g. `marketing-propensity-rg` |
| `AZURE_LOCATION` | Azure region matching `parameters.json`, e.g. `eastus` |

> The remaining variables (`AML_WORKSPACE_NAME`, `STORAGE_ACCOUNT_NAME`, `ACR_NAME`) are added in **Step 5** after infrastructure is deployed.

4. Click **Save**

#### 3d. Import the four pipelines

For each pipeline below, go to **Pipelines → New pipeline → GitHub → select your fork → Existing Azure Pipelines YAML file**:

| Pipeline name | YAML path |
|---|---|
| `infra-deploy` | `pipelines/infra-pipeline.yml` |
| `model-train` | `pipelines/train-pipeline.yml` |
| `batch-score` | `pipelines/batch-score-pipeline.yml` |
| `model-deploy` | `pipelines/deploy-pipeline.yml` |

---

### Step 4 — Deploy Infrastructure

**Option A — via the ADO pipeline (recommended):**

Run the **`infra-deploy`** pipeline: **Pipelines → infra-deploy → Run pipeline**

**Option B — directly from the Azure CLI:**

```bash
# Create the resource group
az group create \
  --name    <AZURE_RESOURCE_GROUP> \
  --location <AZURE_LOCATION>

# Validate (dry run — no resources created)
az bicep install
az deployment group validate \
  --resource-group <AZURE_RESOURCE_GROUP> \
  --template-file  infra/main.bicep \
  --parameters     infra/parameters.json

# Deploy
az deployment group create \
  --resource-group <AZURE_RESOURCE_GROUP> \
  --template-file  infra/main.bicep \
  --parameters     infra/parameters.json \
  --output         table
```

Deployment takes approximately **8–12 minutes**. When it completes, all resource names are printed in the outputs.

---

### Step 5 — Update the Variable Group

After deployment, retrieve the resource names:

```bash
az deployment group show \
  --resource-group <AZURE_RESOURCE_GROUP> \
  --name           main \
  --query          properties.outputs \
  --output         table
```

Add these values to the **`mlops-variables`** variable group:

| Variable | Bicep output key |
|---|---|
| `AML_WORKSPACE_NAME` | `amlWorkspaceName` |
| `STORAGE_ACCOUNT_NAME` | `storageAccountName` |
| `ACR_NAME` | `acrName` |
| `AKS_CLUSTER_NAME` | `aksClusterName` (only if `deployAks = true`) |

---

### Step 6 — Run the Training Pipeline

Trigger the **`model-train`** pipeline: **Pipelines → model-train → Run pipeline**

The pipeline:
1. Uploads `data/bank_marketing_data.csv` to AML as a versioned data asset
2. Registers the conda environment on AML compute (idempotent)
3. Submits a training job to `cpu-cluster` (~5–10 min on `Standard_DS3_v2`)
4. Streams logs and waits for completion
5. Downloads and registers the model as `marketing-propensity-model` in AML Model Registry

**Verify the registered model:**

```bash
az ml model list \
  --workspace-name <AML_WORKSPACE_NAME> \
  --resource-group <AZURE_RESOURCE_GROUP> \
  --output table
```

---

### Step 7 — Run Batch Scoring

#### 7a. Prepare the batch input file

The input file must have the same columns as the training data **without** the target column:

```bash
python - <<'EOF'
import pandas as pd
df = pd.read_csv('data/bank_marketing_data.csv', sep=';')
df.drop(columns=['y'], errors='ignore').to_csv('data/batch_input.csv', index=False)
print(f"Created data/batch_input.csv  ({len(df)} rows)")
EOF
```

#### 7b. Upload the batch input to blob storage

```bash
az storage blob upload \
  --account-name   <STORAGE_ACCOUNT_NAME> \
  --container-name batch-input \
  --name           batch_input.csv \
  --file           data/batch_input.csv \
  --auth-mode      login
```

#### 7c. Trigger the batch-score pipeline

**Pipelines → batch-score → Run pipeline**

The pipeline downloads the model, scores the input, and uploads results to `batch-predictions/`.

#### 7d. Retrieve prediction results

```bash
# List available prediction files
az storage blob list \
  --account-name   <STORAGE_ACCOUNT_NAME> \
  --container-name batch-predictions \
  --auth-mode      login \
  --output         table

# Download the predictions
az storage blob download \
  --account-name   <STORAGE_ACCOUNT_NAME> \
  --container-name batch-predictions \
  --name           <blob-name-from-list-above> \
  --file           predictions.csv \
  --auth-mode      login

head -5 predictions.csv
```

---

### Step 8 — (Optional) Deploy Real-Time API

> Requires `deployAks = true` in `infra/parameters.json` before infrastructure deployment, and `AKS_CLUSTER_NAME` set in the variable group.

Trigger **`model-deploy`**: **Pipelines → model-deploy → Run pipeline**

This builds the Docker image, pushes it to ACR, and performs a rolling AKS deployment.

```bash
# Get the external IP
kubectl get svc marketing-propensity-service

# Health check
curl http://<EXTERNAL-IP>/health

# Predict
curl -X POST http://<EXTERNAL-IP>/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35, "balance": 2000, "day": 5, "campaign": 1,
    "pdays": -1, "previous": 0, "job": "admin.", "marital": "married",
    "education": "secondary", "default": "no", "housing": "yes",
    "loan": "no", "contact": "cellular", "month": "may", "poutcome": "unknown"
  }'
```

---

## 6. Variable Group Reference

### Group name: `mlops-variables`

| Variable | Required by | Set when | Description |
|---|---|---|---|
| `AZURE_SERVICE_CONNECTION` | All pipelines | Before Step 4 | ADO service connection name |
| `AZURE_SUBSCRIPTION_ID` | All pipelines | Before Step 4 | Azure subscription ID |
| `AZURE_RESOURCE_GROUP` | All pipelines | Before Step 4 | Target resource group name |
| `AZURE_LOCATION` | Infra pipeline | Before Step 4 | Azure region (e.g. `eastus`) |
| `AML_WORKSPACE_NAME` | Train, Score | After Step 4 | From Bicep output `amlWorkspaceName` |
| `STORAGE_ACCOUNT_NAME` | Train, Score | After Step 4 | From Bicep output `storageAccountName` |
| `ACR_NAME` | Deploy | After Step 4 | From Bicep output `acrName` |
| `AKS_CLUSTER_NAME` | Deploy | After Step 4 | From Bicep output (if AKS enabled) |
| `MODEL_VERSION` | Deploy | After Step 6 | Current model version number |

---

## 7. Pipeline Reference

| File | Trigger | Purpose |
|---|---|---|
| `pipelines/infra-pipeline.yml` | Push to `infra/**` or manual | Deploy Bicep infrastructure |
| `pipelines/train-pipeline.yml` | Manual | Train model and register in AML |
| `pipelines/batch-score-pipeline.yml` | Manual + Monday 06:00 UTC | Run batch predictions |
| `pipelines/deploy-pipeline.yml` | Manual | Build Docker image and deploy to AKS |
| `azure-pipelines.yml` | Push to `main` | CI: lint and smoke tests |

---

## 8. API Reference

Endpoints served by the FastAPI scoring service (`src/serve/app.py`):

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness probe — always returns 200 OK |
| `/ready` | GET | Readiness probe — 200 when model is loaded |
| `/predict` | POST | Returns predicted class and propensity score |
| `/docs` | GET | Interactive Swagger UI |

---

## 9. Troubleshooting

**`storageAccountName` validation error during Bicep deploy**
> Storage account names must be 3–24 lowercase letters and digits only. Remove any hyphens or uppercase characters from your `storageAccountName` value.

**Key Vault name already exists**
> Key Vault has a 7-day soft-delete period. Purge the old vault or choose a new name:
> ```bash
> az keyvault purge --name <keyVaultName> --location <location>
> ```

**AML workspace deployment fails with "does not have authorization"**
> This is an RBAC propagation timing issue. The Bicep uses `SystemAssigned` identity for the AML workspace to avoid this. If it persists, wait 2–3 minutes and redeploy — ARM deployments are idempotent.

**Training job fails with `ModuleNotFoundError: sklearn`**
> The AML environment may not have been created yet. The `model-train` pipeline registers it automatically, or run:
> ```bash
> az ml environment create \
>   --file aml/environment.yml \
>   --workspace-name <AML_WORKSPACE_NAME> \
>   --resource-group <AZURE_RESOURCE_GROUP>
> ```

**Batch scoring fails — `batch_input.csv` not found**
> Upload the input file to the `batch-input` container first (Step 7b).

**`az ml` commands fail with "extension not found"**
> Install the Azure ML CLI extension:
> ```bash
> az extension add --name ml
> ```
