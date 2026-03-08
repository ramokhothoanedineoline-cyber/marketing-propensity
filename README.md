# Marketing Propensity — MLOps on Azure

A production-style MLOps solution that deploys a marketing propensity model using **Azure Machine Learning** batch scoring, orchestrated end-to-end with **Azure DevOps** and **Bicep Infrastructure-as-Code**.

---

## Table of Contents

1. [Project Goal](#1-project-goal)
2. [Architecture Overview](#2-architecture-overview)
3. [Naming Convention](#3-naming-convention)
4. [Repository Structure](#4-repository-structure)
5. [Prerequisites](#5-prerequisites)
6. [Step-by-Step Deployment Guide](#6-step-by-step-deployment-guide)
   - [Step 1 — Clone the Repository](#step-1--clone-the-repository)
   - [Step 2 — Create an Azure Resource Group](#step-2--create-an-azure-resource-group)
   - [Step 3 — Configure Infrastructure Parameters](#step-3--configure-infrastructure-parameters)
   - [Step 4 — Set Up Azure DevOps](#step-4--set-up-azure-devops)
   - [Step 5 — Create the Variable Group](#step-5--create-the-variable-group)
   - [Step 6 — Register Azure DevOps Pipelines](#step-6--register-azure-devops-pipelines)
   - [Step 7 — Deploy Infrastructure](#step-7--deploy-infrastructure)
   - [Step 8 — Update Variable Group with Deployment Outputs](#step-8--update-variable-group-with-deployment-outputs)
   - [Step 9 — Run the Training Pipeline](#step-9--run-the-training-pipeline)
   - [Step 10 — Upload Batch Input Data](#step-10--upload-batch-input-data)
   - [Step 11 — Run the Batch Scoring Pipeline](#step-11--run-the-batch-scoring-pipeline)
7. [Running the Pipeline via Python SDK](#7-running-the-pipeline-via-python-sdk)
8. [Local Quick Start](#8-local-quick-start)
9. [Variable Group Reference](#9-variable-group-reference)
10. [Pipeline Reference](#10-pipeline-reference)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Project Goal

Train and deploy a Logistic Regression model that predicts the likelihood of a bank customer subscribing to a term deposit. The model is trained on the Bank Marketing dataset and deployed as a scheduled **batch scoring pipeline** in Azure Machine Learning.

---

## 2. Architecture Overview

```
Azure DevOps
│
├── [deploy-infrastructure.yml] ──► Bicep Templates
│                                        │
│                                        ▼
│                                   ml-project-rg
│                                   ├── Storage Account (marketingpropstg)
│                                   │   ├── training-data/        (input CSVs)
│                                   │   ├── batch-input/          (scoring queue)
│                                   │   ├── batch-predictions/    (output CSVs)
│                                   │   └── models/               (artefacts)
│                                   ├── Azure ML Workspace (marketingprop-mlw)
│                                   │   └── Compute Cluster (marketingpropcompute)
│                                   ├── Azure Container Registry (marketingpropacr)
│                                   ├── Azure Key Vault (marketingpropkv)
│                                   └── Application Insights (marketingpropai)
│
├── [train-model.yml] ────────────► AML Training Job
│                                        │
│                                        ▼
│                                   model.pkl → AML Model Registry
│
└── [batch-scoring.yml] ──────────► Download Model from Registry
                                         │
                                         ▼
                                    src/score_batch.py → batch-predictions/
```

---

## 3. Naming Convention

All resources follow a consistent naming pattern based on the project name **"marketing-propensity"**:

| Resource | Name | Scope |
|---|---|---|
| Azure ML Workspace | `marketingprop-mlw` | Resource group |
| Storage Account | `marketingpropstg` | Global (must be unique) |
| Container Registry | `marketingpropacr` | Global (must be unique) |
| Key Vault | `marketingpropkv` | Global (must be unique) |
| Application Insights | `marketingpropai` | Resource group |
| Compute Cluster | `marketingpropcompute` | Workspace |

> **If any globally-unique name is already taken**, append a short suffix (e.g. `marketingpropstg42`) in `infra/parameters.json`.

---

## 4. Repository Structure

```
marketing-propensity/
│
├── infra/
│   ├── main.bicep                  # Orchestration: calls all sub-modules
│   ├── storage.bicep               # Storage Account + blob containers
│   ├── aml-workspace.bicep         # AML Workspace + compute cluster
│   ├── acr.bicep                   # Azure Container Registry
│   ├── keyvault.bicep              # Azure Key Vault
│   └── parameters.json             # ← EDIT THIS before deploying
│
├── pipelines/
│   ├── deploy-infrastructure.yml   # Infra CI/CD (auto-triggered on infra/ changes)
│   ├── train-model.yml             # Model training (manual trigger)
│   └── batch-scoring.yml           # Batch scoring (manual or scheduled)
│
├── src/
│   ├── train.py                    # Model training script
│   ├── score_batch.py              # Batch scoring script
│   └── pipeline.py                 # AML pipeline orchestration (SDK v2)
│
├── aml/
│   ├── environment.yml             # Conda environment for AML compute
│   ├── job_train.yml               # AML command job definition
│   └── register_model.py           # Model registry helper (local use)
│
├── data/
│   └── bank_marketing_data.csv     # Training dataset
│
├── models/                         # Local model artefacts (git-ignored)
├── azure-pipelines.yml             # CI pipeline (runs on every push)
├── Dockerfile                      # Container image for real-time serving
└── requirements.txt                # Python dependencies
```

---

## 5. Prerequisites

Before you begin, ensure you have:

| Requirement | Version / Notes |
|---|---|
| Azure subscription | With Owner or Contributor access |
| Azure CLI | `az --version` ≥ 2.50 |
| Azure DevOps organisation | Free tier is sufficient |
| Git | Any recent version |
| Python | 3.10 (for local testing only) |

Install the Azure ML CLI extension:
```bash
az extension add --name ml --yes
```

---

## 6. Step-by-Step Deployment Guide

### Step 1 — Clone the Repository

```bash
git clone https://dev.azure.com/ramokhothoanedineo/marketing-propensity/_git/marketing-propensity
cd marketing-propensity
```

---

### Step 2 — Create an Azure Resource Group

```bash
az login
az account set --subscription "<YOUR_SUBSCRIPTION_ID>"

az group create \
  --name ml-project-rg \
  --location eastus
```

> You can use any Azure region. Replace `eastus` with your preferred location.

---

### Step 3 — Configure Infrastructure Parameters

Open `infra/parameters.json` and verify the values. The defaults follow the naming convention:

```json
{
  "parameters": {
    "prefix":              { "value": "marketingprop" },
    "location":            { "value": "eastus" },
    "storageAccountName":  { "value": "marketingpropstg" },
    "keyVaultName":        { "value": "marketingpropkv" },
    "acrName":             { "value": "marketingpropacr" }
  }
}
```

**If any globally-unique name is already taken**, add a short suffix:
```json
"storageAccountName": { "value": "marketingpropstg42" }
```

To check if a name is available:
```bash
az storage account check-name --name marketingpropstg
az acr check-name --name marketingpropacr
```

---

### Step 4 — Set Up Azure DevOps

#### 4a. Create or use an existing Azure DevOps project

Navigate to [https://dev.azure.com](https://dev.azure.com) and open your organisation. The project for this repo is **marketing-propensity**.

#### 4b. Create a Service Connection

1. Go to **Project Settings → Service Connections → New service connection**
2. Select **Azure Resource Manager → Service principal (automatic)**
3. Scope to your **Subscription** and set the **Resource Group** to `ml-project-rg`
4. Name it exactly: **`azure-service-connection`**
5. Tick **Grant access permission to all pipelines** → **Save**

> The service connection name is referenced by `$(AZURE_SERVICE_CONNECTION)` in all pipelines.

---

### Step 5 — Create the Variable Group

1. Go to **Pipelines → Library → + Variable group**
2. Name it exactly: **`mlops-variables`**
3. Add the following variables:

| Variable | Value | Secret? |
|---|---|---|
| `AZURE_SERVICE_CONNECTION` | `azure-service-connection` | No |
| `AZURE_SUBSCRIPTION_ID` | Your subscription ID | No |
| `AZURE_RESOURCE_GROUP` | `ml-project-rg` | No |
| `AZURE_LOCATION` | `eastus` | No |
| `AML_WORKSPACE_NAME` | *(leave blank — filled after Step 7)* | No |
| `STORAGE_ACCOUNT_NAME` | *(leave blank — filled after Step 7)* | No |
| `ACR_NAME` | *(leave blank — filled after Step 7)* | No |

4. Click **Save**.

---

### Step 6 — Register Azure DevOps Pipelines

Register each pipeline YAML file in Azure DevOps. You can do this via the UI or the Azure DevOps CLI.

#### Option A — Azure DevOps UI (recommended for first-time setup)

For each of the four pipeline files below:
1. Go to **Pipelines → New Pipeline**
2. Select **Azure Repos Git** → choose the `marketing-propensity` repository
3. Select **Existing Azure Pipelines YAML file**
4. Choose the YAML path from the table below
5. Click **Continue → Save** (do not run yet)

| Pipeline Name | YAML File |
|---|---|
| `1-CI` | `azure-pipelines.yml` |
| `2-Deploy-Infrastructure` | `pipelines/deploy-infrastructure.yml` |
| `3-Train-Model` | `pipelines/train-model.yml` |
| `4-Batch-Scoring` | `pipelines/batch-scoring.yml` |

#### Option B — Azure DevOps CLI

```bash
az devops configure --defaults \
  organization=https://dev.azure.com/<YOUR_ORG> \
  project=marketing-propensity

# Register each pipeline
az pipelines create --name "1-CI" \
  --yaml-path azure-pipelines.yml \
  --repository marketing-propensity --repository-type tfsgit \
  --branch main --skip-first-run

az pipelines create --name "2-Deploy-Infrastructure" \
  --yaml-path pipelines/deploy-infrastructure.yml \
  --repository marketing-propensity --repository-type tfsgit \
  --branch main --skip-first-run

az pipelines create --name "3-Train-Model" \
  --yaml-path pipelines/train-model.yml \
  --repository marketing-propensity --repository-type tfsgit \
  --branch main --skip-first-run

az pipelines create --name "4-Batch-Scoring" \
  --yaml-path pipelines/batch-scoring.yml \
  --repository marketing-propensity --repository-type tfsgit \
  --branch main --skip-first-run
```

---

### Step 7 — Deploy Infrastructure

**Trigger automatically:** Push any change to a file in `infra/` to the `main` branch — the `2-Deploy-Infrastructure` pipeline will trigger automatically.

**Trigger manually:**
1. Go to **Pipelines → 2-Deploy-Infrastructure → Run pipeline**
2. Select `main` branch → **Run**

Or deploy directly with the Azure CLI (no Azure DevOps required):
```bash
az deployment group create \
  --resource-group ml-project-rg \
  --template-file  infra/main.bicep \
  --parameters     infra/parameters.json
```

The deployment takes approximately **10–15 minutes**. When complete, the pipeline logs will print the output values you need for the next step.

---

### Step 8 — Update Variable Group with Deployment Outputs

After the infrastructure pipeline completes, copy the printed output values into the `mlops-variables` variable group:

```
AML_WORKSPACE_NAME   = marketingprop-mlw
STORAGE_ACCOUNT_NAME = marketingpropstg    (or your unique variant)
ACR_NAME             = marketingpropacr    (or your unique variant)
```

To retrieve outputs at any time:
```bash
az deployment group show \
  --resource-group ml-project-rg \
  --name main \
  --query properties.outputs
```

1. Go to **Pipelines → Library → mlops-variables**
2. Fill in `AML_WORKSPACE_NAME`, `STORAGE_ACCOUNT_NAME`, `ACR_NAME`
3. Click **Save**

---

### Step 9 — Run the Training Pipeline

1. Go to **Pipelines → 3-Train-Model → Run pipeline**
2. Leave **Force retrain** unchecked (or check it to overwrite an existing model)
3. Click **Run**

The pipeline will:
- Register `bank_marketing_data.csv` as an AML data asset
- Register the conda environment in AML
- Submit the training job to the `marketingpropcompute` cluster
- Stream logs until the job completes
- Register the trained `model.pkl` in the AML Model Registry as `marketing-propensity-model`

**Expected duration:** 15–30 minutes (includes cluster spin-up time).

To verify the model was registered:
```bash
az ml model list \
  --name           marketing-propensity-model \
  --workspace-name marketingprop-mlw \
  --resource-group ml-project-rg \
  -o table
```

---

### Step 10 — Upload Batch Input Data

Before running batch scoring, upload the input CSV to the `batch-input` blob container.

The input file must contain the same columns as the training data (without the `target` column).

```bash
# Use the training data as a test batch input
az storage blob upload \
  --account-name   marketingpropstg \
  --container-name batch-input \
  --name           batch_input.csv \
  --file           data/bank_marketing_data.csv \
  --auth-mode      login
```

---

### Step 11 — Run the Batch Scoring Pipeline

#### Option A — Azure DevOps pipeline (recommended)

1. Go to **Pipelines → 4-Batch-Scoring → Run pipeline**
2. Click **Run**

The pipeline will:
- Download the latest registered model from the AML Model Registry
- Download `batch_input.csv` from the `batch-input` blob container
- Run `src/score_batch.py` to generate predictions
- Upload `predictions.csv` to the `batch-predictions` blob container

Predictions are also published as a pipeline artefact accessible from the run page.

**Scheduled runs:** The pipeline is configured to run automatically every **Monday at 06:00 UTC** when there are changes on `main`.

#### Option B — Python SDK (programmatic submission)

```bash
pip install -r requirements.txt

python src/pipeline.py \
  --subscription_id <YOUR_SUBSCRIPTION_ID> \
  --resource_group  ml-project-rg \
  --workspace_name  marketingprop-mlw \
  --batch_input_path azureml://datastores/workspaceblobstore/paths/batch-input/batch_input.csv
```

To retrieve predictions from blob storage:
```bash
az storage blob download \
  --account-name   marketingpropstg \
  --container-name batch-predictions \
  --name           "<run_date>_build<id>/predictions.csv" \
  --file           predictions.csv \
  --auth-mode      login
```

---

## 7. Running the Pipeline via Python SDK

`src/pipeline.py` submits the batch scoring pipeline programmatically using the Azure ML SDK v2.

### Setup

```bash
pip install azure-ai-ml azure-identity
```

### Submit the pipeline

```bash
python src/pipeline.py \
  --subscription_id  $AZURE_SUBSCRIPTION_ID \
  --resource_group   ml-project-rg \
  --workspace_name   marketingprop-mlw \
  --model_name       marketing-propensity-model \
  --compute          marketingpropcompute \
  --batch_input_path azureml://datastores/workspaceblobstore/paths/batch-input/batch_input.csv
```

The script uses `DefaultAzureCredential`, which resolves credentials in this order:
1. Environment variables (`AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_TENANT_ID`)
2. Managed Identity (when running inside Azure)
3. Azure CLI (`az login`)

---

## 8. Local Quick Start

To train and score locally (no Azure required):

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python src/train.py \
  --data_path data/bank_marketing_data.csv \
  --output_dir models

# 4. Run batch scoring
python src/score_batch.py \
  --data_path   data/bank_marketing_data.csv \
  --model_path  models/model.pkl \
  --output_path outputs/predictions.csv
```

---

## 9. Variable Group Reference

The variable group `mlops-variables` must exist in Azure DevOps before running any pipeline:

| Variable | Description | Example Value |
|---|---|---|
| `AZURE_SERVICE_CONNECTION` | ADO service connection name | `azure-service-connection` |
| `AZURE_SUBSCRIPTION_ID` | Azure subscription ID | `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` |
| `AZURE_RESOURCE_GROUP` | Target resource group | `ml-project-rg` |
| `AZURE_LOCATION` | Azure region | `eastus` |
| `AML_WORKSPACE_NAME` | AML workspace name (from infra output) | `marketingprop-mlw` |
| `STORAGE_ACCOUNT_NAME` | Storage account name (from infra output) | `marketingpropstg` |
| `ACR_NAME` | Container registry name (from infra output) | `marketingpropacr` |

---

## 10. Pipeline Reference

| Pipeline | YAML File | Trigger | Purpose |
|---|---|---|---|
| `1-CI` | `azure-pipelines.yml` | Push to `main`, `feature/*`, `bugfix/*` | Lint + smoke tests |
| `2-Deploy-Infrastructure` | `pipelines/deploy-infrastructure.yml` | Push to `main` on `infra/**` changes | Deploy Bicep templates |
| `3-Train-Model` | `pipelines/train-model.yml` | Manual | Train model on AML, register in Model Registry |
| `4-Batch-Scoring` | `pipelines/batch-scoring.yml` | Manual or weekly Monday 06:00 UTC | Download model → score → upload predictions |

---

## 11. Troubleshooting

### "The storage account name is not available"
The name `marketingpropstg` is taken globally. Add a unique suffix in `infra/parameters.json`:
```json
"storageAccountName": { "value": "marketingpropstg42" }
```
Then update `STORAGE_ACCOUNT_NAME` in the `mlops-variables` variable group after redeployment.

### "No module named 'azureml'"
Run:
```bash
pip install -r requirements.txt
```

### "Model not found at models/model.pkl"
Train the model first:
```bash
python src/train.py --data_path data/bank_marketing_data.csv --output_dir models
```

### Training pipeline fails with "Compute not found"
Ensure the infrastructure has been deployed and the compute cluster `marketingpropcompute` exists in the workspace:
```bash
az ml compute show \
  --name           marketingpropcompute \
  --workspace-name marketingprop-mlw \
  --resource-group ml-project-rg
```

### "Authentication failed" on git push
Re-embed your PAT:
```bash
git remote set-url origin \
  "https://<USERNAME>:<PAT>@dev.azure.com/<ORG>/marketing-propensity/_git/marketing-propensity"
```

### Batch scoring pipeline fails with "No model named 'marketing-propensity-model'"
Run the training pipeline (`3-Train-Model`) first to register a model in the AML Model Registry.

