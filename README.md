# Marketing Propensity — MLOps on Azure

End-to-end **batch** MLOps solution for a binary marketing propensity model (bank-marketing dataset).  
The model is trained **locally** using `train.py`, the artifact is registered in Azure ML, and Azure ML is used exclusively for batch scoring.  
Infrastructure is provisioned with Bicep; the full CI/CD pipeline is orchestrated through Azure DevOps Pipelines.

---

## Table of Contents

1. [Project overview](#project-overview)
2. [Architecture](#architecture)
   - [System architecture diagram](#system-architecture-diagram)
   - [Data flow](#data-flow)
   - [ML lifecycle](#ml-lifecycle)
   - [CI/CD pipeline](#cicd-pipeline)
   - [Model monitoring architecture](#model-monitoring-architecture)
3. [Repository structure](#repository-structure)
4. [Prerequisites](#prerequisites)
5. [Windows setup notes](#windows-setup-notes)
6. [End-to-end setup guide](#end-to-end-setup-guide)
   - [Step 1 — Tool installation](#step-1--tool-installation)
   - [Step 2 — Azure account & resource group](#step-2--azure-account--resource-group)
   - [Step 3 — Azure DevOps project](#step-3--azure-devops-project)
   - [Step 4 — Clone the repository](#step-4--clone-the-repository)
   - [Step 5 — Set your resource names](#step-5--set-your-resource-names)
   - [Step 6 — Train the model (optional)](#step-6--train-the-model-optional)
   - [Step 7 — Set up the self-hosted agent](#step-7--set-up-the-self-hosted-agent)
   - [Step 8 — Create a service connection](#step-8--create-a-service-connection)
   - [Step 9 — Grant User Access Administrator](#step-9--grant-user-access-administrator)
   - [Step 10 — Create the variable group](#step-10--create-the-variable-group)
   - [Step 11 — Register the pipelines](#step-11--register-the-pipelines)
   - [Step 12 — Run the pipeline](#step-12--run-the-pipeline)
7. [Running the pipelines](#running-the-pipelines)
8. [What the pipeline does](#what-the-pipeline-does)
9. [Model monitoring](#model-monitoring)
10. [Running locally (no Azure)](#running-locally-no-azure)
11. [Model details](#model-details)
12. [Troubleshooting](#troubleshooting)
13. [Sources and references](#sources-and-references)

---

## How it works

```
  git push → Azure DevOps triggers azure-pipelines.yml
       │
  Stage 1: Code Quality & Tests        ← flake8 lint + pytest (every push)
       │
  Stage 2: Infrastructure              ← Bicep deploys all Azure resources (main only)
       │
  Stage 3: Check Model in Registry     ← queries AML: is marketing-propensity registered?
       │
       ├── model already registered ──────────────────────────────┐
       │         (Stages 4+5 skipped)                             │
       │                                                          ▼
  Stage 4: Train Model                 ← AML job: pipeline_train.yml (skipped if exists)
       │
  Stage 5: Register Model              ← registers AML datastore output (skipped if exists)
       │                                                          │
       └──────────────────────────────────────────────────────────┘
       ▼
  Stage 6: Batch Scoring               ← AML job runs score_batch.py (always runs)
       │
       ▼
  Stage 7: Model Monitoring            ← monitor_model.py: input drift, prediction drift, performance
       │
       ▼
  monitoring_metrics_<ts>.json  →  Azure Blob Storage (batch-predictions/monitoring/)
  monitoring_report_<ts>.html   →  Azure Blob Storage (batch-predictions/monitoring/)
```

**Key design decisions:**
- **Idempotent training** — the pipeline checks the AML model registry before training. If a model is already registered, Stages 4 and 5 are skipped automatically. The compute cluster is only used when a new model is needed.
- Stage 6 (Batch Scoring) **always runs** on every push to `main`, pulling `marketing-propensity@latest` regardless of whether training happened this run.
- Stage 7 (Model Monitoring) **always runs after Stage 6**, computing input data drift (PSI + KS test), prediction drift, and demonstration performance metrics. Outputs are uploaded to blob storage and published as a DevOps pipeline artifact.
- The **self-hosted agent** (your Linux machine or a Linux VM) runs the pipeline. Microsoft-hosted agents are not used because the free tier has no parallel jobs.
- All Azure resources are created automatically by Bicep on the first `git push` to `main`. You do not need to create them manually.

---

## Project Overview

This project is an end-to-end MLOps reference implementation on Azure for a binary classification model (bank-marketing term-deposit propensity). It covers:

- **Infrastructure as code** — all Azure resources are provisioned with Bicep and deployed automatically by the CI/CD pipeline.
- **Automated training** — the pipeline trains in Azure ML only when no model is registered; subsequent pushes skip training and go straight to scoring.
- **Batch inference** — every push to `main` runs `score_batch.py` on the AML compute cluster and writes `predictions.csv` to blob storage.
- **Model monitoring** — every scoring run is followed immediately by an automated drift analysis (PSI, KS test, Jensen-Shannon divergence) and performance check.

---

## Architecture

### System Architecture Diagram

The diagram below shows how the key components connect, from a developer code push all the way through to the monitoring metrics.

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

The diagram below traces data from the raw training dataset through inference outputs stored in Azure Blob Storage.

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

The full machine learning lifecycle, from raw data collection to observability.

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

Each code push to `main` triggers the following Azure DevOps pipeline stages.

```mermaid
flowchart LR

CodePush[Code Push] --> Stage1[Code Validation]

Stage1 --> Stage2[Docker Build]

Stage2 --> Stage3[Infrastructure Validation]

Stage3 --> Stage4[Infrastructure Deployment]

Stage4 --> Stage5[Push Docker Image to ACR]

Stage5 --> Stage6[Run Azure ML Job]

Stage6 --> BatchPredictions[Batch Predictions]

BatchPredictions --> Monitoring[Model Monitoring]
```

### Model Monitoring Architecture

After every batch scoring run, the monitoring script analyses drift and performance and persists the results.

```mermaid
flowchart TD

BatchScoring[Batch Scoring Job] --> PredictionFile[Predictions File]

PredictionFile --> BlobStorage[Azure Blob Storage]

BlobStorage --> MonitorScript[Monitoring Script]

MonitorScript --> InputDrift[Input Drift Detection]

MonitorScript --> PredictionDrift[Prediction Drift Detection]

MonitorScript --> PerformanceMetrics[Performance Metrics]

InputDrift --> MonitoringMetrics[Monitoring Metrics]

PredictionDrift --> MonitoringMetrics

PerformanceMetrics --> MonitoringMetrics

MonitoringMetrics --> Dashboard[Monitoring Dashboard]
```

---

## Running the Pipelines

The `azure-pipelines.yml` file runs automatically on every push to `main`. There are also four standalone pipelines for manual use:

| Pipeline | YAML path | Trigger |
|----------|-----------|---------|
| `marketing-propensity` | `azure-pipelines.yml` | Automatic on push to `main`, `feature/*`, `bugfix/*` |
| `Infra` | `pipelines/infra-pipeline.yml` | Manual only |
| `Train` | `pipelines/train-pipeline.yml` | Manual only |
| `BatchScore` | `pipelines/batch-score-pipeline.yml` | Manual + weekly Monday 06:00 UTC |
| `Deploy` | `pipelines/deploy-pipeline.yml` | Manual only |

To trigger a run manually, go to **Azure DevOps → Pipelines**, select the pipeline, and click **Run pipeline**.

---

## Repository Structure

```
infra/
  main.bicep              Entry point — calls all sub-modules
  storage.bicep           Storage Account + 4 blob containers + RBAC
  keyvault.bicep          Key Vault
  acr.bicep               Container Registry + AcrPull/AcrPush grants
  aml-workspace.bicep     AML Workspace + Compute Cluster + AcrPull grants
  parameters.json         Resource names and region — edit before first run

src/
  train.py                Local training script (run this before pushing)
  score_batch.py          Batch scoring script (runs inside AML job)
  register_model.py       Registers model.pkl in AML model registry

aml/
  environment.yml         Conda environment used by all AML jobs
  pipeline_batch_score.yml  AML pipeline job definition (visual DAG in Studio — batch scoring)
  pipeline_train.yml      AML pipeline job definition (visual DAG in Studio — training)
  job_batch_score.yml     AML command job definition for batch scoring (alternative)
  job_train.yml           AML command job definition for training (alternative)

pipelines/
  infra-pipeline.yml          Manual-only isolated Bicep deploy
  train-pipeline.yml          Manual-only training pipeline
  batch-score-pipeline.yml    Manual + weekly Monday 06:00 UTC scheduled scoring
  deploy-pipeline.yml         Manual-only container image build

data/
  bank_marketing_data.csv Source dataset (4,566 rows)
  train_data.csv          Training split (80%, 3,652 rows — stratified)
  score_data.csv          Scoring split (20%, 914 rows — held out)

models/
  model.pkl               Trained sklearn pipeline (committed after local training)
  metrics.json            ROC-AUC and evaluation metrics
  model_card.json         Model metadata

tests/
  conftest.py             Shared pytest fixtures
  test_train.py           Unit tests for train.py
  test_score.py           Unit tests for score_batch.py
  test_pipeline.py        End-to-end integration tests

azure-pipelines.yml       Main orchestrator pipeline (auto-triggered on push)
requirements.txt          Full Python dependencies (CI + AML environment)
requirements-local.txt    Minimal dependencies for local dev (no Azure SDK)
Dockerfile                Training container image
docker-compose.yml        Local end-to-end demo (train + score without Azure)
run_demo.sh               One-command local demo — Linux/macOS
run_demo.ps1              One-command local demo — Windows PowerShell
```

---

## Prerequisites

| Requirement | Where to get it |
|-------------|-----------------|
| Azure subscription with Owner or Contributor role | [portal.azure.com](https://portal.azure.com) — free trial works |
| Azure DevOps organisation (free tier is fine) | [dev.azure.com](https://dev.azure.com) — sign in with your Microsoft account |
| Azure CLI 2.50 or newer | [aka.ms/installazurecli](https://aka.ms/installazurecli) |
| Azure ML CLI extension | `az extension add --name ml --yes` (run once after installing Azure CLI) |
| Python 3.10 or newer | [python.org/downloads](https://www.python.org/downloads/) |
| Git | [git-scm.com](https://git-scm.com/downloads) |
| A Linux machine (or Linux VM) with internet access | Used as the self-hosted Azure DevOps agent — see [Step 7](#step-7--set-up-the-self-hosted-agent) |

> **Windows users:** Your Windows machine is used for local training and running Azure CLI commands. The self-hosted Azure DevOps **agent** must run on Linux (use WSL 2, a Linux VM in Azure, or any Linux server). See the [Windows setup notes](#windows-setup-notes) section below.

---

## Windows Setup Notes

If you are on a Windows machine, follow these notes in addition to the main steps below.

### Azure CLI on Windows

Download and run the MSI installer from [aka.ms/installazurecli](https://aka.ms/installazurecli).  
After installation, open a new **PowerShell** or **Command Prompt** window and verify:

```powershell
az --version
az extension add --name ml --yes
```

### Python on Windows

Download Python 3.10+ from [python.org](https://www.python.org/downloads/). During installation:
- Check **"Add Python to PATH"**
- Check **"Install pip"**

Verify in PowerShell:
```powershell
python --version
pip --version
```

### Git on Windows

Download from [git-scm.com](https://git-scm.com/downloads). Use **Git Bash** or PowerShell for git commands.

### Local training on Windows

Use PowerShell and replace forward slashes with backslashes where needed, or use Git Bash which handles Unix paths:

```powershell
# In PowerShell
cd marketing-propensity
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements-local.txt
python src\train.py --data_path data\train_data.csv --output_dir models
```

Or use the provided script:
```powershell
.\run_demo.ps1
```

### Self-hosted agent on Windows

The pipeline YAML is written for a **Linux** agent (bash scripts). Running the agent on Windows requires changing all `scriptType: bash` entries in `azure-pipelines.yml` to `scriptType: ps` and rewriting the inline scripts. **The recommended approach is to use WSL 2 instead:**

1. In PowerShell (as Administrator): `wsl --install`
2. Reboot, then open the **Ubuntu** app from the Start menu
3. Inside WSL 2, follow [Step 7](#step-7--set-up-the-self-hosted-agent) exactly as written

The WSL 2 Linux environment runs the agent as a Linux process so no script changes are needed. The agent will see your Windows filesystem under `/mnt/c/`.

---

## End-to-end Setup Guide

Complete these steps in order. Steps 1–6 are one-time. Steps 7–12 set up the pipeline.

---

### Step 1 — Tool installation

Install all tools listed in [Prerequisites](#prerequisites) on your local machine.

After installing Azure CLI, add the ML extension:
```bash
az extension add --name ml --yes
az bicep install        # installs Bicep transpiler (used by the pipeline)
```

Verify:
```bash
az --version            # must be 2.50+
az ml --help            # must show ml commands
python --version        # must be 3.10+
git --version
```

---

### Step 2 — Azure account & resource group

Sign in and create the resource group that will hold all Azure resources:

```bash
az login
az account show         # confirm the correct subscription is selected
```

If you have multiple subscriptions, set the one you want to use:
```bash
az account set --subscription "<YOUR_SUBSCRIPTION_ID>"
```

Create the resource group:
```bash
az group create --name ml-project-rg --location eastus
```

> You can use any region. `eastus` is the default. If you change it, update `"location"` in `infra/parameters.json` to match.

---

### Step 3 — Azure DevOps project

1. Go to [dev.azure.com](https://dev.azure.com) and sign in
2. Click **New organisation** if you don't have one, or select an existing one
3. Click **New project** → give it any name → **Create**
4. Note your organisation name — you'll need it as `<YOUR_ORG>` throughout this guide

---

### Step 4 — Clone the repository

In Azure DevOps, create a repository to host the code:

1. In your project → **Repos** → **Initialize** (or import from GitHub)
2. Clone it locally:

```bash
git clone https://dev.azure.com/<YOUR_ORG>/<YOUR_PROJECT>/_git/<YOUR_REPO>
cd <YOUR_REPO>
```

If you already have the code, add the Azure DevOps repo as a remote and push:
```bash
git remote add azdo https://dev.azure.com/<YOUR_ORG>/<YOUR_PROJECT>/_git/<YOUR_REPO>
git push azdo main
```

When prompted for credentials, use your Azure DevOps username and a PAT (see Step 3 of the old guide for how to create one with **Build**, **Code**, and **Agent Pools** scopes).

---

### Step 5 — Set your resource names

Open `infra/parameters.json`. You **must** change the three globally unique names to avoid conflicts with other Azure customers:

```json
{
  "parameters": {
    "prefix":              { "value": "mktprop-dev" },
    "location":            { "value": "eastus" },
    "storageAccountName":  { "value": "CHANGE_ME_unique123" },
    "keyVaultName":        { "value": "CHANGE_ME-kv" },
    "acrName":             { "value": "CHANGEMEacr" }
  }
}
```

| Field | Rules | Good example |
|-------|-------|--------------|
| `storageAccountName` | 3–24 **lowercase** alphanumeric only, globally unique | `jsmith2026stg` |
| `keyVaultName` | 3–24 alphanumeric + hyphens, globally unique | `jsmith2026-kv` |
| `acrName` | 5–50 alphanumeric only, globally unique | `jsmith2026acr` |
| `prefix` | Used to name all other resources; change if you want a different naming scheme | `mycompany-dev` |
| `location` | Azure region | `eastus`, `westeurope`, `australiaeast` |

> After you change `prefix`, the AML workspace will be named `<prefix>-mlw` and the compute cluster `<prefix>compute`. Update the variable group in Step 10 to match.

Save the file and commit it:
```bash
git add infra/parameters.json
git commit -m "chore: set resource names for my Azure subscription"
```

Do **not** push yet — complete Steps 6–11 first.

---

### Step 6 — Train the model (optional)

The pipeline trains automatically in Azure ML on the first run if no model is registered yet:
- Stage 3 detects registry is empty → Stage 4 trains on AML → Stage 5 registers → Stage 6 scores.

**You do not need to train locally before the first push.** Local training is useful for rapid iteration or verifying the model before triggering the pipeline:

```bash
# Create and activate a virtual environment
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Install ML dependencies only (no Azure SDK needed for training)
pip install -r requirements-local.txt

# Train — writes models/model.pkl and models/metrics.json
python src/train.py --data_path data/train_data.csv --output_dir models
```

> **Forcing a retrain via pipeline:** Stages 4 and 5 are skipped whenever the model is already registered. To force a retrain, delete all versions of `marketing-propensity` in Azure ML Studio (**Models** → `marketing-propensity` → delete all versions) then push to `main`.

---

### Step 7 — Set up the self-hosted agent

The Azure DevOps pipeline runs on a **self-hosted agent** — a process on a Linux machine that listens for jobs. This is required because the Azure DevOps free tier does not include parallel jobs for Microsoft-hosted agents.

**First, create the agent pool in Azure DevOps:**

1. Azure DevOps → **Project settings** (bottom-left) → **Agent pools** → **Add pool**
2. Type: **Self-hosted** → Name: `self-hosted` → **Create**

**Then, on your Linux machine (or WSL 2 on Windows):**

```bash
mkdir -p ~/azagent && cd ~/azagent

# Download the latest agent version
VER=$(curl -s https://api.github.com/repos/microsoft/azure-pipelines-agent/releases/latest \
      | python3 -c "import sys,json; print(json.load(sys.stdin)['tag_name'].lstrip('v'))")
curl -L "https://vstsagentpackage.azureedge.net/agent/${VER}/vsts-agent-linux-x64-${VER}.tar.gz" \
     -o agent.tar.gz
tar xzf agent.tar.gz

# Configure the agent
# Replace <YOUR_ORG> with your Azure DevOps organisation name
# Replace <YOUR_PAT> with a Personal Access Token that has:
#   Build: Read & execute
#   Code:  Read & write
#   Agent Pools: Read & manage
./config.sh \
  --unattended \
  --url   "https://dev.azure.com/<YOUR_ORG>" \
  --auth  pat \
  --token "<YOUR_PAT>" \
  --pool  "self-hosted" \
  --agent "$(hostname)-agent" \
  --replace

# Start the agent
nohup ./run.sh > ~/azagent.log 2>&1 &
tail -5 ~/azagent.log
# Expected last line: "Listening for Jobs"
```

To start the agent automatically when the machine reboots:
```bash
sudo ./svc.sh install
sudo ./svc.sh start
```

Verify the agent is online: Azure DevOps → **Project settings** → **Agent pools** → `self-hosted` → **Agents** tab — it should show **Online**.

**The agent machine also needs these tools installed:**
```bash
# Azure CLI
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash

# Azure ML CLI extension
az extension add --name ml --yes

# Python 3.10+
sudo apt-get install -y python3.10 python3.10-venv python3-pip

# Git (usually pre-installed)
sudo apt-get install -y git
```

---

### Step 8 — Create a service connection

The pipeline needs permission to deploy to your Azure subscription. This is done via a service connection in Azure DevOps.

1. Azure DevOps → **Project settings** → **Service connections** → **New service connection**
2. Select **Azure Resource Manager** → **Next**
3. Select **Service principal (automatic)** → **Next**
4. Set:
   - **Scope level:** Subscription
   - **Subscription:** select yours
   - **Resource group:** `ml-project-rg`
5. **Service connection name:** `azure-service-connection` (must be exactly this)
6. Check **Grant access permission to all pipelines** → **Save**

After saving, click the connection name → **Manage Service Principal** → copy the **Application (client) ID** — you will need it in the next step.

---

### Step 9 — Grant User Access Administrator

The Bicep deployment creates role assignments (e.g. AcrPull for the AML workspace identity). This requires the service principal to have **User Access Administrator** on the resource group, in addition to Contributor.

Find the service principal's **Object ID** (not the App ID):

```bash
# Replace <SP_APP_ID> with the Application (client) ID from Step 8
az ad sp show --id <SP_APP_ID> --query id -o tsv
```

Grant the role (requires Owner on the subscription or resource group):

```bash
az role assignment create \
  --assignee <SP_OBJECT_ID> \
  --role "User Access Administrator" \
  --scope /subscriptions/<YOUR_SUBSCRIPTION_ID>/resourceGroups/ml-project-rg
```

> This is a one-time step. Without it, Bicep will fail with `AuthorizationFailed on roleAssignments/write` in Stage 2.

---

### Step 10 — Create the variable group

The pipeline reads configuration from a variable group called `mlops-variables`.

Azure DevOps → **Pipelines** → **Library** → **+ Variable group**

Set the name to `mlops-variables` and add these variables:

| Variable | Value | Notes |
|----------|-------|-------|
| `AZURE_SERVICE_CONNECTION` | `azure-service-connection` | Must match the name from Step 8 exactly |
| `AZURE_SUBSCRIPTION_ID` | Your subscription ID (a GUID) | `az account show --query id -o tsv` |
| `AZURE_RESOURCE_GROUP` | `ml-project-rg` | The group created in Step 2 |
| `AZURE_LOCATION` | `eastus` | Must match `parameters.json` |
| `AML_WORKSPACE_NAME` | `<prefix>-mlw` | e.g. `mktprop-dev-mlw` for the default prefix |
| `STORAGE_ACCOUNT_NAME` | Your storage account name | The value set in `parameters.json` |
| `ACR_NAME` | Your container registry name | The value set in `parameters.json` |

Click **Allow access to all pipelines** → **Save**.

---

### Step 11 — Register the pipelines

In Azure DevOps → **Pipelines** → **New pipeline** for each YAML file below. When prompted, select **Azure Repos Git** → your repository → **Existing Azure Pipelines YAML file** and select the path.

| Pipeline name | YAML path | Trigger |
|---------------|-----------|---------|
| `marketing-propensity` | `azure-pipelines.yml` | Automatic on push to `main`, `feature/*`, `bugfix/*` |
| `Infra` | `pipelines/infra-pipeline.yml` | Manual only |
| `Train` | `pipelines/train-pipeline.yml` | Manual only |
| `BatchScore` | `pipelines/batch-score-pipeline.yml` | Manual + weekly Monday 06:00 UTC |
| `Deploy` | `pipelines/deploy-pipeline.yml` | Manual only |

---

### Step 12 — Run the pipeline

Now push the code to trigger the pipeline for the first time:

```bash
git push origin main
```

In Azure DevOps → **Pipelines** → **marketing-propensity** — you should see a run start within a few seconds.

**What happens on the first run (approximately 30–40 minutes total):**

| Stage | Duration | What it does |
|-------|----------|--------------|
| Stage 1: Code Quality | ~2 min | Installs dependencies, runs flake8 and pytest |
| Stage 2: Infrastructure | ~10 min | Bicep deploys Storage, Key Vault, ACR, AML Workspace, Compute Cluster |
| Stage 3: Check Model | <1 min | Queries AML registry — confirms no model registered yet |
| Stage 4: Train Model | ~15 min | Builds the AML conda environment, submits `pipeline_train.yml`, streams until training job completes |
| Stage 5: Register Model | ~1 min | Registers the trained model from the AML datastore output |
| Stage 6: Batch Scoring | ~10 min | Submits `pipeline_batch_score.yml` — scores 914 rows on the compute cluster, writes `predictions.csv` to blob storage |
| Stage 7: Model Monitoring | ~3 min | Downloads predictions, runs `monitor_model.py`, uploads `monitoring_metrics_<ts>.json` and `monitoring_report_<ts>.html` to blob storage |

**On subsequent runs** (model already registered): Stages 4 and 5 are skipped automatically. Total time is ~18 minutes (Stages 1–3 + 6–7 only).

After Stage 7 completes, monitoring outputs are in the `batch-predictions/monitoring/` prefix of your storage account. Browse them in the Azure portal: **Storage account** → **Containers** → `batch-predictions` → `monitoring/`. Predictions are at `batch-predictions/predictions/predictions.csv`.

You can also download the `monitoring-outputs` artifact directly from the Azure DevOps pipeline run page.

---

## What the Pipeline Does

### Stage 1 — Code Quality & Smoke Tests
Runs on every push and every pull request. Installs `requirements.txt`, runs `flake8` on `src/`, performs `py_compile` syntax checks on all three Python scripts, then runs `pytest tests/` (unit + integration tests). If this stage fails, all downstream stages are blocked.

### Stage 2 — Infrastructure Validation & Deployment
Runs on `main` branch only. Compiles `infra/main.bicep` with `az bicep build`, runs a `what-if` preview, then deploys incrementally with `az deployment group create`. On re-deployments, role assignments are skipped if they already exist (avoids HTTP 409 conflicts). All Azure resources are created here on the first run.

### Stage 3 — Check Model in Registry
Runs on `main` branch only, after Stage 2. Calls `az ml model list --name marketing-propensity` and sets the output variable `modelExists=true/false`. This controls whether Stages 4 and 5 execute. On every subsequent push after the first successful training run, Stages 4 and 5 are skipped automatically — making the pipeline idempotent.

### Stage 4 — Train Model in Azure ML *(skipped if model registered)*
Runs only when `modelExists=false`. Registers `aml/environment.yml` as a versioned AML environment asset (triggering a one-time Docker image build), registers `data/bank_marketing_data.csv` as the `bank-marketing-data` data asset, then submits `aml/pipeline_train.yml` as an AML pipeline job and **streams until the job completes**. The visual DAG in Azure ML Studio shows the single `train` step writing `model.pkl` and `metrics.json` to `workspaceblobstore/paths/models/`.

### Stage 5 — Register Model in Azure ML *(skipped if model registered)*
Runs only after Stage 4 succeeds. Calls `az ml model create --path azureml://datastores/workspaceblobstore/paths/models/model.pkl` to register the trained artifact as a versioned `custom_model` in the AML model registry.

### Stage 6 — Batch Prediction Pipeline
**Always runs** on `main` branch as long as Stage 3 succeeded and a registered model exists. 
1. Uploads `data/score_data.csv` to the `batch-input` blob container
2. Registers `score_data.csv` as an AML data asset (`scoring-data@latest`)
3. Registers `aml/environment.yml` as a versioned AML environment — on subsequent runs AML detects the version is cached and skips the image build entirely
4. Registers the `batch_predictions_store` AML datastore (points to the `batch-predictions` blob container)
5. Submits `aml/pipeline_batch_score.yml` as an AML pipeline job, which runs `score_batch.py` on the compute cluster using `marketing-propensity@latest`, and writes `predictions.csv` to the `batch_predictions_store` datastore

After the AML job completes, `predictions.csv` is available at `batch-predictions/predictions/predictions.csv` in blob storage — the output path is fixed in `pipeline_batch_score.yml` (`outputs.predictions.path: azureml://datastores/batch_predictions_store/paths/predictions/`). Stage 7 downloads it directly from that known path. Monitor AML job progress in **Azure ML Studio → Jobs**.

> **Pre-registering the environment manually** (useful before the first push):
> ```bash
> az ml environment create \
>   --file aml/environment.yml \
>   --resource-group ml-project-rg \
>   --workspace-name mktprop-dev-mlw
> ```
> After the first registration, all jobs reference `azureml:marketing-propensity-env@latest` and reuse the cached Docker image. Bump `version:` in `environment.yml` only when dependencies change.

### Stage 7 — Model Monitoring
Runs on `main` branch after Stage 6 (BatchPrediction) completes. Downloads `predictions.csv` from the fixed blob path `batch-predictions/predictions/predictions.csv` and runs `src/monitor_model.py`, which:

1. **Input data drift** — compares numeric feature distributions between the reference dataset (`data/bank_marketing_data.csv`) and the batch input (`data/score_data.csv`) using Population Stability Index (PSI) and the Kolmogorov–Smirnov two-sample test. Categorical features use Jensen–Shannon divergence. A mean PSI below 0.10 is stable; 0.10–0.25 is moderate; ≥ 0.25 is significant drift.

2. **Prediction drift** — analyses the distribution of `propensity_score` values in the latest `predictions.csv` (mean, std, positive rate, percentiles).

3. **Performance monitoring (demonstration)** — loads the registered model from the AML registry, runs inference on the labelled `data/train_data.csv` evaluation set, and computes Accuracy, Precision, Recall, F1, and ROC-AUC. Because real production ground-truth labels are not available in this project, this step uses the local evaluation dataset to demonstrate the pattern.

**Outputs:**

| File | Contents |
|------|----------|
| `monitoring_metrics_<timestamp>.json` | Structured JSON: timestamp, input/prediction drift scores, accuracy, ROC-AUC |
| `monitoring_report_<timestamp>.html` | Self-contained HTML report with per-feature drift table and summary cards |

Both files are uploaded to the `batch-predictions/monitoring/` prefix in your storage account and published as a **DevOps pipeline artifact** (`monitoring-outputs`) for download directly from the pipeline run UI.

**Running monitoring locally:**
```bash
python src/monitor_model.py \
  --reference_data data/bank_marketing_data.csv \
  --batch_input    data/score_data.csv \
  --predictions    outputs/predictions.csv \
  --eval_data      data/train_data.csv \
  --model_path     models/model.pkl \
  --output_dir     monitoring_outputs
```

---

## Running Locally (No Azure)

You can train the model and run batch scoring entirely on your laptop without any Azure account.

### Option A — One command

**Linux/macOS:**
```bash
chmod +x run_demo.sh
./run_demo.sh
```

**Windows (PowerShell):**
```powershell
.\run_demo.ps1
```

Both scripts create a `.venv`, install `requirements-local.txt`, train the model, and run batch scoring. Output files are written to `models/` and `outputs/`.

### Option B — Docker Compose

Requires Docker Desktop (Windows/macOS) or Docker Engine (Linux).

```bash
docker-compose up --build
```

### Option C — Manual steps

```bash
# Set up environment
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# or: .\.venv\Scripts\Activate.ps1  # Windows PowerShell

pip install -r requirements-local.txt

# Train
python src/train.py \
  --data_path  data/train_data.csv \
  --output_dir models

# Score
python src/score_batch.py \
  --data_path   data/score_data.csv \
  --model_path  models/model.pkl \
  --output_path outputs/predictions.csv
```

Outputs:
- `models/model.pkl` — trained sklearn pipeline
- `models/metrics.json` — ROC-AUC, F1, Precision, Recall
- `outputs/predictions.csv` — all rows with `prediction` (0/1) and `propensity_score` columns

---

## Model Details

| Property | Value |
|----------|-------|
| Dataset | UCI Bank Marketing (45,211 rows, 17 features) |
| Target | `target`: will the client subscribe to a term deposit? (yes → 1, no → 0) |
| Algorithm | Logistic Regression (scikit-learn) |
| Preprocessing | Numeric: `StandardScaler` + `SimpleImputer`; Categorical: `OneHotEncoder` |
| Evaluation | ROC-AUC, F1, Precision, Recall on 20% stratified test split |
| Features excluded | `duration` (post-call leakage), `post_campaign_action` |
| Serialisation | `joblib` — saved to `models/model.pkl` |

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `Variable group was not found or is not authorized` | Variable group not created or not linked to the pipeline | Create the group named `mlops-variables` and click **Allow access to all pipelines** |
| `No hosted parallelism has been purchased` | Microsoft-hosted agent with free tier (no parallel jobs) | Set up a self-hosted agent (Step 7) and ensure `pool: name: self-hosted` is in the YAML |
| `No agent found in pool self-hosted` | Agent not running or registered to wrong pool | On the agent machine: `cd ~/azagent && nohup ./run.sh > ~/azagent.log 2>&1 &`; check with `tail -5 ~/azagent.log` |
| `Resource group does not exist` | Deploying before creating the group | Run `az group create --name ml-project-rg --location eastus` |
| `StorageAccountAlreadyExists` | Storage account name taken globally by another Azure customer | Change `storageAccountName` in `infra/parameters.json` to something more unique |
| `KeyVaultAlreadyExists` | Key Vault name taken globally | Change `keyVaultName` in `infra/parameters.json` |
| `AuthorizationFailed on roleAssignments/write` in Stage 2 | Service principal has Contributor but not User Access Administrator | Run Step 9 to grant UAA to the SP object ID |
| `az ml: command not found` | Azure ML CLI extension not installed on the agent | On the agent machine: `az extension add --name ml --yes` |
| `models/model.pkl not found` in Stage 3 | Model not trained and committed before pushing | Run `python src/train.py` locally, then `git add models/ && git commit` |
| `ModuleNotFoundError: No module named 'numpy._core'` in AML job | Model was pickled with numpy ≥ 2.0 but AML environment has numpy < 2.0 | Ensure `aml/environment.yml` pins `numpy` to the same major version used for training |
| `ModuleNotFoundError: No module named 'numpy._core'` in Stage 7 monitoring | Agent's system Python (e.g. Anaconda) has numpy 1.x; monitoring pip install didn't pin versions | The pipeline now pins `numpy==2.4.3` and `scikit-learn==1.8.0` in the monitoring install step to match `aml/environment.yml` |
| `InconsistentVersionWarning` for sklearn in AML job | sklearn version mismatch between training and scoring environments | Ensure `aml/environment.yml` pins `scikit-learn` to the exact version used to train the model |
| Image build failed: `scikit-learn 1.8.0 requires python >=3.11` | `environment.yml` specifies `python=3.10` but scikit-learn 1.8.0 only has conda builds for Python >=3.11 | Change `python=3.10` → `python=3.11` in `aml/environment.yml` and move the four ML packages under a `pip:` subsection |
| Image build failed: `numpy=2.4.3 does not exist` | numpy 2.4.3 is a pip-only release — conda-forge does not carry it | Move `numpy==2.4.3` (and the other three packages) inside a `pip:` block under `dependencies:` in `environment.yml` |
| Image build failed (`20_image_build_log.txt`) | Other dependency conflict (e.g. `azureml-core` requires numpy < 2) or invalid base image tag | Remove unused Azure SDK packages from `environment.yml`; use only packages imported by `score_batch.py`; use only pip-based deps for the four ML packages |
| `Smoke test import error` | Dependencies not installed locally | `pip install -r requirements-local.txt` |
| `ModuleNotFoundError: scipy` in monitoring stage | scipy not installed locally | `pip install scipy` (the pipeline installs it automatically) |
| Monitoring outputs missing from blob storage | AML batch scoring job did not finish before the 20-minute wait | Check AML Studio → Jobs for the batch score job status; re-run the pipeline once it completes |
| AcrPull assignment not found (Stage 2 verify step) | Role assignment was not created by Bicep, or `az resource show` returned empty MI ID | Grant manually: `az role assignment create --assignee <WORKSPACE_MI_PRINCIPAL_ID> --role AcrPull --scope <ACR_RESOURCE_ID>` |

---

## Environment Variables Reference

You can set these environment variables to avoid passing flags on the command line when calling Python scripts directly:

| Variable | Used by | Description |
|----------|---------|-------------|
| `AZURE_SUBSCRIPTION_ID` | `register_model.py` | Azure subscription GUID |
| `AZURE_RESOURCE_GROUP` | `register_model.py` | Resource group name |
| `AML_WORKSPACE_NAME` | `register_model.py` | AML workspace name |
| `AZURE_CLIENT_ID` | `register_model.py` | Service principal application ID |
| `AZURE_CLIENT_SECRET` | `register_model.py` | Service principal password |
| `AZURE_TENANT_ID` | `register_model.py` | Azure AD tenant ID |

---

## Sources and References

This project was implemented using Azure MLOps best practices and draws inspiration from the following documentation and example repositories.

### Azure Documentation

- Microsoft. *Azure Machine Learning Documentation*  
  https://learn.microsoft.com/azure/machine-learning/

- Microsoft. *Azure DevOps Pipelines Documentation*  
  https://learn.microsoft.com/azure/devops/pipelines/

- Microsoft. *Azure CLI Documentation*  
  https://learn.microsoft.com/cli/azure/

- Microsoft. *Bicep Infrastructure as Code*  
  https://learn.microsoft.com/azure/azure-resource-manager/bicep/

- Microsoft. *MLOps v2 on Azure*  
  https://learn.microsoft.com/azure/architecture/ai-ml/guide/mlops-azure-machine-learning

### AI Tools Contribution

AI-assisted development tools were occasionally used during this project as productivity aids.

Their use was limited to supporting tasks such as:
- improving documentation clarity
- suggesting wording for README sections
- generating draft architecture diagrams
- assisting with troubleshooting error messages during development

The system architecture, infrastructure design, model development, CI/CD pipeline configuration, and monitoring implementation were designed and implemented independently.

AI tools used:
- GitHub Copilot
