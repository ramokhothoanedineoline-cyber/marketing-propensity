# Marketing Propensity — MLOps on Azure

End-to-end **batch** MLOps solution for a binary marketing propensity model (bank-marketing dataset).  
The model is trained **locally** using `train.py`, the artifact is registered in Azure ML, and Azure ML is used exclusively for batch scoring.  
Infrastructure is provisioned with Bicep; the full pipeline is orchestrated through Azure DevOps Pipelines.

---

## Architecture

```
Data flow (batch-only — no real-time API)

  Local machine
          │  python src/train.py     (Logistic Regression pipeline)
          ▼
  models/model.pkl + metrics.json
          │
          ▼
  Azure ML model registry          (az ml model create — registers the local artifact)
          │
          ▼
  Batch scoring (score_batch.py)   (downloads registered model, scores full dataset)
          │  predictions + propensity scores for every row
          ▼
  predictions.csv  →  Azure Blob Storage (batch-predictions container)

Azure DevOps
├── Orchestrator Pipeline  (azure-pipelines.yml)            ← AUTO-TRIGGERED on push to main/feature/*
│     Stage 1: Code Quality & Smoke Tests              — every push + PR
│     Stage 2: Infrastructure Validation & Deployment  — main branch only
│     Stage 3: Register Model in Azure ML              — main branch only
│     Stage 4: Batch Prediction Pipeline               — main branch only
├── Infra Pipeline       (pipelines/infra-pipeline.yml)   — manual only (isolated infra ops)
├── Train Pipeline       (pipelines/train-pipeline.yml)   — manual only
└── Batch Score Pipeline (pipelines/batch-score-pipeline.yml) — manual + weekly Mon 06:00 UTC

Azure Resources (ml-project-rg)              — all provisioned by Stage 2 on first run
├── Azure ML Workspace       <prefix>-mlw
│   └── Compute Cluster      <prefix>compute     (Standard_DS3_v2, scales to 0 when idle)
├── Storage Account          <storageAccountName>     (set in infra/parameters.json)
│   ├── training-data        (raw CSVs)
│   ├── batch-input          (files to score)
│   ├── batch-predictions    (prediction outputs)
│   └── models               (serialised artefacts)
├── Container Registry       <acrName>
├── Key Vault                <keyVaultName>
├── Application Insights     <prefix>-ai
└── User-Assigned Identity   <prefix>-id
```

---

## Repository Structure

```
infra/
  main.bicep              Orchestration entry point — calls all modules
  storage.bicep           Storage Account + 4 containers + RBAC
  keyvault.bicep          Key Vault (RBAC mode)
  acr.bicep               Container Registry + AcrPull/AcrPush RBAC
  aml-workspace.bicep     AML Workspace + Compute Cluster
  parameters.json         Default parameter values

pipelines/
  infra-pipeline.yml          Bicep validate + deploy (manual only)
  train-pipeline.yml          Register data → train → register model (manual only)
  batch-score-pipeline.yml    Download model → score CSV → upload predictions (manual + scheduled)
  deploy-pipeline.yml         Container image build + ACR push via az acr build (manual only)

src/
  train.py                Standalone training script (Logistic Regression)
  score_batch.py          Batch scoring script
  register_model.py       Register trained model in AML registry

aml/
  environment.yml         AML environment definition (conda)
  job_train.yml           AML command job spec

data/
  bank_marketing_data.csv Source dataset (full, 4,566 rows)
  train_data.csv          Training split (80%, 3,652 rows — stratified)
  score_data.csv          Scoring split (20%, 914 rows — held out from training)

tests/
  conftest.py             Shared pytest fixtures (minimal DataFrame, trained pipeline)
  test_train.py           Unit tests for src/train.py
  test_score.py           Unit tests for src/score_batch.py
  test_pipeline.py        End-to-end integration tests (train → score → artefact checks)

azure-pipelines.yml       Orchestrator pipeline (5-stage, auto-triggered)
requirements.txt          Full Python dependencies (used in CI and Azure ML)
requirements-local.txt    Lightweight dependencies for local dev (no Azure SDK)
Dockerfile                Container image for the training environment (built via az acr build)
Dockerfile.local          Minimal image used by docker-compose for local batch demo
docker-compose.yml        Local end-to-end batch pipeline demo (train + score)
run_demo.sh               One-command local demo script (Linux/macOS)
run_demo.ps1              One-command local demo script (Windows PowerShell)
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Azure subscription | Owner or Contributor on `ml-project-rg` |
| Azure DevOps project | Free tier works — just needs the self-hosted agent |
| Azure CLI 2.50+ | `az --version` to check; Bicep installed automatically by pipelines |
| Python 3.10+ | Local training/scoring only |
| Docker | Local image builds only |
| Linux machine | For running the self-hosted agent |

---

## Setup

### 1 — Clone the repository

```bash
git clone https://dev.azure.com/<YOUR_ORG>/marketing-propensity/_git/marketing-propensity
cd marketing-propensity
```

If prompted, use your Azure DevOps username and a PAT as the password.

---

### 2 — Set your resource names

Open `infra/parameters.json`. Three fields must be **globally unique** across all of Azure — change them to avoid conflicts:

| Field | Rules | Example |
|-------|-------|---------|
| `storageAccountName` | 3–24 lowercase alphanumeric | `mycompanystg` |
| `keyVaultName` | 3–24 alphanumeric + hyphens | `mycompany-kv` |
| `acrName` | 5–50 alphanumeric | `mycompanyacr` |

You can also change the `prefix` value (default `mktprop-dev`) — it controls all other resource names.

---

### 3 — Create the Azure resource group

```bash
az login
az group create --name ml-project-rg --location eastus
```

---

### 4 — Create an Azure DevOps PAT

1. Azure DevOps → User settings (top-right) → **Personal access tokens** → **New Token**
2. Required scopes: **Build** (Read & execute) · **Code** (Read & write) · **Agent Pools** (Read & manage)
3. Copy the token — used in the next step.

---

### 5 — Set up the self-hosted agent

> First create the pool: Azure DevOps → **Project settings → Agent pools → Add pool** → Self-hosted, name it `self-hosted`.

```bash
mkdir -p ~/azagent && cd ~/azagent

# Download the latest agent
VER=$(curl -s https://api.github.com/repos/microsoft/azure-pipelines-agent/releases/latest \
      | python3 -c "import sys,json; print(json.load(sys.stdin)['tag_name'].lstrip('v'))")
curl -L "https://vstsagentpackage.azureedge.net/agent/${VER}/vsts-agent-linux-x64-${VER}.tar.gz" \
     -o agent.tar.gz
tar xzf agent.tar.gz

# Configure — replace <YOUR_ORG> and <YOUR_PAT>
./config.sh \
  --unattended \
  --url   "https://dev.azure.com/<YOUR_ORG>" \
  --auth  pat \
  --token "<YOUR_PAT>" \
  --pool  "self-hosted" \
  --agent "$(hostname)-agent" \
  --replace

# Start
nohup ./run.sh > ~/azagent.log 2>&1 &
tail -5 ~/azagent.log   # Expected: "Listening for Jobs"
```

To start automatically on reboot:
```bash
sudo ./svc.sh install && sudo ./svc.sh start
```

---

### 6 — Create a service connection

1. Azure DevOps → Project settings → **Service connections** → **New service connection**
2. Choose **Azure Resource Manager** → **Service principal (automatic)**
3. Scope to your subscription and resource group `ml-project-rg`
4. Name it exactly **`azure-service-connection`**
5. Check **Grant access permission to all pipelines**

---

### 7 — Create the variable group

Azure DevOps → Pipelines → **Library** → **+ Variable group** → Name: `mlops-variables`

| Variable | Value |
|----------|-------|
| `AZURE_SERVICE_CONNECTION` | `azure-service-connection` |
| `AZURE_SUBSCRIPTION_ID` | Your Azure subscription ID |
| `AZURE_RESOURCE_GROUP` | `ml-project-rg` |
| `AZURE_LOCATION` | `eastus` (or your preferred region) |
| `AML_WORKSPACE_NAME` | `<prefix>-mlw` (e.g. `mktprop-dev-mlw` for the default prefix) |
| `STORAGE_ACCOUNT_NAME` | The storage account name from Step 2 |
| `ACR_NAME` | The ACR name from Step 2 |

Click **Allow access to all pipelines** → **Save**.

---

### 8 — Register the pipelines

In Azure DevOps → Pipelines → **New pipeline** for each file (connect to your repo, point to the YAML path):

| Pipeline name | YAML file | Trigger |
|---------------|-----------|---------|
| `marketing-propensity` | `azure-pipelines.yml` | Auto on push |
| `Infra` | `pipelines/infra-pipeline.yml` | Manual |
| `Train` | `pipelines/train-pipeline.yml` | Manual |
| `BatchScore` | `pipelines/batch-score-pipeline.yml` | Manual + Mon 06:00 UTC |
| `Deploy` | `pipelines/deploy-pipeline.yml` | Manual |

---

### 9 — Run

Push any change to `main`, or manually trigger: **Pipelines → marketing-propensity → Run pipeline**.

The first run provisions all Azure infrastructure, builds the Docker image, trains the model, and uploads batch predictions — all automatically.

---

## Running Locally

### Option A — One command (recommended)

**Linux/macOS:**
```bash
chmod +x run_demo.sh
./run_demo.sh
```

**Windows (PowerShell):**
```powershell
.\run_demo.ps1
```

Both scripts create a `.venv`, install `requirements-local.txt`, train the model, and run batch scoring.

### Option B — Docker Compose

```bash
docker-compose up --build
```

Outputs:
- `models/model.pkl` — trained sklearn pipeline
- `models/metrics.json` — ROC-AUC and evaluation metrics
- `outputs/predictions.csv` — full dataset with `prediction` and `propensity_score` columns

### Option C — Manual steps

```bash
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

> Use `requirements-local.txt` for local work — it installs only the ML stack without the Azure SDK.

---

## CI Pipeline

Every push to `main`, `feature/*`, or `bugfix/*` triggers the **Orchestrator pipeline** (`azure-pipelines.yml`), which runs 4 sequential stages:

1. **Code Quality & Smoke Tests** — `flake8` lint, `py_compile` syntax checks, import checks, and `pytest tests/` unit + integration tests (runs on every push and PR)
2. **Infrastructure Validation & Deployment** — Bicep compile, what-if preview, then incremental deploy (main branch only)
3. **Register Model in Azure ML** — verifies `models/model.pkl` exists (locally trained artifact), then registers it in the AML model registry using `az ml model create`; depends on Infrastructure (main branch only)
4. **Batch Prediction Pipeline** — downloads the registered model from AML, runs `score_batch.py`, uploads `predictions.csv` to the `batch-predictions` blob container (main branch only)

> PRs only run Stage 1 (Code Quality). Stages 2–4 are skipped on pull requests and feature branches.

> The model is trained locally via `train.py` — Azure ML is used only for model registration (Stage 3) and batch scoring (Stage 4).

All other pipelines (`infra-pipeline.yml`, `train-pipeline.yml`, `batch-score-pipeline.yml`, `deploy-pipeline.yml`) have `trigger: none` and must be run manually.

---

## Model Details

| Property | Value |
|----------|-------|
| Dataset | UCI Bank Marketing (45,211 rows, 17 features) |
| Target | `target`: will the client subscribe? (yes/no → 1/0) |
| Algorithm | Logistic Regression (scikit-learn) |
| Preprocessing | Numeric: StandardScaler + SimpleImputer; Categorical: OneHotEncoder |
| Evaluation | ROC-AUC, F1, Precision, Recall on 20% test split |
| Features excluded | `duration` (post-call leakage), `post_campaign_action` |

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `Variable group was not found or is not authorized` | Variable group not created or not authorized for the pipeline | Create the group and click **Allow access to all pipelines** |
| `No hosted parallelism has been purchased` | Using Microsoft-hosted agents with free tier | Switch pipelines to `pool: name: self-hosted` and run the agent setup in Step 3 |
| `Resource group does not exist` | Deploying before creating the group | Run `az group create` or let the pipeline create it |
| `StorageAccountAlreadyExists` | Name already taken globally | Add a unique suffix to `infra/parameters.json` |
| `No agent found in pool self-hosted` | Agent not running or registered to wrong pool | `cd ~/azagent && nohup ./run.sh > ~/azagent.log 2>&1 &`; confirm with `tail -5 ~/azagent.log` |
| `az ml: command not found` | Azure ML CLI extension missing | `az extension add --name ml --yes` |
| Smoke test import error | Dependencies missing | `pip install -r requirements-local.txt` |
| `TasksOperationsNotAllowed` when running `az acr build` | Subscription blocks ACR Tasks | Remove the `ContainerBuild` stage from `azure-pipelines.yml` (already done) |
| `AuthorizationFailed` on `roleAssignments/write` in Stage 2 | Service principal has `Contributor` but not `User Access Administrator` — it can read assignments but cannot create them | Run once manually as Owner: `az role assignment create --assignee <AML_WORKSPACE_MI_PRINCIPAL_ID> --role AcrPull --scope $(az acr show --name <ACR_NAME> --query id -o tsv)`. The pipeline step already checks for the existing assignment and skips the create on all subsequent runs. |

---

## Environment Variables Reference

These can be set instead of CLI arguments when calling Python scripts directly:

| Variable | Used by | Description |
|----------|---------|-------------|
| `AZURE_SUBSCRIPTION_ID` | `register_model.py` | Azure subscription GUID |
| `AZURE_RESOURCE_GROUP` | `register_model.py` | Resource group name |
| `AML_WORKSPACE_NAME` | `register_model.py` | AML Workspace name |
| `AZURE_CLIENT_ID` | `register_model.py` | Service principal app ID |
| `AZURE_CLIENT_SECRET` | `register_model.py` | Service principal password |
| `AZURE_TENANT_ID` | `register_model.py` | Azure AD tenant ID |
