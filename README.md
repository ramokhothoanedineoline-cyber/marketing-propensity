# Marketing Propensity — MLOps on Azure

End-to-end MLOps solution for a binary marketing propensity model (bank-marketing dataset).  
Infrastructure is provisioned with Bicep; model training and batch scoring are orchestrated through Azure DevOps Pipelines and Azure Machine Learning.

---

## Architecture

```
Azure DevOps
├── Main Pipeline        (pipelines/main-pipeline.yml)    ← AUTO-TRIGGERED on push to main/feature/*
│     validate → docker build+push → infra check → infra deploy → AML job → batch scoring
├── Infra Pipeline       (pipelines/infra-pipeline.yml)   — manual only (isolated infra ops)
├── Train Pipeline       (pipelines/train-pipeline.yml)   — manual only
├── Batch Score Pipeline (pipelines/batch-score-pipeline.yml) — manual + weekly schedule
└── Fallback Pipeline    (azure-pipelines.yml)            — manual only (trigger: none)

Azure Resources (ml-project-rg)
├── Azure ML Workspace       mktprop-dev-mlw          ← created by infra pipeline
│   └── Compute Cluster      mktprop-devcompute       ← scale-to-zero, Standard_DS3_v2, 0–4 nodes
├── Storage Account          mktpropdevfq7lv6         ← existing
│   ├── training-data        (raw CSVs)
│   ├── batch-input          (files to score)
│   ├── batch-predictions    (output predictions)
│   └── models               (serialised model.pkl)
├── Container Registry       mktpropdevfq7lv6acr      ← existing
├── Key Vault                mktprop-dev-kv-fq7lv6    ← existing
├── Application Insights     mktprop-dev-ai           ← existing
└── User-Assigned Identity   mktprop-dev-id           ← existing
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
  main-pipeline.yml           Orchestrator: validate → docker → infra → AML job → batch score
  infra-pipeline.yml          Bicep validate + deploy (manual)
  train-pipeline.yml          Register data → train → register model (manual)
  batch-score-pipeline.yml    Download model → score CSV → upload predictions (manual + scheduled)

src/
  train.py                Standalone training script (Logistic Regression)
  score_batch.py          Batch scoring script
  register_model.py       Register trained model in AML registry

aml/
  environment.yml         AML environment definition (conda)
  job_train.yml           AML command job spec
  register_model.py       Register trained model in AML registry

data/
  bank_marketing_data.csv Training dataset

azure-pipelines.yml       CI pipeline (lint + smoke tests)
requirements.txt          Python dependencies
```

---

## Naming Convention

| Resource                | Name                      |
|-------------------------|---------------------------|
| Azure ML Workspace      | `mktprop-dev-mlw`         |
| Storage Account         | `mktpropdevfq7lv6`        |
| Container Registry      | `mktpropdevfq7lv6acr`     |
| Key Vault               | `mktprop-dev-kv-fq7lv6`   |
| Application Insights    | `mktprop-dev-ai`          |
| Log Analytics           | `mktprop-dev-logs`        |
| AML Compute Cluster     | `mktprop-devcompute`      |
| Managed Identity        | `mktprop-dev-id`          |

> These are the **actual deployed names** in `ml-project-rg`. They are already set
> in `infra/parameters.json` and the `mlops-variables` variable group.
> The AML Workspace and Compute Cluster will be created on the first infra pipeline run.

---

## Prerequisites

| Tool | Minimum version | Notes |
|------|-----------------|-------|
| Azure CLI | 2.50+ | `az --version` |
| Bicep CLI | bundled with az | installed automatically by pipelines |
| Python | 3.10+ | |
| Git | any | |
| Azure subscription | — | Owner or Contributor on the resource group |
| Azure DevOps access | — | Project Administrator (or delegated permissions) |

---

## Deployment Guide

### Step 1 — Clone the repository

```bash
git clone https://dev.azure.com/<ORG>/marketing-propensity/_git/marketing-propensity
cd marketing-propensity
```

Replace `<ORG>` with your Azure DevOps organisation name.

If prompted for credentials, use your Azure DevOps username and a Personal Access Token (PAT) as the password.

---

### Step 2 — Create a Personal Access Token (PAT)

1. Open Azure DevOps → User settings (top-right) → **Personal access tokens**
2. Click **New Token**
3. Set the following scopes:
   - **Build** → Read & execute
   - **Code** → Read & write
   - **Variable Groups** → Read, create & manage
   - **Agent Pools** → Read & manage
4. Copy the token — you will need it in Steps 3 and 4.

---

### Step 3 — Configure the Azure DevOps self-hosted agent

The pipelines use a **self-hosted agent** (`SelfHosted` pool) running on a Linux machine.  
This avoids the Microsoft-hosted agent parallelism quota.

```bash
# 1. Create the agent directory
mkdir -p ~/azagent && cd ~/azagent

# 2. Find the latest agent package URL
VER=$(curl -s https://api.github.com/repos/microsoft/azure-pipelines-agent/releases/latest \
      | python3 -c "import sys,json; print(json.load(sys.stdin)['tag_name'].lstrip('v'))")
URL=$(curl -sL "https://github.com/microsoft/azure-pipelines-agent/releases/download/v${VER}/assets.json" \
      | python3 -c "import sys,json; pkgs=json.load(sys.stdin); \
          print(next(p['downloadUrl'] for p in pkgs if 'linux-x64' in p['platform']))")

# 3. Download and extract
curl -L "$URL" -o agent.tar.gz
tar xzf agent.tar.gz

# 4. Configure (replace <ORG> and <PAT>)
./config.sh \
  --unattended \
  --url  "https://dev.azure.com/<ORG>" \
  --auth pat \
  --token "<PAT>" \
  --pool "SelfHosted" \
  --agent "$(hostname)-agent" \
  --replace

# 5. Start the agent
nohup ./run.sh > ~/azagent.log 2>&1 &
echo "Agent PID: $!"

# 6. Verify it is listening
tail -5 ~/azagent.log
# Expected: "Listening for Jobs"
```

> To start the agent automatically on boot, install it as a systemd service:
> ```bash
> sudo ./svc.sh install
> sudo ./svc.sh start
> ```

---

### Step 4 — Create an Azure service connection

1. In Azure DevOps → Project settings → **Service connections**
2. Click **New service connection** → **Azure Resource Manager** → **Service principal (automatic)**
3. Select your Azure subscription and resource group (`ml-project-rg`)
4. Name it exactly: **`azure-service-connection`**
5. Check **Grant access permission to all pipelines**

---

### Step 5 — Create the variable group

In Azure DevOps → Pipelines → Library → **+ Variable group**

Name: **`mlops-variables`**

| Variable | Example value |
|----------|---------------|
| `AZURE_SERVICE_CONNECTION` | `azure-service-connection` |
| `AZURE_SUBSCRIPTION_ID` | `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` |
| `AZURE_RESOURCE_GROUP` | `ml-project-rg` |
| `AZURE_LOCATION` | `eastus` |
| `AML_WORKSPACE_NAME` | `mktprop-dev-mlw` |
| `STORAGE_ACCOUNT_NAME` | `mktpropdevfq7lv6` |
| `ACR_NAME` | `mktpropdevfq7lv6acr` |

Click **Allow access to all pipelines**, then **Save**.

> Or create it from the CLI:
> ```bash
> az pipelines variable-group create \
>   --name mlops-variables \
>   --authorize true \
>   --variables \
>       AZURE_SERVICE_CONNECTION="azure-service-connection" \
>       AZURE_SUBSCRIPTION_ID="<sub-id>" \
>       AZURE_RESOURCE_GROUP="ml-project-rg" \
>       AZURE_LOCATION="eastus" \
      AML_WORKSPACE_NAME="mktprop-dev-mlw" \
      STORAGE_ACCOUNT_NAME="mktpropdevfq7lv6" \
      ACR_NAME="mktpropdevfq7lv6acr"
> ```

---

### Step 6 — Register the pipelines in Azure DevOps

In Azure DevOps → Pipelines → **New pipeline** for each YAML file:

| Pipeline name        | YAML path                                  | Trigger                  |
|----------------------|--------------------------------------------|---------------------------|
| `Main`               | `pipelines/main-pipeline.yml`              | **auto** (push to main/feature/*) |
| `Infra`              | `pipelines/infra-pipeline.yml`             | manual only               |
| `Train`              | `pipelines/train-pipeline.yml`             | manual                    |
| `BatchScore`         | `pipelines/batch-score-pipeline.yml`       | manual + weekly           |
| `Fallback`           | `azure-pipelines.yml`                      | manual only               |

> **Single self-hosted agent:** only `Main` auto-triggers on push, preventing multiple pipelines from queuing simultaneously on the one agent.

---

### Step 7 — Customise parameter names (if needed)

If the default globally-unique names are already taken in Azure, edit `infra/parameters.json`:

```json
{
  "storageAccountName": { "value": "marketingpropstg<YOUR_SUFFIX>" },
  "keyVaultName":       { "value": "marketingpropkv<YOUR_SUFFIX>" },
  "acrName":            { "value": "marketingpropacr<YOUR_SUFFIX>" }
}
```

Then update `STORAGE_ACCOUNT_NAME`, `AML_WORKSPACE_NAME`, and `ACR_NAME` in the variable group to match.

---

### Step 8 — Deploy infrastructure

**Option A — Azure DevOps pipeline (recommended):**

Run the **1-Infra** pipeline manually, or push a change to any file under `infra/`.  
The pipeline runs a `what-if` dry run on PRs and performs the real deployment only on merges to `main`.

**Option B — Azure CLI (manual):**

```bash
# Login
az login
az account set --subscription "<SUBSCRIPTION_ID>"

# Create resource group
az group create --name ml-project-rg --location eastus

# Validate
az deployment group what-if \
  --resource-group ml-project-rg \
  --template-file  infra/main.bicep \
  --parameters     infra/parameters.json

# Deploy
az deployment group create \
  --resource-group ml-project-rg \
  --template-file  infra/main.bicep \
  --parameters     infra/parameters.json \
  --query          properties.outputs \
  --output         json
```

After deployment, the command prints resource names — update the variable group if they differ from the defaults.

---

### Step 9 — Train the model

**Option A — Azure DevOps pipeline:**

Run the **2-Train** pipeline manually from Azure DevOps.  
It registers the training data, submits the AML job, streams logs, and registers the trained model.

**Option B — Local run:**

```bash
pip install -r requirements.txt
python src/train.py \
  --data_path  data/bank_marketing_data.csv \
  --output_dir models
```

Artifacts saved: `models/model.pkl`, `models/metrics.json`, `models/classification_report.json`, `models/model_card.json`.

---

### Step 10 — Run a batch scoring job

**Prepare input data:**

```bash
# Use the training CSV as a sample batch input
cp data/bank_marketing_data.csv batch_input.csv

# Upload to the batch-input blob container
az storage blob upload \
  --account-name <STORAGE_ACCOUNT_NAME> \
  --container-name batch-input \
  --file    batch_input.csv \
  --name    batch_input.csv \
  --auth-mode login
```

**Option A — Azure DevOps pipeline:**

Run the **3-BatchScore** pipeline manually (or wait for the weekly Monday 06:00 UTC schedule).  
It downloads the latest registered model, scores the batch input, and uploads predictions.

**Option B — Local run:**

```bash
python src/score_batch.py \
  --data_path   data/bank_marketing_data.csv \
  --model_path  models/model.pkl \
  --output_path outputs/predictions.csv
```

**Download predictions from blob:**

```bash
az storage blob download \
  --account-name <STORAGE_ACCOUNT_NAME> \
  --container-name batch-predictions \
  --name    predictions.csv \
  --file    predictions.csv \
  --auth-mode login
```

---

### Step 11 — Run the AML SDK v2 pipeline (optional)

For a fully manual AML command job run outside of Azure DevOps:

```bash
pip install azure-ai-ml azure-identity

az ml job create \
  --file            aml/job_train.yml \
  --workspace-name  mktprop-dev-mlw \
  --resource-group  ml-project-rg
```

---

## CI Pipeline

Every push to `main`, `feature/*`, or `bugfix/*` triggers the **Main pipeline** (`pipelines/main-pipeline.yml`), which runs end-to-end:

1. **Validate** — lint (`flake8 src/`), unit tests, project-structure check
2. **DockerBuild** — build and tag ML training environment image
3. **InfraCheck** — Bicep compile + what-if preview (safe, no deployment)
4. **InfraDeploy** — incremental Bicep deploy (main branch only)
5. **DockerPush** — push image to ACR (main branch only)
6. **AMLJob** — submit training job, stream logs, register model
7. **BatchScoring** — submit batch inference job, upload predictions

All other pipelines (`infra-pipeline.yml`, `train-pipeline.yml`, `batch-score-pipeline.yml`, `azure-pipelines.yml`) have `trigger: none` and must be run manually.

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
| `No hosted parallelism has been purchased` | Using Microsoft-hosted agents with free tier | Switch pipelines to `pool: name: SelfHosted` and run the agent setup in Step 3 |
| `Resource group does not exist` | Deploying before creating the group | Run `az group create` or let the pipeline create it |
| `StorageAccountAlreadyExists` | Name already taken globally | Add a unique suffix to `infra/parameters.json` |
| `Agent offline` | Agent process stopped | `cd ~/azagent && nohup ./run.sh > ~/azagent.log 2>&1 &` |
| `az ml: command not found` | Azure ML CLI extension missing | `az extension add --name ml --yes` |
| Smoke test import error | Dependencies missing | `pip install -r requirements.txt` |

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
