// =============================================================================
// aml-workspace.bicep — Azure Machine Learning Workspace + Compute Module
//
// Creates:
//   • Azure ML Workspace (SystemAssigned managed identity)
//   • Azure ML Compute Cluster — scale-to-zero, Standard_DS3_v2, max 4 nodes
//
// Note: AcrPull for the workspace SystemAssigned MI is granted imperatively
// in azure-pipelines.yml Stage 2 (with an AAD propagation poll) because the
// service principal running the pipeline has Contributor but NOT
// User Access Administrator, so Bicep role assignments fail the what-if.
//
// Parameters:
//   location          — Azure region
//   workspaceName     — AML workspace name  (e.g. marketingprop-mlw)
//   computeName       — compute cluster name (e.g. marketingpropcompute)
//   storageId         — resource ID of the linked Storage Account
//   keyVaultId        — resource ID of the linked Key Vault
//   appInsightsId     — resource ID of the linked Application Insights
//   acrId             — resource ID of the linked Container Registry
// =============================================================================

param location string
param workspaceName string
param computeName string
param storageId string
param keyVaultId string
param appInsightsId string
param acrId string

// ---------------------------------------------------------------------------
// Azure ML Workspace
// SystemAssigned identity is used so the workspace can authenticate with
// linked resources (Storage, Key Vault, ACR).
// AcrPull for the SystemAssigned MI is handled by an imperative
// az role assignment create step in the DevOps pipeline (Stage 2).
// ---------------------------------------------------------------------------
resource amlWorkspace 'Microsoft.MachineLearningServices/workspaces@2023-06-01-preview' = {
  name: workspaceName
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    storageAccount: storageId
    keyVault: keyVaultId
    applicationInsights: appInsightsId
    containerRegistry: acrId
    friendlyName: 'Marketing Propensity ML Workspace'
    description: 'Training and batch-scoring workspace for the marketing propensity model'
  }
}

// ---------------------------------------------------------------------------
// Azure ML Compute Cluster
// Scales to zero nodes when idle — no cost between training/scoring jobs.
// ---------------------------------------------------------------------------
resource amlCompute 'Microsoft.MachineLearningServices/workspaces/computes@2023-06-01-preview' = {
  parent: amlWorkspace
  name: computeName
  location: location
  properties: {
    computeType: 'AmlCompute'
    properties: {
      // Standard_DS3_v2 = 4 vCPUs per node.
      // maxNodeCount is set to 1 due to the author's subscription vCPU quota (4 vCPUs total).
      // This is NOT a design requirement — increase this if your subscription quota allows.
      vmSize: 'Standard_DS3_v2'
      scaleSettings: {
        minNodeCount: 0
        maxNodeCount: 1
        nodeIdleTimeBeforeScaleDown: 'PT120S'
      }
      osType: 'Linux'
    }
  }
}

// ---------------------------------------------------------------------------
// Outputs
// ---------------------------------------------------------------------------
output workspaceId   string = amlWorkspace.id
output workspaceName string = amlWorkspace.name
output computeName   string = amlCompute.name
