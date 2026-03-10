// =============================================================================
// aml-workspace.bicep — Azure Machine Learning Workspace + Compute Module
//
// Creates:
//   • Azure ML Workspace (SystemAssigned managed identity)
//   • Azure ML Compute Cluster — scale-to-zero, Standard_DS3_v2, max 4 nodes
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
// Using SystemAssigned identity so Azure automatically grants it the required
// permissions on the linked Storage, Key Vault, and ACR during provisioning.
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
