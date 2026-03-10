// =============================================================================
// aml-workspace.bicep — Azure Machine Learning Workspace + Compute Module
//
// Creates:
//   • Azure ML Workspace (SystemAssigned managed identity)
//   • Azure ML Compute Cluster — scale-to-zero, Standard_DS3_v2, max 4 nodes
//   • RBAC: AcrPull on ACR — workspace SystemAssigned MI must pull images
//
// Parameters:
//   location          — Azure region
//   workspaceName     — AML workspace name  (e.g. marketingprop-mlw)
//   computeName       — compute cluster name (e.g. marketingpropcompute)
//   acrName           — ACR name (needed to scope the AcrPull assignment)
//   storageId         — resource ID of the linked Storage Account
//   keyVaultId        — resource ID of the linked Key Vault
//   appInsightsId     — resource ID of the linked Application Insights
//   acrId             — resource ID of the linked Container Registry
// =============================================================================

param location string
param workspaceName string
param computeName string
param acrName string
param storageId string
param keyVaultId string
param appInsightsId string
param acrId string
param skipRoleAssignments bool = false

var acrPullId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '7f951dda-4ed3-4680-a7ca-43fe172d538d'
)

// ---------------------------------------------------------------------------
// Azure ML Workspace
// SystemAssigned identity is used so the workspace can authenticate with
// linked resources.  We must explicitly assign AcrPull below — Azure does
// NOT automatically grant this even though the ACR is linked.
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
// RBAC: AcrPull on ACR for the workspace's SystemAssigned MI
// The compute nodes pull Docker images using this identity.  Without this
// assignment the job fails with "Failed to pull Docker image" at startup.
// acr.bicep already grants AcrPull to the User-Assigned MI used by CI/CD,
// but the compute cluster uses the workspace's SystemAssigned MI.
// ---------------------------------------------------------------------------
resource acr 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' existing = {
  name: acrName
}

resource roleAmlWorkspaceAcrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  name: guid(acr.id, amlWorkspace.id, 'acrPull')
  scope: acr
  properties: {
    roleDefinitionId: acrPullId
    principalId: amlWorkspace.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Outputs
// ---------------------------------------------------------------------------
output workspaceId   string = amlWorkspace.id
output workspaceName string = amlWorkspace.name
output computeName   string = amlCompute.name
