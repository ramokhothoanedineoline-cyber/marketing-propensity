// =============================================================================
// aml-workspace.bicep — Azure Machine Learning Workspace + Compute Module
//
// Creates:
//   • Azure ML Workspace (SystemAssigned managed identity)
//   • Azure ML Compute Cluster — scale-to-zero, Standard_DS3_v2, max 4 nodes
//   • AcrPull role assignment for the workspace MI on the linked ACR
//
// Prerequisites (one-time, run as Owner/User Access Administrator):
//   The Azure DevOps service principal must have "User Access Administrator"
//   on the resource group so that Bicep can create the role assignment below.
//   az role assignment create \
//     --assignee <SP_OBJECT_ID> \
//     --role "User Access Administrator" \
//     --scope /subscriptions/<SUB_ID>/resourceGroups/<RG_NAME>
//
// Parameters:
//   location               — Azure region
//   workspaceName          — AML workspace name  (e.g. mktprop-dev-mlw)
//   computeName            — compute cluster name (e.g. mktprop-devcompute)
//   storageId              — resource ID of the linked Storage Account
//   keyVaultId             — resource ID of the linked Key Vault
//   appInsightsId          — resource ID of the linked Application Insights
//   acrId                  — resource ID of the linked Container Registry
//   skipRoleAssignments    — set true to skip RBAC resources on re-deploy
// =============================================================================

param location string
param workspaceName string
param computeName string
param storageId string
param keyVaultId string
param appInsightsId string
param acrId string

@description('Set to true when re-deploying on existing infra to skip role assignments that already exist')
param skipRoleAssignments bool = false

// ---------------------------------------------------------------------------
// Azure ML Workspace
// SystemAssigned identity is used so the workspace can authenticate with
// linked resources (Storage, Key Vault, ACR).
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
// SystemAssigned identity is declared explicitly so that Bicep re-deploys
// do not strip the identity that was added manually (principal ID
// 54493225-6b77-42cc-9c0a-4edad0a10c63).  The identity is also used to
// authenticate with ACR when pulling Docker images on the compute nodes.
// ---------------------------------------------------------------------------
resource amlCompute 'Microsoft.MachineLearningServices/workspaces/computes@2023-06-01-preview' = {
  parent: amlWorkspace
  name: computeName
  location: location
  identity: { type: 'SystemAssigned' }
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
// AcrPull — workspace SystemAssigned MI → ACR
// Compute nodes pull Docker images using the workspace MI; this assignment
// is what allows that pull to succeed without ACR admin credentials.
// Requires the SP running the pipeline to have "User Access Administrator"
// (in addition to Contributor) on the resource group.
// ---------------------------------------------------------------------------
var acrPullRoleDefinitionId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '7f951dda-4ed3-4680-a7ca-43fe172d538d'  // AcrPull (built-in, same in all tenants)
)

// Reference the existing ACR so we can scope the role assignment to it.
resource acrResource 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' existing = {
  name: last(split(acrId, '/'))
}

resource acrPullForWorkspaceMI 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  scope: acrResource
  name: guid(acrId, workspaceName, 'WorkspaceMI', acrPullRoleDefinitionId)
  properties: {
    roleDefinitionId: acrPullRoleDefinitionId
    principalId: amlWorkspace.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

// AcrPull for the compute cluster's own SystemAssigned MI.
// AmlCompute nodes can also use this identity to authenticate with ACR
// when pulling job Docker images.
resource acrPullForComputeMI 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  scope: acrResource
  name: guid(acrId, computeName, 'ComputeMI', acrPullRoleDefinitionId)
  properties: {
    roleDefinitionId: acrPullRoleDefinitionId
    principalId: amlCompute.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Outputs
// ---------------------------------------------------------------------------
output workspaceId             string = amlWorkspace.id
output workspaceName           string = amlWorkspace.name
output workspaceMIPrincipalId  string = amlWorkspace.identity.principalId
output computeName             string = amlCompute.name
output computeMIPrincipalId    string = amlCompute.identity.principalId
