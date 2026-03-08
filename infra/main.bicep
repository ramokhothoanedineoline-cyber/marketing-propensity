// ============================================================================
// main.bicep — Marketing Propensity MLOps Infrastructure
//
// Target resource group: ml-project-rg
//
// Provisions:
//   • User-Assigned Managed Identity  (cross-service auth — no secrets)
//   • Azure Storage Account
//       Containers: training-data | batch-scoring-input | batch-prediction-outputs | models
//   • Azure Key Vault
//   • Azure Application Insights + Log Analytics
//   • Azure Container Registry
//   • Azure ML Workspace  (backed by Storage, Key Vault, ACR, App Insights)
//   • Azure ML Compute Cluster  (CPU, scale-to-zero)
//   • Azure Kubernetes Service  (optional — set deployAks = true)
//   • RBAC Role Assignments for the Managed Identity
//
// Deploy:
//   az deployment group create \
//     --resource-group ml-project-rg \
//     --template-file  infra/main.bicep \
//     --parameters     infra/parameters.json
// ============================================================================

@description('Short environment name: dev | staging | prod')
@allowed(['dev', 'staging', 'prod'])
param environmentName string = 'dev'

@description('Azure region for all resources')
param location string = resourceGroup().location

@description('Project name prefix — alphanumeric, max 8 characters')
@maxLength(8)
param projectName string = 'mktprop'

@description('Deploy an AKS cluster for real-time inference endpoints')
param deployAks bool = false

@description('VM size for AKS node pool')
param aksVmSize string = 'Standard_DS2_v2'

// ---------------------------------------------------------------------------
// Derived names — unique per resource group + environment
// ---------------------------------------------------------------------------
var suffix               = take(uniqueString(resourceGroup().id, environmentName), 6)
var storageAccountName   = toLower('${projectName}${environmentName}${suffix}')
var keyVaultName         = '${projectName}-${environmentName}-kv-${suffix}'
var appInsightsName      = '${projectName}-${environmentName}-ai'
var logAnalyticsName     = '${projectName}-${environmentName}-logs'
var acrName              = toLower('${projectName}${environmentName}${suffix}acr')
var amlWorkspaceName     = '${projectName}-${environmentName}-aml'
var amlComputeName       = 'cpu-cluster'
var aksClusterName       = '${projectName}-${environmentName}-aks'
var managedIdentityName  = '${projectName}-${environmentName}-id'

// Built-in role definition IDs  (Azure-wide constants)
var storageBlobDataContributorRoleId = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
var acrPullRoleId                    = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var acrPushRoleId                    = '8311e382-0749-4cb8-b61a-304f252e45ec'

// ---------------------------------------------------------------------------
// User-Assigned Managed Identity — used by AML, AKS, and the scoring service
// to access Storage and ACR without any stored credentials
// ---------------------------------------------------------------------------
resource managedIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: managedIdentityName
  location: location
}

// ---------------------------------------------------------------------------
// Log Analytics Workspace (backing store for Application Insights)
// ---------------------------------------------------------------------------
resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: logAnalyticsName
  location: location
  properties: {
    retentionInDays: 30
    sku: { name: 'PerGB2018' }
  }
}

// ---------------------------------------------------------------------------
// Storage Account
// Containers:
//   training-data           — raw input CSVs for model training
//   batch-scoring-input     — data queued for batch prediction runs
//   batch-prediction-outputs — prediction CSV results written by score_batch.py
//   models                  — serialized model.pkl artifacts
// ---------------------------------------------------------------------------
resource storageAccount 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: storageAccountName
  location: location
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    accessTier: 'Hot'
    supportsHttpsTrafficOnly: true
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-01-01' = {
  parent: storageAccount
  name: 'default'
}

resource trainingDataContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobService
  name: 'training-data'
  properties: { publicAccess: 'None' }
}

resource batchScoringInputContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobService
  name: 'batch-scoring-input'
  properties: { publicAccess: 'None' }
}

resource batchPredictionOutputsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobService
  name: 'batch-prediction-outputs'
  properties: { publicAccess: 'None' }
}

resource modelsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobService
  name: 'models'
  properties: { publicAccess: 'None' }
}

// Grant the Managed Identity Storage Blob Data Contributor on the storage account
resource storageBlobRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storageAccount.id, managedIdentity.id, storageBlobDataContributorRoleId)
  scope: storageAccount
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', storageBlobDataContributorRoleId)
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Key Vault — secrets and credentials for the ML workspace
// ---------------------------------------------------------------------------
resource keyVault 'Microsoft.KeyVault/vaults@2023-02-01' = {
  name: keyVaultName
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    accessPolicies: []
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
    enableRbacAuthorization: true
  }
}

// ---------------------------------------------------------------------------
// Application Insights
// ---------------------------------------------------------------------------
resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: appInsightsName
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logAnalytics.id
    RetentionInDays: 30
  }
}

// ---------------------------------------------------------------------------
// Azure Container Registry
// ---------------------------------------------------------------------------
resource acr 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' = {
  name: acrName
  location: location
  sku: { name: 'Basic' }
  properties: {
    adminUserEnabled: false
  }
}

// Grant Managed Identity AcrPull (scoring service pulls the image)
resource acrPullRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, managedIdentity.id, acrPullRoleId)
  scope: acr
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPullRoleId)
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// Grant Managed Identity AcrPush (CI/CD pipeline pushes images)
resource acrPushRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, managedIdentity.id, acrPushRoleId)
  scope: acr
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPushRoleId)
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Azure ML Workspace  (uses both System-Assigned + User-Assigned identities)
// ---------------------------------------------------------------------------
resource amlWorkspace 'Microsoft.MachineLearningServices/workspaces@2023-06-01-preview' = {
  name: amlWorkspaceName
  location: location
  identity: {
    type: 'SystemAssigned,UserAssigned'
    userAssignedIdentities: {
      '${managedIdentity.id}': {}
    }
  }
  properties: {
    storageAccount:      storageAccount.id
    keyVault:            keyVault.id
    applicationInsights: appInsights.id
    containerRegistry:   acr.id
    primaryUserAssignedIdentity: managedIdentity.id
    friendlyName: 'Marketing Propensity ML Workspace'
    description: 'AML workspace for marketing propensity model training and batch scoring (ml-project-rg)'
  }
}

// ---------------------------------------------------------------------------
// AML Compute Cluster — scale-to-zero for cost efficiency
// ---------------------------------------------------------------------------
resource amlCompute 'Microsoft.MachineLearningServices/workspaces/computes@2023-06-01-preview' = {
  parent: amlWorkspace
  name: amlComputeName
  location: location
  properties: {
    computeType: 'AmlCompute'
    properties: {
      vmSize: 'Standard_DS3_v2'
      scaleSettings: {
        minNodeCount: 0
        maxNodeCount: 4
        nodeIdleTimeBeforeScaleDown: 'PT120S'
      }
      osType: 'Linux'
    }
  }
}

// ---------------------------------------------------------------------------
// AKS Cluster (optional — deployAks = true to provision)
// ---------------------------------------------------------------------------
resource aksCluster 'Microsoft.ContainerService/managedClusters@2023-06-01' = if (deployAks) {
  name: aksClusterName
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    dnsPrefix: '${projectName}-${environmentName}'
    agentPoolProfiles: [
      {
        name: 'nodepool1'
        count: 2
        vmSize: aksVmSize
        osType: 'Linux'
        mode: 'System'
        enableAutoScaling: true
        minCount: 1
        maxCount: 5
      }
    ]
    networkProfile: {
      networkPlugin: 'kubenet'
      loadBalancerSku: 'standard'
    }
  }
}

// ---------------------------------------------------------------------------
// Outputs — referenced by CI/CD pipelines and application configuration
// ---------------------------------------------------------------------------
output storageAccountName              string = storageAccount.name
output storageAccountId               string = storageAccount.id
output trainingDataContainer          string = trainingDataContainer.name
output batchScoringInputContainer     string = batchScoringInputContainer.name
output batchPredictionOutputsContainer string = batchPredictionOutputsContainer.name
output amlWorkspaceName               string = amlWorkspace.name
output acrName                        string = acr.name
output acrLoginServer                 string = acr.properties.loginServer
output keyVaultName                   string = keyVault.name
output amlComputeName                 string = amlCompute.name
output managedIdentityId             string = managedIdentity.id
output managedIdentityClientId       string = managedIdentity.properties.clientId
output aksClusterName                string = deployAks ? aksCluster.name : 'not-deployed'
