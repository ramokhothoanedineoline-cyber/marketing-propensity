// ============================================================================
// main.bicep — Marketing Propensity MLOps Infrastructure
//
// Provisions (all within a single resource group):
//   • User-Assigned Managed Identity
//   • Azure Storage Account with four blob containers
//   • Azure Key Vault
//   • Log Analytics Workspace + Application Insights
//   • Azure Container Registry
//   • Azure ML Workspace  (SystemAssigned identity)
//   • Azure ML Compute Cluster  (scale-to-zero, CPU)
//   • Azure Kubernetes Service  (optional — set deployAks = true)
//
// DEPLOYMENT INSTRUCTIONS
// -----------------------
// 1. Edit infra/parameters.json — set unique names for storage/keyvault/acr
// 2. Create your resource group:
//      az group create --name <your-rg> --location <location>
// 3. Deploy:
//      az deployment group create \
//        --resource-group <your-rg> \
//        --template-file  infra/main.bicep \
//        --parameters     infra/parameters.json
//
// See README.md for the full step-by-step deployment walkthrough.
// ============================================================================

@description('Short project prefix for non-globally-unique resource names (2–10 chars)')
@minLength(2)
@maxLength(10)
param prefix string = 'mktprop'

@description('Azure region for all resources')
param location string = resourceGroup().location

// Globally unique resource names — must not already exist anywhere in Azure.
// Recommended pattern: add your initials and a short random suffix.
//   storageAccountName → "mktpropjd8f2"  (3–24 lowercase alphanumeric)
//   keyVaultName       → "mktprop-kv-jd8f" (3–24 alphanumeric + hyphens)
//   acrName            → "mktpropjd8f2acr"  (5–50 alphanumeric)

@description('Storage account name — 3-24 lowercase alphanumeric, globally unique')
@minLength(3)
@maxLength(24)
param storageAccountName string

@description('Key Vault name — 3-24 alphanumeric and hyphens, globally unique')
@minLength(3)
@maxLength(24)
param keyVaultName string

@description('Container Registry name — 5-50 alphanumeric only, globally unique')
@minLength(5)
@maxLength(50)
param acrName string

@description('Deploy AKS cluster for real-time inference  (optional, adds ~15 min)')
param deployAks bool = false

@description('AKS node pool VM size')
param aksVmSize string = 'Standard_DS2_v2'

// ---------------------------------------------------------------------------
// Derived names  (unique within the resource group, not globally)
// ---------------------------------------------------------------------------
var amlWorkspaceName    = '${prefix}-aml'
var amlComputeName      = 'cpu-cluster'
var logAnalyticsName    = '${prefix}-logs'
var appInsightsName     = '${prefix}-insights'
var managedIdentityName = '${prefix}-identity'
var aksClusterName      = '${prefix}-aks'

// ---------------------------------------------------------------------------
// Built-in RBAC role IDs  (Azure global constants — do not change these)
// ---------------------------------------------------------------------------
var storageBlobDataContributorId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
)
var acrPullId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '7f951dda-4ed3-4680-a7ca-43fe172d538d'
)
var acrPushId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '8311e382-0749-4cb8-b61a-304f252e45ec'
)

// ===========================================================================
// Resources
// ===========================================================================

// ---------------------------------------------------------------------------
// User-Assigned Managed Identity
// The scoring service and CI/CD pipelines use this identity to access
// Storage and ACR without any stored credentials.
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
// Four containers serve distinct roles in the ML pipeline:
//   training-data     — raw input CSVs for training jobs
//   batch-input       — data files queued for batch prediction
//   batch-predictions — output CSVs written by score_batch.py
//   models            — serialised model.pkl artefacts
// ---------------------------------------------------------------------------
resource storage 'Microsoft.Storage/storageAccounts@2023-01-01' = {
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

resource blobSvc 'Microsoft.Storage/storageAccounts/blobServices@2023-01-01' = {
  parent: storage
  name: 'default'
}

resource containerTrainingData 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobSvc
  name: 'training-data'
  properties: { publicAccess: 'None' }
}

resource containerBatchInput 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobSvc
  name: 'batch-input'
  properties: { publicAccess: 'None' }
}

resource containerBatchPredictions 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobSvc
  name: 'batch-predictions'
  properties: { publicAccess: 'None' }
}

resource containerModels 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobSvc
  name: 'models'
  properties: { publicAccess: 'None' }
}

// Grant the Managed Identity Storage Blob Data Contributor on the account
resource roleMiStorage 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, managedIdentity.id, 'storageBlobDataContributor')
  scope: storage
  properties: {
    roleDefinitionId: storageBlobDataContributorId
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Key Vault  (RBAC mode enabled — no legacy access policies)
// ---------------------------------------------------------------------------
resource keyVault 'Microsoft.KeyVault/vaults@2023-02-01' = {
  name: keyVaultName
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    accessPolicies: []
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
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

// AcrPull — scoring service pulls its image using the managed identity
resource roleMiAcrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, managedIdentity.id, 'acrPull')
  scope: acr
  properties: {
    roleDefinitionId: acrPullId
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// AcrPush — CI/CD pipeline pushes new images using the managed identity
resource roleMiAcrPush 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, managedIdentity.id, 'acrPush')
  scope: acr
  properties: {
    roleDefinitionId: acrPushId
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Azure ML Workspace
// SystemAssigned identity is used — Azure automatically grants it the
// required permissions on the linked Key Vault, Storage, and ACR, which
// avoids RBAC propagation race conditions during deployment.
// ---------------------------------------------------------------------------
resource amlWorkspace 'Microsoft.MachineLearningServices/workspaces@2023-06-01-preview' = {
  name: amlWorkspaceName
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    storageAccount:      storage.id
    keyVault:            keyVault.id
    applicationInsights: appInsights.id
    containerRegistry:   acr.id
    friendlyName: 'Marketing Propensity ML Workspace'
    description: 'Training and batch-scoring workspace for the marketing propensity model'
  }
}

// ---------------------------------------------------------------------------
// Azure ML Compute Cluster
// Scales to zero nodes when idle — no cost between jobs.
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
// Azure Kubernetes Service  (optional)
// Enable by setting deployAks = true in infra/parameters.json
// ---------------------------------------------------------------------------
resource aksCluster 'Microsoft.ContainerService/managedClusters@2023-06-01' = if (deployAks) {
  name: aksClusterName
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    dnsPrefix: '${prefix}-aks'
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

// ===========================================================================
// Outputs
// After deployment completes, copy these values into your ADO variable group
// (mlops-variables) as described in README.md → Step 5.
// ===========================================================================
output storageAccountName      string = storage.name
output keyVaultName            string = keyVault.name
output acrName                 string = acr.name
output acrLoginServer          string = acr.properties.loginServer
output amlWorkspaceName        string = amlWorkspace.name
output amlComputeName          string = amlCompute.name
output managedIdentityName     string = managedIdentity.name
output managedIdentityClientId string = managedIdentity.properties.clientId
output aksClusterName          string = deployAks ? aksCluster.name : 'not-deployed'
