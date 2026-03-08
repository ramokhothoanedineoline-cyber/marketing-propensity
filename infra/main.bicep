// =============================================================================
// main.bicep — Marketing Propensity MLOps Infrastructure (Orchestration)
//
// Provisions (all within a single resource group) by composing modules:
//   • User-Assigned Managed Identity
//   • Log Analytics Workspace + Application Insights
//   • Storage Account         → infra/storage.bicep
//   • Azure Key Vault         → infra/keyvault.bicep
//   • Azure Container Registry → infra/acr.bicep
//   • Azure ML Workspace + Compute Cluster → infra/aml-workspace.bicep
//
// Naming convention (all names are parameterised and can be overridden):
//   marketingprop-mlw        → Azure ML workspace
//   marketingpropstg         → Storage account     (must be globally unique)
//   marketingpropacr         → Container registry  (must be globally unique)
//   marketingpropkv          → Key Vault            (must be globally unique)
//   marketingpropai          → Application Insights
//   marketingpropcompute     → AML compute cluster
//
// DEPLOYMENT INSTRUCTIONS
// -----------------------
// 1. Edit infra/parameters.json — append a short unique suffix to the three
//    globally-unique names (storage, ACR, Key Vault) if they're already taken.
// 2. Create your resource group:
//      az group create --name ml-project-rg --location eastus
// 3. Deploy:
//      az deployment group create \
//        --resource-group ml-project-rg \
//        --template-file  infra/main.bicep \
//        --parameters     infra/parameters.json
//
// See README.md for the full step-by-step deployment walkthrough.
// =============================================================================

@description('Project prefix used for non-globally-unique resource names (2–16 chars)')
@minLength(2)
@maxLength(16)
param prefix string = 'marketingprop'

@description('Azure region for all resources')
param location string = resourceGroup().location

@description('Storage account name — 3-24 lowercase alphanumeric, globally unique')
@minLength(3)
@maxLength(24)
param storageAccountName string = 'marketingpropstg'

@description('Key Vault name — 3-24 alphanumeric and hyphens, globally unique')
@minLength(3)
@maxLength(24)
param keyVaultName string = 'marketingpropkv'

@description('Container Registry name — 5-50 alphanumeric only, globally unique')
@minLength(5)
@maxLength(50)
param acrName string = 'marketingpropacr'

// ---------------------------------------------------------------------------
// Derived names (unique within the resource group — not globally)
// ---------------------------------------------------------------------------
var amlWorkspaceName    = 'marketingprop-mlw'
var amlComputeName      = 'marketingpropcompute'
var logAnalyticsName    = '${prefix}-logs'
var appInsightsName     = 'marketingpropai'
var managedIdentityName = '${prefix}-identity'

// ===========================================================================
// Resources
// ===========================================================================

// ---------------------------------------------------------------------------
// User-Assigned Managed Identity
// The CI/CD pipelines and scoring service use this identity for passwordless
// access to Storage and ACR — no stored credentials anywhere.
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
// Application Insights (monitoring for the ML workspace and scoring service)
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
// Storage Account (module)
// ---------------------------------------------------------------------------
module storage 'storage.bicep' = {
  name: 'storageDeployment'
  params: {
    location: location
    storageAccountName: storageAccountName
    managedIdentityPrincipalId: managedIdentity.properties.principalId
  }
}

// ---------------------------------------------------------------------------
// Key Vault (module)
// ---------------------------------------------------------------------------
module keyVault 'keyvault.bicep' = {
  name: 'keyVaultDeployment'
  params: {
    location: location
    keyVaultName: keyVaultName
  }
}

// ---------------------------------------------------------------------------
// Azure Container Registry (module)
// ---------------------------------------------------------------------------
module acr 'acr.bicep' = {
  name: 'acrDeployment'
  params: {
    location: location
    acrName: acrName
    managedIdentityPrincipalId: managedIdentity.properties.principalId
  }
}

// ---------------------------------------------------------------------------
// Azure ML Workspace + Compute Cluster (module)
// ---------------------------------------------------------------------------
module aml 'aml-workspace.bicep' = {
  name: 'amlDeployment'
  params: {
    location: location
    workspaceName: amlWorkspaceName
    computeName: amlComputeName
    storageId: storage.outputs.storageId
    keyVaultId: keyVault.outputs.keyVaultId
    appInsightsId: appInsights.id
    acrId: acr.outputs.acrId
  }
}

// ===========================================================================
// Outputs
// After deployment completes, copy these values into the "mlops-variables"
// variable group in Azure DevOps (see README.md → Step 7).
// ===========================================================================
output storageAccountName     string = storage.outputs.storageName
output keyVaultName           string = keyVault.outputs.keyVaultName
output acrName                string = acr.outputs.acrName
output acrLoginServer         string = acr.outputs.acrLoginServer
output amlWorkspaceName       string = aml.outputs.workspaceName
output amlComputeName         string = aml.outputs.computeName
output managedIdentityName    string = managedIdentity.name
output managedIdentityClientId string = managedIdentity.properties.clientId
output appInsightsName        string = appInsights.name

// NOTE: The remainder of the original monolithic main.bicep has been
// refactored into the four module files listed in the header comment above.
// This replaces all inline resource declarations that previously appeared here.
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
