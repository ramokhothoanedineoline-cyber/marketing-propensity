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
//    globally-unique names (storage, ACR, Key Vault) if they are already taken.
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

@description('Project prefix used for non-globally-unique resource names (2-16 chars)')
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

@description('Log Analytics workspace name')
param logAnalyticsName string = '${prefix}-logs'

@description('Application Insights name')
param appInsightsName string = '${prefix}ai'

@description('User-assigned managed identity name')
param managedIdentityName string = '${prefix}-identity'

@description('Set to true when re-deploying on existing infra to skip role assignments that already exist')
param skipRoleAssignments bool = false

// ---------------------------------------------------------------------------
// Derived names (unique within the resource group — not globally)
// ---------------------------------------------------------------------------
var amlWorkspaceName    = '${prefix}-mlw'
var amlComputeName      = '${prefix}compute'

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
    skipRoleAssignments: skipRoleAssignments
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
    skipRoleAssignments: skipRoleAssignments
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
    skipRoleAssignments: skipRoleAssignments
  }
}

// ---------------------------------------------------------------------------
// Storage Blob Data Contributor for AML workspace MI and compute MI
//
// AML jobs read input data assets and write prediction outputs via the
// workspace's linked storage account.  Both the workspace SystemAssigned MI
// and the compute cluster's SystemAssigned MI need Storage Blob Data
// Contributor on the storage account for job I/O to succeed.
//
// These cannot live inside storage.bicep (circular dep: aml takes storageId
// as input — storage can't also take amlWorkspaceMIPrincipalId as input).
// Instead, an 'existing' reference to the storage account is used here so
// the grants are applied after both modules complete.
// ---------------------------------------------------------------------------
var storageBlobDataContributorRoleId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  'ba92f5b4-2d11-453d-a403-e96b0029c9fe'  // Storage Blob Data Contributor
)

resource storageAccountRef 'Microsoft.Storage/storageAccounts@2023-01-01' existing = {
  name: storageAccountName
}

resource storageRoleForWorkspaceMI 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  name: guid(storageAccountRef.id, amlWorkspaceName, storageBlobDataContributorRoleId)
  scope: storageAccountRef
  properties: {
    roleDefinitionId: storageBlobDataContributorRoleId
    principalId: aml.outputs.workspaceMIPrincipalId
    principalType: 'ServicePrincipal'
  }
}

resource storageRoleForComputeMI 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  name: guid(storageAccountRef.id, amlComputeName, storageBlobDataContributorRoleId)
  scope: storageAccountRef
  properties: {
    roleDefinitionId: storageBlobDataContributorRoleId
    principalId: aml.outputs.computeMIPrincipalId
    principalType: 'ServicePrincipal'
  }
}

// ===========================================================================
// Outputs
// After deployment completes, copy these values into the "mlops-variables"
// variable group in Azure DevOps (see README.md — Step 7).
// ===========================================================================
output storageAccountName      string = storage.outputs.storageName
output keyVaultName            string = keyVault.outputs.keyVaultName
output acrName                 string = acr.outputs.acrName
output acrLoginServer          string = acr.outputs.acrLoginServer
output amlWorkspaceName        string = aml.outputs.workspaceName
output amlComputeName          string = aml.outputs.computeName
output managedIdentityName     string = managedIdentity.name
output managedIdentityClientId string = managedIdentity.properties.clientId
output appInsightsName         string = appInsights.name
