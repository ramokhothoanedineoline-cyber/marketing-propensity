// =============================================================================
// storage.bicep — Azure Storage Account Module
//
// Creates:
//   • Azure Storage Account (StorageV2, LRS, HTTPS-only, no public access)
//   • Blob service with four containers:
//       training-data       — raw CSVs for training jobs
//       batch-input         — data files queued for batch prediction
//       batch-predictions   — prediction outputs from score_batch.py
//       models              — serialised model artefacts
//   • RBAC: Storage Blob Data Contributor scoped to the managed identity
//
// Parameters:
//   location                      — Azure region
//   storageAccountName             — globally unique storage account name
//   managedIdentityPrincipalId     — object ID of the User-Assigned Managed Identity
// =============================================================================

param location string
param storageAccountName string
param managedIdentityPrincipalId string
// Set true to skip role assignment creation when they already exist
// (prevents RoleAssignmentExists errors on re-deployments)
param skipRoleAssignments bool = false

var storageBlobDataContributorId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
)

// ---------------------------------------------------------------------------
// Storage Account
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

// ---------------------------------------------------------------------------
// Blob Containers
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// RBAC: grant Managed Identity Storage Blob Data Contributor on this account
// ---------------------------------------------------------------------------
resource roleMiStorage 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  name: guid(storage.id, managedIdentityPrincipalId, 'storageBlobDataContributor')
  scope: storage
  properties: {
    roleDefinitionId: storageBlobDataContributorId
    principalId: managedIdentityPrincipalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Outputs
// ---------------------------------------------------------------------------
output storageId   string = storage.id
output storageName string = storage.name
