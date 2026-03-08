// =============================================================================
// keyvault.bicep — Azure Key Vault Module
//
// Creates:
//   • Key Vault (RBAC authorisation mode, soft-delete enabled, 7-day retention)
//
// Parameters:
//   location       — Azure region
//   keyVaultName   — globally unique Key Vault name
// =============================================================================

param location string
param keyVaultName string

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
// Outputs
// ---------------------------------------------------------------------------
output keyVaultId   string = keyVault.id
output keyVaultName string = keyVault.name
