// =============================================================================
// acr.bicep — Azure Container Registry Module
//
// Creates:
//   • Azure Container Registry (Basic SKU, admin user disabled)
//   • RBAC: AcrPull  — managed identity can pull images (scoring service)
//   • RBAC: AcrPush  — managed identity can push images (CI/CD pipelines)
//
// Parameters:
//   location                      — Azure region
//   acrName                        — globally unique registry name (alphanumeric only)
//   managedIdentityPrincipalId     — object ID of the User-Assigned Managed Identity
// =============================================================================

param location string
param acrName string
param managedIdentityPrincipalId string
// Set true to skip role assignment creation when they already exist
// (prevents RoleAssignmentExists errors on re-deployments)
param skipRoleAssignments bool = false

var acrPullId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '7f951dda-4ed3-4680-a7ca-43fe172d538d'
)
var acrPushId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '8311e382-0749-4cb8-b61a-304f252e45ec'
)

// ---------------------------------------------------------------------------
// Container Registry
// ---------------------------------------------------------------------------
resource acr 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' = {
  name: acrName
  location: location
  sku: { name: 'Basic' }
  properties: {
    adminUserEnabled: false
  }
}

// ---------------------------------------------------------------------------
// RBAC role assignments scoped to this registry
// ---------------------------------------------------------------------------
resource roleMiAcrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  name: guid(acr.id, managedIdentityPrincipalId, 'acrPull')
  scope: acr
  properties: {
    roleDefinitionId: acrPullId
    principalId: managedIdentityPrincipalId
    principalType: 'ServicePrincipal'
  }
}

resource roleMiAcrPush 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!skipRoleAssignments) {
  name: guid(acr.id, managedIdentityPrincipalId, 'acrPush')
  scope: acr
  properties: {
    roleDefinitionId: acrPushId
    principalId: managedIdentityPrincipalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------------------
// Outputs
// ---------------------------------------------------------------------------
output acrId          string = acr.id
output acrName        string = acr.name
output acrLoginServer string = acr.properties.loginServer
