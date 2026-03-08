"""
blob_utils.py — Azure Blob Storage helpers for the marketing propensity pipeline.

Upload / download wrappers used by:
  • score_batch.py  — upload prediction CSV to the 'predictions' container
  • app.py          — download model.pkl from the 'models' container at startup
  • CI/CD pipelines — push / pull training data and model artifacts

Authentication uses DefaultAzureCredential, which supports:
  • Service principal  (AZURE_CLIENT_ID / AZURE_CLIENT_SECRET / AZURE_TENANT_ID)
  • Managed Identity   (when running inside Azure compute)
  • Azure CLI          (az login, for local development)

No connection strings or storage keys are ever hard-coded.
"""

import os
from pathlib import Path
from typing import List

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient


def _get_client(account_name: str) -> BlobServiceClient:
    """Return an authenticated BlobServiceClient for the given storage account."""
    url = f"https://{account_name}.blob.core.windows.net"
    return BlobServiceClient(account_url=url, credential=DefaultAzureCredential())


def upload_file(
    account_name: str,
    container_name: str,
    blob_name: str,
    local_path: str,
    overwrite: bool = True,
) -> str:
    """
    Upload a local file to Azure Blob Storage.

    Args:
        account_name:   Storage account name (not the full URL).
        container_name: Target container name.
        blob_name:      Destination blob path  (e.g. 'predictions/2026-03-08.csv').
        local_path:     Source file path on disk.
        overwrite:      Replace the blob if it already exists.

    Returns:
        Full blob URL string.

    Example:
        upload_file("mktpropdevsa", "predictions", "2026-03-08/predictions.csv",
                    "outputs/predictions.csv")
    """
    client = _get_client(account_name)
    blob_client = client.get_blob_client(container=container_name, blob=blob_name)
    with open(local_path, "rb") as data:
        blob_client.upload_blob(data, overwrite=overwrite)
    url = blob_client.url
    print(f"Uploaded  {local_path}  →  {url}")
    return url


def download_file(
    account_name: str,
    container_name: str,
    blob_name: str,
    local_path: str,
) -> str:
    """
    Download a blob to a local file path.

    Creates parent directories automatically. Returns the local path.

    Example:
        download_file("mktpropdevsa", "models", "model.pkl", "models/model.pkl")
    """
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    client = _get_client(account_name)
    blob_client = client.get_blob_client(container=container_name, blob=blob_name)
    with open(local_path, "wb") as target:
        target.write(blob_client.download_blob().readall())
    print(f"Downloaded  {blob_name}  →  {local_path}")
    return local_path


def list_blobs(
    account_name: str,
    container_name: str,
    prefix: str = "",
) -> List[str]:
    """
    List blob names in a container, optionally filtered by a prefix.

    Example:
        list_blobs("mktpropdevsa", "predictions", prefix="2026-")
    """
    client = _get_client(account_name)
    container_client = client.get_container_client(container_name)
    return [b.name for b in container_client.list_blobs(name_starts_with=prefix)]


def delete_blob(
    account_name: str,
    container_name: str,
    blob_name: str,
) -> None:
    """Delete a single blob from a container."""
    client = _get_client(account_name)
    blob_client = client.get_blob_client(container=container_name, blob=blob_name)
    blob_client.delete_blob()
    print(f"Deleted  {blob_name}  from  {container_name}")
