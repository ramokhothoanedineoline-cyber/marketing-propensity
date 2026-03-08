"""
pipeline.py — Azure ML batch-scoring pipeline orchestration script.

Defines and submits the marketing propensity batch scoring pipeline using
the Azure ML SDK v2. The pipeline:
  1. Loads the latest registered model from the AML Model Registry
  2. Scores the batch input CSV (loaded from Blob Storage)
  3. Writes predictions to the batch-predictions blob container

Usage:
    python src/pipeline.py \
        --subscription_id <SUBSCRIPTION_ID> \
        --resource_group  ml-project-rg \
        --workspace_name  marketingprop-mlw \
        --batch_input_path azureml://datastores/workspaceblobstore/paths/batch-input/batch_input.csv

Environment variables (alternative to CLI args):
    AZURE_SUBSCRIPTION_ID
    AZURE_RESOURCE_GROUP
    AML_WORKSPACE_NAME

Authentication: uses DefaultAzureCredential (supports az login, Managed Identity,
and service principal via AZURE_CLIENT_ID / AZURE_CLIENT_SECRET / AZURE_TENANT_ID).
"""

import argparse
import os
import sys
from pathlib import Path

from azure.ai.ml import MLClient, Input, Output, command
from azure.ai.ml.constants import AssetTypes, InputOutputModes
from azure.ai.ml.dsl import pipeline
from azure.identity import DefaultAzureCredential


def get_client(args) -> MLClient:
    """Create an MLClient using DefaultAzureCredential."""
    return MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace_name,
    )


def build_and_submit(client: MLClient, args) -> None:
    """Build the batch-scoring pipeline and submit it to AML."""

    # ── Batch-scoring component ────────────────────────────────────────────
    score_component = command(
        name="batch_score_marketing_propensity",
        display_name="Batch Scoring — Marketing Propensity",
        description=(
            "Load model from registry, score batch input CSV, "
            "write predictions to Blob Storage."
        ),
        code=str(Path(__file__).parent),       # src/
        command=(
            "python score_batch.py"
            " --data_path   ${{inputs.batch_input}}"
            " --model_path  ${{inputs.model_path}}/model.pkl"
            " --output_path ${{outputs.predictions}}/predictions.csv"
        ),
        environment=f"azureml:{args.environment}@latest",
        compute=args.compute,
        inputs={
            "batch_input": Input(
                type=AssetTypes.URI_FILE,
                mode=InputOutputModes.RO_MOUNT,
            ),
            "model_path": Input(
                type=AssetTypes.URI_FOLDER,
                mode=InputOutputModes.RO_MOUNT,
            ),
        },
        outputs={
            "predictions": Output(
                type=AssetTypes.URI_FOLDER,
                mode=InputOutputModes.RW_MOUNT,
            ),
        },
    )

    # ── Pipeline definition ────────────────────────────────────────────────
    @pipeline(
        name="marketing_propensity_batch_scoring",
        display_name="Marketing Propensity — Batch Scoring Pipeline",
        description="Load model → score batch input CSV → write predictions.",
        tags={"project": "marketing-propensity", "type": "batch-scoring"},
    )
    def batch_scoring_pipeline(batch_input, model_path):
        score_step = score_component(
            batch_input=batch_input,
            model_path=model_path,
        )
        return {"predictions": score_step.outputs.predictions}

    # ── Resolve latest model from registry ────────────────────────────────
    model_versions = list(client.models.list(name=args.model_name))
    if not model_versions:
        print(
            f"ERROR: No model named '{args.model_name}' found in the AML Model Registry.\n"
            "       Run the training pipeline first (pipelines/train-model.yml).",
            file=sys.stderr,
        )
        sys.exit(1)

    latest_model = sorted(model_versions, key=lambda m: int(m.version))[-1]
    print(f"Using model: {args.model_name} v{latest_model.version}")

    # ── Build and submit ───────────────────────────────────────────────────
    pipeline_job = batch_scoring_pipeline(
        batch_input=Input(type=AssetTypes.URI_FILE, path=args.batch_input_path),
        model_path=Input(type=AssetTypes.URI_FOLDER, path=latest_model.path),
    )
    pipeline_job.settings.default_compute = args.compute
    pipeline_job.settings.default_datastore = "workspaceblobstore"

    print("Submitting batch scoring pipeline to Azure ML...")
    job = client.jobs.create_or_update(
        pipeline_job,
        experiment_name="marketing_propensity_batch_scoring",
    )
    print(f"Pipeline submitted  : {job.name}")
    studio_url = job.services.get("Studio", {})
    if hasattr(studio_url, "endpoint"):
        print(f"Azure ML Studio URL : {studio_url.endpoint}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit the marketing propensity batch scoring AML pipeline."
    )
    parser.add_argument(
        "--subscription_id",
        default=os.environ.get("AZURE_SUBSCRIPTION_ID"),
        help="Azure subscription ID (or set AZURE_SUBSCRIPTION_ID)",
    )
    parser.add_argument(
        "--resource_group",
        default=os.environ.get("AZURE_RESOURCE_GROUP", "ml-project-rg"),
        help="Azure resource group (default: ml-project-rg)",
    )
    parser.add_argument(
        "--workspace_name",
        default=os.environ.get("AML_WORKSPACE_NAME", "marketingprop-mlw"),
        help="AML workspace name (default: marketingprop-mlw)",
    )
    parser.add_argument(
        "--model_name",
        default="marketing-propensity-model",
        help="Registered model name in the AML Model Registry",
    )
    parser.add_argument(
        "--environment",
        default="marketing-propensity-env",
        help="Registered AML environment name",
    )
    parser.add_argument(
        "--compute",
        default="marketingpropcompute",
        help="AML compute cluster name (default: marketingpropcompute)",
    )
    parser.add_argument(
        "--batch_input_path",
        required=True,
        help=(
            "URI to the batch input CSV, e.g. "
            "azureml://datastores/workspaceblobstore/paths/batch-input/batch_input.csv"
        ),
    )
    args = parser.parse_args()

    if not args.subscription_id:
        print(
            "ERROR: --subscription_id is required (or set AZURE_SUBSCRIPTION_ID)",
            file=sys.stderr,
        )
        sys.exit(1)

    client = get_client(args)
    build_and_submit(client, args)


if __name__ == "__main__":
    main()
