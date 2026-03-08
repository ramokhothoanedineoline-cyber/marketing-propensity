"""
register_model.py — Register a trained model artifact with Azure ML Model Registry.

After training, this script versions and tags the model so it can be referenced
reproducibly across batch scoring and deployment pipelines.

Usage:
    python src/register_model.py \
        --model_path    models/model.pkl \
        --workspace_name <NAME> \
        --resource_group <RG> \
        --subscription_id <SUB>

Authentication (choose one):
    • Set AZURE_CLIENT_ID / AZURE_CLIENT_SECRET / AZURE_TENANT_ID (service principal)
    • Run 'az login' to use interactive / Azure CLI credentials
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from azureml.core import Model, Workspace
from azureml.core.authentication import ServicePrincipalAuthentication


def get_workspace(args) -> Workspace:
    """Connect to Azure ML Workspace using service principal or CLI auth."""
    sp_id  = args.service_principal_id or os.environ.get("AZURE_CLIENT_ID")
    sp_pwd = args.service_principal_password or os.environ.get("AZURE_CLIENT_SECRET")
    tenant = args.tenant_id or os.environ.get("AZURE_TENANT_ID")

    if sp_id and sp_pwd and tenant:
        auth = ServicePrincipalAuthentication(
            tenant_id=tenant,
            service_principal_id=sp_id,
            service_principal_password=sp_pwd,
        )
        return Workspace(
            subscription_id=args.subscription_id,
            resource_group=args.resource_group,
            workspace_name=args.workspace_name,
            auth=auth,
        )
    # Fall back to interactive / Managed Identity / Azure CLI auth
    return Workspace(
        subscription_id=args.subscription_id,
        resource_group=args.resource_group,
        workspace_name=args.workspace_name,
    )


def load_metrics(model_dir: str) -> dict:
    """Load metrics.json from the model directory if it exists."""
    metrics_path = Path(model_dir) / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)
    return {}


def register_model(args) -> Model:
    print(f"Connecting to Azure ML workspace: {args.workspace_name} ...")
    ws = get_workspace(args)

    model_dir = str(Path(args.model_path).parent)
    metrics = load_metrics(model_dir)

    tags = {
        # Performance
        "roc_auc":         str(round(metrics.get("roc_auc", 0.0), 4)),
        "row_count":       str(metrics.get("row_count", "")),
        "positive_rate":   str(round(metrics.get("positive_rate", 0.0), 4)),
        # Model identity
        "model_type":      "LogisticRegression",
        "framework":       "scikit-learn==1.3.0",
        # Required version tracking tags (per MLOps requirements)
        "version":         args.version,
        "training_date":   datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "dataset_version": args.dataset_version,
        "dataset":         "bank_marketing",
    }
    if args.tags:
        for item in args.tags:
            k, v = item.split("=", 1)
            tags[k.strip()] = v.strip()

    print(f"Registering '{args.model_name}' from {args.model_path} ...")
    model = Model.register(
        workspace=ws,
        model_path=args.model_path,
        model_name=args.model_name,
        tags=tags,
        description=(
            "Logistic Regression binary classifier predicting customer subscription "
            "propensity for bank marketing campaigns (Bank Marketing Dataset)."
        ),
        model_framework=Model.Framework.SCIKITLEARN,
        model_framework_version="1.3.0",
    )

    print("\nModel registered successfully:")
    print(f"  Name    : {model.name}")
    print(f"  Version : {model.version}")
    print(f"  ID      : {model.id}")
    print(f"  Tags    : {model.tags}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register a trained scikit-learn model with Azure ML Model Registry."
    )
    parser.add_argument("--model_path",   default="models/model.pkl")
    parser.add_argument("--model_name",   default="marketing-propensity-model")
    parser.add_argument("--workspace_name",  required=True)
    parser.add_argument("--resource_group",  required=True)
    parser.add_argument("--subscription_id", required=True)
    parser.add_argument("--tenant_id",                    default=None)
    parser.add_argument("--service_principal_id",         default=None)
    parser.add_argument("--service_principal_password",   default=None)
    parser.add_argument(
        "--version",
        default="1.0",
        help="Model version label for the 'version' tag (default: 1.0)",
    )
    parser.add_argument(
        "--dataset_version",
        default="1.0",
        help="Dataset version label for the 'dataset_version' tag (default: 1.0)",
    )
    parser.add_argument(
        "--tags", nargs="*", metavar="KEY=VALUE",
        help="Additional tags, e.g. --tags experiment=run42 branch=main",
    )
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        print(f"ERROR: Model not found at '{args.model_path}'. Train the model first.", file=sys.stderr)
        sys.exit(1)

    register_model(args)


if __name__ == "__main__":
    main()
