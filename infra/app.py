#!/usr/bin/env python3
"""CDK app entry point for the READYCAST stack."""
import os

import aws_cdk as cdk

from readycast_stack import ReadycastStack

app = cdk.App()
ReadycastStack(
    app,
    "ReadycastStack",
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1"),
    ),
    description="READYCAST — contested-logistics parts demand forecasting "
                "(data lake, forecast + API Lambdas, Bedrock co-pilot, "
                "dashboard, edge sync).",
)
app.synth()
