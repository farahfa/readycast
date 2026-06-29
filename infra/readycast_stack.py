"""
READYCAST cloud stack (AWS CDK v2, Python)
==========================================
Defines the cloud half of the edge+cloud architecture. Security posture is
called out inline; the design intent is a clear path to IL4/IL5 + FedRAMP.

Resources
---------
  KMS key                customer-managed, rotation enabled
  S3 data lake           versioned, KMS-encrypted, public access blocked, TLS-only
  Forecast Lambda        runs the engine (numpy/pandas via managed layer),
                         writes the bundle to S3; scheduled hourly
  API Lambda             reads the bundle, serves /forecast /risk /recommendations
                         /readiness /metrics /copilot; invokes Bedrock
  HTTP API Gateway       single $default route -> API Lambda (internal routing)
  Dashboard hosting      private S3 + CloudFront (OAC), TLS, no public bucket
  Edge sync endpoint     POST /sync route on the same API for Greengrass nodes

Least privilege
---------------
  - Forecast Lambda: write only its bundle prefix in the data lake.
  - API Lambda: read only the bundle prefix; invoke only Claude model ARNs;
    list inference profiles/foundation models (read-only discovery).
  - CloudFront reads the dashboard bucket via Origin Access Control only.
"""
from aws_cdk import (
    Stack,
    Duration,
    RemovalPolicy,
    CfnOutput,
    aws_s3 as s3,
    aws_kms as kms,
    aws_lambda as _lambda,
    aws_iam as iam,
    aws_logs as logs,
    aws_events as events,
    aws_events_targets as targets,
    aws_cloudfront as cloudfront,
    aws_cloudfront_origins as origins,
    aws_apigatewayv2 as apigw,
    aws_apigatewayv2_integrations as apigw_int,
)
from constructs import Construct

# Bundle prefix in the data lake; both Lambdas agree on this.
BUNDLE_KEY = "bundles/dashboard_data.json"
# AWS-managed layer that ships numpy + pandas for the forecast job (region-specific
# ARN is resolved at deploy time via the public layer name).
PANDAS_LAYER = "AWSSDKPandas-Python312"


class ReadycastStack(Stack):
    def __init__(self, scope: Construct, cid: str, **kwargs) -> None:
        super().__init__(scope, cid, **kwargs)

        # ---- encryption key ------------------------------------------------ #
        key = kms.Key(
            self, "ReadycastKey",
            description="READYCAST data-lake encryption key",
            enable_key_rotation=True,
            removal_policy=RemovalPolicy.RETAIN,
        )

        # ---- data lake ----------------------------------------------------- #
        data_lake = s3.Bucket(
            self, "DataLake",
            encryption=s3.BucketEncryption.KMS,
            encryption_key=key,
            versioned=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.RETAIN,
        )

        # Code asset shared by both Lambdas (repo root: engine/, api/, copilot/,
        # data/, lambda_forecast.py). Excludes local outputs + scratch.
        code = _lambda.Code.from_asset(
            "..",
            exclude=["infra", "outputs", "edge/spool", "dashboard",
                     "**/__pycache__", "*.md", ".git"],
        )

        pandas_layer = _lambda.LayerVersion.from_layer_version_arn(
            self, "PandasLayer",
            layer_version_arn=(
                f"arn:aws:lambda:{self.region}:336392948345:layer:{PANDAS_LAYER}:1"
            ),
        )

        # ---- forecast job Lambda ------------------------------------------ #
        forecast_fn = _lambda.Function(
            self, "ForecastJob",
            runtime=_lambda.Runtime.PYTHON_3_12,
            handler="lambda_forecast.handler",
            code=code,
            layers=[pandas_layer],
            timeout=Duration.minutes(5),
            memory_size=1024,
            log_retention=logs.RetentionDays.TWO_WEEKS,
            environment={
                "READYCAST_OUT_BUCKET": data_lake.bucket_name,
                "READYCAST_OUT_KEY": BUNDLE_KEY,
            },
        )
        # least privilege: write only the bundle prefix
        forecast_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["s3:PutObject"],
            resources=[data_lake.arn_for_objects("bundles/*")],
        ))
        key.grant_encrypt_decrypt(forecast_fn)

        # run hourly so the picture stays fresh as op-tempo changes
        events.Rule(
            self, "ForecastSchedule",
            schedule=events.Schedule.rate(Duration.hours(1)),
            targets=[targets.LambdaFunction(forecast_fn)],
        )

        # ---- API Lambda (+ Bedrock co-pilot) ------------------------------ #
        api_fn = _lambda.Function(
            self, "Api",
            runtime=_lambda.Runtime.PYTHON_3_12,
            handler="api/app.lambda_handler",  # dependency-free router
            code=code,
            timeout=Duration.seconds(30),
            memory_size=512,
            log_retention=logs.RetentionDays.TWO_WEEKS,
            environment={
                "READYCAST_BUNDLE_S3": f"s3://{data_lake.bucket_name}/{BUNDLE_KEY}",
                # BEDROCK_MODEL_ID left unset -> co-pilot auto-resolves an enabled model
            },
        )
        # read only the bundle prefix
        api_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["s3:GetObject"],
            resources=[data_lake.arn_for_objects("bundles/*")],
        ))
        key.grant_decrypt(api_fn)
        # invoke only Claude models (foundation models + cross-region profiles)
        api_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=[
                f"arn:aws:bedrock:*::foundation-model/anthropic.claude-*",
                f"arn:aws:bedrock:*:{self.account}:inference-profile/*claude*",
            ],
        ))
        # read-only model discovery so the co-pilot can find an enabled model
        api_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:ListFoundationModels", "bedrock:ListInferenceProfiles"],
            resources=["*"],
        ))

        # ---- HTTP API ------------------------------------------------------ #
        http_api = apigw.HttpApi(
            self, "HttpApi",
            description="READYCAST partner + dashboard API",
            cors_preflight=apigw.CorsPreflightOptions(
                allow_origins=["*"],
                allow_methods=[apigw.CorsHttpMethod.GET, apigw.CorsHttpMethod.POST],
                allow_headers=["content-type"],
            ),
        )
        api_integration = apigw_int.HttpLambdaIntegration("ApiIntegration", api_fn)
        # single catch-all; the Lambda routes internally on rawPath
        http_api.add_routes(
            path="/{proxy+}",
            methods=[apigw.HttpMethod.ANY],
            integration=api_integration,
        )

        # ---- dashboard hosting (private S3 + CloudFront OAC) -------------- #
        dashboard_bucket = s3.Bucket(
            self, "DashboardBucket",
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.RETAIN,
        )
        distribution = cloudfront.Distribution(
            self, "DashboardCdn",
            default_root_object="dashboard.html",
            default_behavior=cloudfront.BehaviorOptions(
                origin=origins.S3BucketOrigin.with_origin_access_control(dashboard_bucket),
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
            ),
        )

        # ---- outputs ------------------------------------------------------- #
        CfnOutput(self, "DataLakeBucket", value=data_lake.bucket_name)
        CfnOutput(self, "ApiUrl", value=http_api.api_endpoint)
        CfnOutput(self, "DashboardUrl",
                  value=f"https://{distribution.distribution_domain_name}/")
        CfnOutput(self, "DashboardBucketName", value=dashboard_bucket.bucket_name)
        CfnOutput(self, "ForecastFunction", value=forecast_fn.function_name)
