"""
lambda_deploy_model.py - the Lambda function that swaps the better model into the live endpoint.

WHO CALLS IT
    Only the SageMaker Pipeline, in its last step ("DeployBetterCandidate"),
    and only when the referee step said should_deploy = 1.

WHAT IT DOES
    1. create_model           - registers the new model.tar.gz + the inference container
    2. create_endpoint_config - "run that model on 1 x ml.m5.large, capture all traffic"
    3. update_endpoint        - point the existing endpoint at the new config.
                                SageMaker starts the new model, then moves traffic over
                                with no downtime (blue/green), then stops the old one.
    4. writes current_metrics.json so the NEXT retraining is compared with THIS model.

ANALOGY
    Changing a shop's shelf without closing the shop: the new shelf is built next to
    the old one, customers are moved over, then the old shelf is taken away.

LAMBDA SETTINGS
    In the console the file is saved as lambda_function.py, so the handler is the
    default lambda_function.lambda_handler.   Runtime: Python 3.15   Timeout: 1 min
"""

import json
import os
import re
import time
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

sm = boto3.client("sagemaker")
s3 = boto3.client("s3")


def _safe_name(prefix):
    """Create a unique SageMaker resource name from a readable prefix.
    This prevents model and endpoint-config name collisions every time the pipeline deploys a candidate.
    """
    cleaned = re.sub(r"[^A-Za-z0-9-]", "-", prefix).strip("-")
    suffix = str(int(time.time()))           # e.g. 1796201234 (seconds since 1970)
    max_prefix = 63 - len(suffix) - 1        # SageMaker names may be at most 63 characters
    return f"{cleaned[:max_prefix]}-{suffix}"


def _parse_s3_uri(uri):
    """Split an S3 URI into the bucket and object key that boto3 needs.
    This is used when writing the current deployed model's metric record back to S3."""
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Expected s3:// URI, got {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def _endpoint_exists(endpoint_name):
    """Check whether the production endpoint already exists.
    The deploy Lambda uses this to choose between creating the endpoint once or updating it later.
    """
    try:
        sm.describe_endpoint(EndpointName=endpoint_name)
        return True
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code == "ValidationException":
            return False
        raise


def _put_current_metrics(uri, payload):
    """Write the new deployed model's metrics and metadata to S3.
    Future pipeline runs compare against this record before deciding whether to deploy a new candidate.
    """
    bucket, key = _parse_s3_uri(uri)
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def lambda_handler(event, context):
    """Deploy a pipeline-approved model candidate to the real-time endpoint.
    This creates a new SageMaker model and endpoint config, then creates or updates the stable endpoint name.
    """
    # Everything arrives from the pipeline's LambdaStep "inputs" (see pipeline_definition.py)
    endpoint_name = event["endpoint_name"]
    model_data = event["model_data"]                  # s3://.../model.tar.gz of the new model
    role_arn = event["role_arn"]                      # role the endpoint uses to read S3
    image_uri = event["inference_image_uri"]          # Hugging Face inference container
    instance_type = event.get("instance_type", "ml.m5.large")
    data_capture_s3_uri = event["data_capture_s3_uri"]
    current_metrics_s3_uri = event["current_metrics_s3_uri"]
    candidate_accuracy = float(event["candidate_accuracy"])
    region = os.environ.get("AWS_REGION", boto3.session.Session().region_name)

    model_name = _safe_name(f"{endpoint_name}-model")
    endpoint_config_name = _safe_name(f"{endpoint_name}-config")

    # 1. Register the model: "this container + these weights + run inference.py"
    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=role_arn,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                "SAGEMAKER_REGION": region,
            },
        },
    )

    # 2. Describe how to run it: one ml.m5.large, 100% of traffic, record every request
    sm.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InitialInstanceCount": 1,
                "InstanceType": instance_type,
                "InitialVariantWeight": 1.0,
            }
        ],
        DataCaptureConfig={
            "EnableCapture": True,
            "InitialSamplingPercentage": 100,
            "DestinationS3Uri": data_capture_s3_uri,
            "CaptureOptions": [{"CaptureMode": "Input"}, {"CaptureMode": "Output"}],
            "CaptureContentTypeHeader": {"JsonContentTypes": ["application/json"]},
        },
    )

    # 3. Swap: update the live endpoint (or create it the very first time)
    if _endpoint_exists(endpoint_name):
        sm.update_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_config_name,
        )
        status = "update-started"
    else:
        sm.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_config_name,
        )
        status = "create-started"

    # 4. Remember the new champion's score for the next comparison
    _put_current_metrics(
        current_metrics_s3_uri,
        {
            "accuracy": candidate_accuracy,
            "model_data": model_data,
            "model_name": model_name,
            "endpoint_name": endpoint_name,
            "endpoint_config_name": endpoint_config_name,
            "status": status,
            "updated_at_epoch": int(time.time()),
        },
    )

    # The pipeline reads these three values as the step's outputs
    return {
        "status": status,
        "endpoint_name": endpoint_name,
        "model_name": model_name,
    }
