"""
pipeline_definition.py - the retraining "assembly line" as a SageMaker Pipeline.

THE PIPELINE (3 steps, run by SageMaker, started by the API Lambda)

    LowConfidenceS3Uri  (input: the S3 folder of Claude-labelled photos)
            │
    ┌───────▼─────────────────┐
    │ 1 TrainRecyclingClassifier │  GPU training job running train.py
    └───────┬─────────────────┘   (original photos + the new labelled photos)
            │ model.tar.gz
    ┌───────▼─────────────────┐
    │ 2 CompareCandidateToCurrent│  processing job running compare_model_metrics.py
    └───────┬─────────────────┘   -> evaluation.json {"should_deploy": 1 or 0}
            │
    ┌───────▼─────────────────┐
    │ 3 DeployOnlyIfAccuracyImproves │  condition: should_deploy == 1 ?
    └───────┬─────────────────┘
       yes  │            no -> stop (the live model stays)
    ┌───────▼─────────────────┐
    │   DeployBetterCandidate  │  Lambda step -> lambda_deploy_model.py
    └─────────────────────────┘

The notebook calls get_pipeline(...) and then pipeline.upsert(...), which saves
this recipe in SageMaker. Nothing runs until someone starts an execution.
"""

import os

import sagemaker
from sagemaker.huggingface import HuggingFace
from sagemaker.lambda_helper import Lambda
from sagemaker.processing import ProcessingInput
from sagemaker.processing import ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionEquals
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.lambda_step import LambdaOutput
from sagemaker.workflow.lambda_step import LambdaOutputTypeEnum
from sagemaker.workflow.lambda_step import LambdaStep
from sagemaker.workflow.parameters import ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep
from sagemaker.workflow.steps import TrainingStep


PROJECT = "recycling-classifier-course"
PIPELINE_NAME = f"{PROJECT}-pipeline"
ENDPOINT_NAME = f"{PROJECT}-endpoint"
MODEL_ID = "google/vit-base-patch16-224-in21k"
DATASET_ID = "viola77data/recycling-dataset"
TRAINING_INSTANCE_TYPE = "ml.g4dn.xlarge"   # 1 x NVIDIA T4 GPU
PROCESSING_INSTANCE_TYPE = "ml.m5.large"    # small CPU box for the comparison
DEPLOY_INSTANCE_TYPE = "ml.m5.large"        # the endpoint's computer
TRANSFORMERS_VERSION = "4.36.0"
PYTORCH_VERSION = "2.1.0"
PY_VERSION = "py310"


def get_pipeline(region, role, default_bucket, deploy_lambda_arn, inference_image_uri, scripts_dir=None):
    """Build and return the Pipeline object (the recipe). It does not start anything."""

    # A PipelineSession records each step's settings instead of starting jobs right away
    sagemaker_session = sagemaker.session.Session(default_bucket=default_bucket)
    pipeline_session = PipelineSession(
        boto_session=sagemaker_session.boto_session,
        sagemaker_client=sagemaker_session.sagemaker_client,
        default_bucket=default_bucket,
    )
    scripts_dir = scripts_dir or os.path.dirname(os.path.abspath(__file__))
    current_metrics_s3_uri = f"s3://{default_bucket}/{PROJECT}/model-registry/current_metrics.json"
    data_capture_s3_uri = f"s3://{default_bucket}/{PROJECT}/monitoring/data-capture"
    dataset_s3_uri = f"s3://{default_bucket}/{PROJECT}/datasets/recycling-hf-dataset"

    # The pipeline's one input. The API Lambda fills it in when it starts a run.
    low_confidence_s3_uri = ParameterString("LowConfidenceS3Uri", default_value="")

    # ---- Step 1: train (same estimator as the notebook, plus the feedback folder) ----
    estimator = HuggingFace(
        entry_point="train.py",
        source_dir=scripts_dir,
        role=role,
        instance_count=1,
        instance_type=TRAINING_INSTANCE_TYPE,
        transformers_version=TRANSFORMERS_VERSION,
        pytorch_version=PYTORCH_VERSION,
        py_version=PY_VERSION,
        metric_definitions=[{"Name": "validation:accuracy", "Regex": "accuracy=([0-9\\.]+)"}],
        hyperparameters={"low_confidence_s3_uri": low_confidence_s3_uri},
        sagemaker_session=pipeline_session,
    )

    train_args = estimator.fit(inputs={"dataset": dataset_s3_uri})
    step_train = TrainingStep(name="TrainRecyclingClassifier", step_args=train_args)

    # ---- Step 2: compare the new model with the live one ----
    processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_count=1,
        instance_type=PROCESSING_INSTANCE_TYPE,
        env={"CURRENT_METRICS_S3_URI": current_metrics_s3_uri},
        sagemaker_session=pipeline_session,
    )
    # A PropertyFile lets later steps read values out of evaluation.json
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )

    compare_args = processor.run(
        code=os.path.join(scripts_dir, "compare_model_metrics.py"),
        inputs=[
            ProcessingInput(
                source=step_train.properties.ModelArtifacts.S3ModelArtifacts,  # step 1's model.tar.gz
                destination="/opt/ml/processing/model",
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/evaluation",
            )
        ],
    )
    step_compare = ProcessingStep(
        name="CompareCandidateToCurrent",
        step_args=compare_args,
        property_files=[evaluation_report],
    )

    # ---- Step 3a: the deploy Lambda (only runs if the condition below is true) ----
    deploy_status = LambdaOutput(output_name="status", output_type=LambdaOutputTypeEnum.String)
    deployed_endpoint_name = LambdaOutput(output_name="endpoint_name", output_type=LambdaOutputTypeEnum.String)
    deployed_model_name = LambdaOutput(output_name="model_name", output_type=LambdaOutputTypeEnum.String)
    step_deploy = LambdaStep(
        name="DeployBetterCandidate",
        lambda_func=Lambda(function_arn=deploy_lambda_arn),
        inputs={
            "endpoint_name": ENDPOINT_NAME,
            "model_data": step_train.properties.ModelArtifacts.S3ModelArtifacts,
            "role_arn": role,
            "inference_image_uri": inference_image_uri,
            "instance_type": DEPLOY_INSTANCE_TYPE,
            "data_capture_s3_uri": data_capture_s3_uri,
            "current_metrics_s3_uri": current_metrics_s3_uri,
            "candidate_accuracy": JsonGet(
                step_name=step_compare.name,
                property_file=evaluation_report,
                json_path="metrics.accuracy.value",
            ),
        },
        outputs=[deploy_status, deployed_endpoint_name, deployed_model_name],
    )
    # ---- Step 3: the gate ----
    step_condition = ConditionStep(
        name="DeployOnlyIfAccuracyImproves",
        conditions=[
            ConditionEquals(
                left=JsonGet(
                    step_name=step_compare.name,
                    property_file=evaluation_report,
                    json_path="deployment.should_deploy",
                ),
                right=1,
            )
        ],
        if_steps=[step_deploy],   # better -> deploy
        else_steps=[],            # not better -> do nothing
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[low_confidence_s3_uri],
        steps=[step_train, step_compare, step_condition],
        sagemaker_session=pipeline_session,
    )
