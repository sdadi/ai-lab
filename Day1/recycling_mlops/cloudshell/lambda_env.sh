# The API Lambda's settings (same values the notebook printed in step 15)
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
python3 - <<PY > env.json
import json
labels = ["aluminium", "batteries", "cardboard", "disposable plates", "glass", "hard plastic",
          "paper", "paper towel", "polystyrene", "soft plastics", "takeaway cups"]
print(json.dumps({"Variables": {
    "SAGEMAKER_ENDPOINT_NAME": "recycling-classifier-course-endpoint",
    "LOW_CONFIDENCE_BUCKET": "sagemaker-us-east-1-$ACCOUNT",
    "LOW_CONFIDENCE_PREFIX": "recycling-classifier-course/low-confidence",
    "PIPELINE_NAME": "recycling-classifier-course-pipeline",
    "CONFIDENCE_THRESHOLD": "0.65",
    "MIN_RETRAIN_ITEMS": "3",
    "BEDROCK_MODEL_ID": "global.anthropic.claude-sonnet-4-6",
    "ALLOWED_LABELS_JSON": json.dumps(labels),
    "METRIC_NAMESPACE": "RecyclingClassifierCourse"}}, indent=2))
PY
cat env.json
aws lambda update-function-configuration --function-name recycling-classify-api --environment file://env.json --query 'Environment.Variables.SAGEMAKER_ENDPOINT_NAME' --output text
