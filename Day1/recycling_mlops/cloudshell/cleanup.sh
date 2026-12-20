# Delete everything this project created (run in CloudShell, us-east-1)
REGION=us-east-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
PROJECT=recycling-classifier-course
BUCKET=sagemaker-$REGION-$ACCOUNT

# 1) The endpoint (the part that costs money every hour), its configs and the models they use
aws sagemaker delete-endpoint --endpoint-name $PROJECT-endpoint && echo "deleted endpoint"
for C in $(aws sagemaker list-endpoint-configs --name-contains $PROJECT --query 'EndpointConfigs[].EndpointConfigName' --output text); do
  for M in $(aws sagemaker describe-endpoint-config --endpoint-config-name $C --query 'ProductionVariants[].ModelName' --output text); do
    aws sagemaker delete-model --model-name $M && echo "deleted model $M"
  done
  aws sagemaker delete-endpoint-config --endpoint-config-name $C && echo "deleted config $C"
done

# 2) The retraining pipeline (its run history goes with it)
aws sagemaker delete-pipeline --pipeline-name $PROJECT-pipeline --query PipelineArn --output text

# 3) The public API, both Lambdas, their roles and log groups
API_ID=$(aws apigatewayv2 get-apis --query "Items[?Name=='recycling-classifier-api'].ApiId" --output text)
aws apigatewayv2 delete-api --api-id $API_ID && echo "deleted API $API_ID"
for F in recycling-deploy-model recycling-classify-api; do
  ROLE=$(aws lambda get-function-configuration --function-name $F --query Role --output text | awk -F/ '{print $NF}')
  aws lambda delete-function --function-name $F && echo "deleted Lambda $F"
  for P in $(aws iam list-role-policies --role-name $ROLE --query PolicyNames --output text); do
    aws iam delete-role-policy --role-name $ROLE --policy-name $P
  done
  for A in $(aws iam list-attached-role-policies --role-name $ROLE --query 'AttachedPolicies[].PolicyArn' --output text); do
    aws iam detach-role-policy --role-name $ROLE --policy-arn $A
    case $A in *:$ACCOUNT:*AWSLambdaBasicExecutionRole-*) aws iam delete-policy --policy-arn $A;; esac
  done
  aws iam delete-role --role-name $ROLE && echo "deleted role $ROLE"
  aws logs delete-log-group --log-group-name /aws/lambda/$F && echo "deleted logs of $F"
done

# 4) The two permissions added to the SageMaker role (steps 11 and 13)
SM_ROLE_ARN=$(aws sagemaker describe-domain --domain-id $(aws sagemaker list-domains --query 'Domains[0].DomainId' --output text) --query DefaultUserSettings.ExecutionRole --output text)
SM_ROLE=${SM_ROLE_ARN##*/}
aws iam delete-role-policy --role-name $SM_ROLE --policy-name AllowPipelineToCallDeployLambda
aws iam delete-role-policy --role-name $SM_ROLE --policy-name AllowCourseCloudWatchDashboard

# 5) Dashboard and endpoint logs
aws cloudwatch delete-dashboards --dashboard-names $PROJECT-dashboard && echo "deleted dashboard"
aws logs delete-log-group --log-group-name /aws/sagemaker/Endpoints/$PROJECT-endpoint && echo "deleted endpoint logs"

# 6) The S3 bucket: look first, then delete it if everything in it is from this project
aws s3 ls s3://$BUCKET/
# aws s3 rb s3://$BUCKET --force

# 7) Check: these should all print nothing
aws sagemaker list-endpoints --name-contains $PROJECT --query 'Endpoints[].EndpointName' --output text
aws sagemaker list-models --name-contains $PROJECT --query 'Models[].ModelName' --output text
aws lambda list-functions --query "Functions[?starts_with(FunctionName,'recycling')].FunctionName" --output text
aws apigatewayv2 get-apis --query "Items[?Name=='recycling-classifier-api'].ApiId" --output text
