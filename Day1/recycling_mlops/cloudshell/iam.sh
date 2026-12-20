# Who am I and what are the names we need?
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=us-east-1
BUCKET=sagemaker-$REGION-$ACCOUNT
PROJECT=recycling-classifier-course
SM_ROLE_ARN=$(aws sagemaker describe-domain --domain-id $(aws sagemaker list-domains --query 'Domains[0].DomainId' --output text) --query DefaultUserSettings.ExecutionRole --output text)
SM_ROLE=${SM_ROLE_ARN##*/}
DEPLOY_ROLE=$(aws lambda get-function-configuration --function-name recycling-deploy-model --query Role --output text | awk -F/ '{print $NF}')
API_ROLE=$(aws lambda get-function-configuration --function-name recycling-classify-api --query Role --output text | awk -F/ '{print $NF}')
echo $SM_ROLE $DEPLOY_ROLE $API_ROLE

# 1) Deploy Lambda: may create models/endpoint configs, update OUR endpoint, hand the SageMaker role to SageMaker, write the score card
cat > deploy-policy.json <<JSON
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["sagemaker:CreateModel","sagemaker:CreateEndpointConfig","sagemaker:CreateEndpoint","sagemaker:UpdateEndpoint","sagemaker:DescribeEndpoint"],
  "Resource":["arn:aws:sagemaker:$REGION:$ACCOUNT:model/$PROJECT-*","arn:aws:sagemaker:$REGION:$ACCOUNT:endpoint-config/$PROJECT-*","arn:aws:sagemaker:$REGION:$ACCOUNT:endpoint/$PROJECT-endpoint"]},
 {"Effect":"Allow","Action":"iam:PassRole","Resource":"$SM_ROLE_ARN","Condition":{"StringEquals":{"iam:PassedToService":"sagemaker.amazonaws.com"}}},
 {"Effect":"Allow","Action":"s3:PutObject","Resource":"arn:aws:s3:::$BUCKET/$PROJECT/model-registry/*"}]}
JSON
aws iam put-role-policy --role-name $DEPLOY_ROLE --policy-name RecyclingDeployModelPermissions --policy-document file://deploy-policy.json

# 2) API Lambda: call OUR endpoint, start OUR pipeline, use the low-confidence folder, ask Bedrock
cat > api-policy.json <<JSON
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"sagemaker:InvokeEndpoint","Resource":"arn:aws:sagemaker:$REGION:$ACCOUNT:endpoint/$PROJECT-endpoint"},
 {"Effect":"Allow","Action":"sagemaker:StartPipelineExecution","Resource":"arn:aws:sagemaker:$REGION:$ACCOUNT:pipeline/$PROJECT-pipeline"},
 {"Effect":"Allow","Action":["s3:PutObject","s3:GetObject","s3:DeleteObject"],"Resource":"arn:aws:s3:::$BUCKET/$PROJECT/low-confidence/*"},
 {"Effect":"Allow","Action":"s3:ListBucket","Resource":"arn:aws:s3:::$BUCKET","Condition":{"StringLike":{"s3:prefix":"$PROJECT/low-confidence/*"}}},
 {"Effect":"Allow","Action":["bedrock:InvokeModel","bedrock:Converse"],"Resource":"*"}]}
JSON
aws iam put-role-policy --role-name $API_ROLE --policy-name RecyclingClassifierApiPermissions --policy-document file://api-policy.json

# 3) SageMaker role: the pipeline's last step must be allowed to call the deploy Lambda
cat > pipeline-lambda-policy.json <<JSON
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"lambda:InvokeFunction","Resource":"arn:aws:lambda:$REGION:$ACCOUNT:function:recycling-deploy-model"}]}
JSON
aws iam put-role-policy --role-name $SM_ROLE --policy-name AllowPipelineToCallDeployLambda --policy-document file://pipeline-lambda-policy.json

# Check: list the inline policies of the three roles
for R in $DEPLOY_ROLE $API_ROLE $SM_ROLE; do echo "$R: $(aws iam list-role-policies --role-name $R --query PolicyNames --output text)"; done
