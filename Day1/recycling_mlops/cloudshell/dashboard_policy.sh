# Let the notebook's role create ONE CloudWatch dashboard (this project's)
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
SM_ROLE_ARN=$(aws sagemaker describe-domain --domain-id $(aws sagemaker list-domains --query 'Domains[0].DomainId' --output text) --query DefaultUserSettings.ExecutionRole --output text)
SM_ROLE=${SM_ROLE_ARN##*/}
mkdir -p ~/recycling && cd ~/recycling
cat > dashboard-policy.json <<JSON
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"cloudwatch:PutDashboard","Resource":"arn:aws:cloudwatch::$ACCOUNT:dashboard/recycling-classifier-course-dashboard"}]}
JSON
aws iam put-role-policy --role-name $SM_ROLE --policy-name AllowCourseCloudWatchDashboard --policy-document file://dashboard-policy.json
aws iam list-role-policies --role-name $SM_ROLE --query PolicyNames --output text
