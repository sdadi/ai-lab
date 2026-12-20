# Put the two Lambda files into the functions (same as pasting them into the console editor)
# First upload recycling_mlops.zip to CloudShell: Actions -> Upload file. It lands in your home folder.
cd ~ && unzip -o -q recycling_mlops.zip
mkdir -p ~/recycling && cd ~/recycling
cp ~/recycling_mlops/scripts/lambda_deploy_model.py lambda_function.py && zip -q deploy.zip lambda_function.py
cp ~/recycling_mlops/scripts/lambda_api_handler.py  lambda_function.py && zip -q api.zip lambda_function.py
aws lambda update-function-code --function-name recycling-deploy-model --zip-file fileb://deploy.zip --query CodeSha256 --output text
aws lambda update-function-code --function-name recycling-classify-api --zip-file fileb://api.zip --query CodeSha256 --output text
aws lambda wait function-updated --function-name recycling-deploy-model
aws lambda wait function-updated --function-name recycling-classify-api
# SageMaker and Bedrock calls are slow: give the functions 1 minute instead of the default 3 seconds
aws lambda update-function-configuration --function-name recycling-deploy-model --timeout 60 --query '[FunctionName,Timeout]' --output text
aws lambda update-function-configuration --function-name recycling-classify-api --timeout 60 --memory-size 256 --query '[FunctionName,Timeout,MemorySize]' --output text
