## Rollback Plan

If the deployed model performs poorly or significant data drift
is detected, stop the current container and deploy the baseline
classifier using the previous model version.

docker run --rm -p 8000:8000 -e MODEL_PATH=models/classifier_baseline.pkl fashion-api

Investigate the drift, evaluate the new model and redeploy only
after successful validation and testing.