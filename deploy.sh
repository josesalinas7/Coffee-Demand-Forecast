#!/usr/bin/env bash
# deploy.sh — Build & deploy to GCP Cloud Run
# Usage:  ./deploy.sh [PROJECT_ID] [REGION]
set -euo pipefail

PROJECT=${1:-$(gcloud config get-value project)}
REGION=${2:-us-central1}
SERVICE=coffee-demand-forecast
IMAGE=gcr.io/${PROJECT}/${SERVICE}

echo "═══ Building image ═══"
gcloud builds submit --tag "${IMAGE}" --project "${PROJECT}"

echo "═══ Deploying to Cloud Run ═══"
gcloud run deploy "${SERVICE}" \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 4 \
  --port 8080 \
  --project "${PROJECT}"

URL=$(gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT}" --format 'value(status.url)')
echo ""
echo "═══ Deployed ═══"
echo "URL: ${URL}"
echo ""

# Schedule daily retraining at 04:00 UTC
echo "═══ Creating Cloud Scheduler job ═══"
gcloud scheduler jobs create http "${SERVICE}-daily-train" \
  --schedule "0 4 * * *" \
  --uri "${URL}/train" \
  --http-method POST \
  --time-zone "Etc/UTC" \
  --location "${REGION}" \
  --project "${PROJECT}" \
  --attempt-deadline 600s \
  2>/dev/null || echo "Scheduler job already exists — updating…" && \
  gcloud scheduler jobs update http "${SERVICE}-daily-train" \
    --schedule "0 4 * * *" \
    --uri "${URL}/train" \
    --http-method POST \
    --time-zone "Etc/UTC" \
    --location "${REGION}" \
    --project "${PROJECT}" \
    --attempt-deadline 600s

echo "✔ Done. Daily retrain scheduled at 04:00 UTC."
