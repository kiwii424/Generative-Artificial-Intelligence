# Cloud Run deployment notes

How the service in `src/qa_agent` is packaged and deployed to Google Cloud Run, and the problems hit on the way.

```text
Source -> docker buildx (linux/amd64) -> Artifact Registry -> Cloud Run (asia-east1) -> public HTTPS API
```

## One-time project setup

```bash
gcloud config set project genai-research-qa-agent
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
gcloud config set run/region asia-east1
gcloud artifacts repositories create genai-repo \
  --repository-format=docker --location=asia-east1
gcloud auth configure-docker asia-east1-docker.pkg.dev
```

Cloud Run, Artifact Registry and Cloud Build all need a billing account linked to the project, even inside the free tier (`gcloud billing projects describe genai-research-qa-agent` should show `billingEnabled: true`).

## Build and deploy

[`scripts/deploy_cloud.sh`](scripts/deploy_cloud.sh) builds the image for `linux/amd64` with `docker buildx`, pushes it to Artifact Registry, deploys it, and checks `/health`. Cloud Run settings in the script:

- `--allow-unauthenticated`: public HTTPS endpoint
- `--memory 512Mi --cpu 1 --timeout 300`
- `--set-env-vars OPENROUTER_API_KEY=...,OPENROUTER_MODEL=...`: the LLM is called through OpenRouter

The first manual deploy also set `--min-instances 0 --max-instances 1`, to scale to zero when idle and cap cost.

## Problems and fixes

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| `Billing account for project is not found` | no billing account linked | linked one; checked with `gcloud billing projects describe` |
| `Cannot connect to the Docker daemon` | Docker Desktop not running | started it; checked with `docker info` |
| `JSONArgsRecommended` build warning | shell-form `CMD` in the Dockerfile | JSON form: `CMD ["sh", "-c", "uvicorn qa_agent.main:app --host 0.0.0.0 --port ${PORT}"]` |
| `Image ... not found` at deploy | image was never pushed | `docker push`, then `gcloud artifacts docker images list` to confirm |
| `Container manifest type ... must support amd64/linux` | image built on Apple Silicon (arm64) | `docker buildx build --platform linux/amd64 ... --push` |
