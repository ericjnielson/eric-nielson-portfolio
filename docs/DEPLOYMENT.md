# Deployment

## Automatic production releases

Google Cloud Build deploys each push to `main` to the `eniel-portfolio` Cloud Run
service in `us-central1`. The trigger is configured in Google Cloud. Keep it as
the only automatic deployment to this service. Adding a GitHub Actions push
trigger would start a second rollout and could exhaust regional CPU quota.
The two `idx-test2-3592241` triggers in [Cloud Build](https://console.cloud.google.com/cloud-build/triggers?project=robotic-branch-452315-m3)
are disabled so merges leave the test services unchanged.

After merging, find the commit in [Cloud Build history](https://console.cloud.google.com/cloud-build/builds?project=robotic-branch-452315-m3).
In [Cloud Run revision history](https://console.cloud.google.com/run/detail/us-central1/eniel-portfolio/revisions?project=robotic-branch-452315-m3),
verify that the serving revision points to that commit and receives 100% of
traffic. Check [the live portfolio](https://eniel-portfolio.com/).

## Manual fallback

If the automatic trigger fails or is unavailable, check that no rollout is
still running and that the commit is not already serving traffic. In GitHub,
open **Actions → Deploy to Cloud Run → Run workflow** and select `main`.
The workflow prints the service URL when it finishes.

The steps below set up the optional manual workflow
(`.github/workflows/google-cloudrun-docker.yml`) using Workload Identity
Federation. Automatic releases work independently of this setup.

---

### 1. One-time Google Cloud setup for GitHub Actions

Run these in Cloud Shell (or locally with `gcloud`). Fill in the values at top.

The live portfolio is the `eniel-portfolio` service in `us-central1`
(https://eniel-portfolio-1048043412760.us-central1.run.app).

```bash
# ---- values for this project ----
export PROJECT_ID="robotic-branch-452315-m3"
export REGION="us-central1"
export SERVICE="eniel-portfolio"
export REPO="ericjnielson/eric-nielson-portfolio"
export DEPLOYER="gh-deployer"                  # name for the deploy service account
# ----------------------------------

export PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
gcloud config set project "$PROJECT_ID"

# Enable required APIs
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  iamcredentials.googleapis.com

# Create the deployer service account the Action will impersonate
gcloud iam service-accounts create "$DEPLOYER" \
  --display-name="GitHub Actions deployer"
export SA_EMAIL="${DEPLOYER}@${PROJECT_ID}.iam.gserviceaccount.com"

# Grant it the roles needed for a source-based Cloud Run deploy
for ROLE in \
  roles/run.admin \
  roles/cloudbuild.builds.editor \
  roles/artifactregistry.admin \
  roles/storage.admin \
  roles/iam.serviceAccountUser ; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA_EMAIL}" --role="$ROLE"
done
```

### 2. Create the Workload Identity pool + provider

```bash
gcloud iam workload-identity-pools create "github-pool" \
  --location="global" --display-name="GitHub pool"

gcloud iam workload-identity-pools providers create-oidc "github-provider" \
  --location="global" --workload-identity-pool="github-pool" \
  --display-name="GitHub provider" \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository=='${REPO}'"

# Allow the GitHub repo's identity to impersonate the deployer service account
gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/github-pool/attribute.repository/${REPO}"

# Print the provider resource string you'll paste into GitHub
echo "GCP_WORKLOAD_IDENTITY_PROVIDER = projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/github-pool/providers/github-provider"
echo "GCP_DEPLOY_SERVICE_ACCOUNT     = ${SA_EMAIL}"
```

### 3. Add GitHub repository variables

In GitHub: **Settings → Secrets and variables → Actions → Variables → New
repository variable**. Add:

| Variable | Value |
| --- | --- |
| `GCP_PROJECT_ID` | your project id |
| `CLOUD_RUN_SERVICE` | your Cloud Run service name |
| `GCP_REGION` | `us-central1` (optional; this is the default) |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | the `projects/.../providers/github-provider` string printed above |
| `GCP_DEPLOY_SERVICE_ACCOUNT` | the `gh-deployer@...` email printed above |

---

### Manual deployment notes

- **Env vars are preserved.** The workflow does not override env vars, so values
  already set on the service (e.g. `OPENAI_API_KEY`) carry over. To change them,
  edit the service in the Cloud Run console or add an `env_vars` block to the
  deploy step.
- **First run builds from source.** `--source .` uses Cloud Build to build the
  `Dockerfile` and push to an auto-created `cloud-run-source-deploy` Artifact
  Registry repo. If a build fails with a permission error, grant the named role
  to the deployer SA and re-run.
- **Manual deploy** (no Action) remains available:
  `gcloud run deploy "$SERVICE" --source . --region "$REGION"`.
