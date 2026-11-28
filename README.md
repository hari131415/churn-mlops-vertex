# churn-mlops-vertex

End-to-end churn prediction on Google Cloud: a Vertex AI pipeline that trains and
gates an XGBoost model on telecom subscription data in BigQuery, a FastAPI service
on Cloud Run that serves it, and Vertex AI Model Monitoring watching for drift and
training/serving skew.

Data is the public [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
dataset (7,043 customers, ~26.5% churn).

```
          BigQuery                     Vertex AI Pipelines                       Model Registry
  ┌─────────────────────┐   ┌───────────────────────────────────────────┐   ┌──────────────────┐
  │ telco_customers_raw │──▶│ extract ─▶ train ─▶ evaluate ─▶ [gate] ──▶│──▶│ v1 v2 v3 ...     │
  │ training_baseline ◀─┼───│    │                              register │   │ @challenger      │
  └─────────────────────┘   └───────────────────────────────────────────┘   │ @champion        │
            ▲                                                               └────────┬─────────┘
            │                                                                        │
  ┌─────────┴──────────┐        ┌──────────────────────────┐                         │
  │   prediction_log   │◀───────│ Cloud Run: FastAPI       │◀── MODEL_URI (champion) ┘
  └─────────┬──────────┘        │ /predict /health         │
            │                   └──────────────────────────┘
            ▼
  Vertex AI Model Monitoring (daily) ──▶ alerts ──▶ docs/runbook.md
```

## What's in here

| Path | What it does |
|---|---|
| `src/churn/` | The actual ML code: cleaning, data contract checks, features, training, evaluation gate, registry helpers |
| `src/churn/serve/` | FastAPI app, request schema, async BigQuery prediction logging |
| `pipelines/` | KFP v2 components and the Vertex pipeline definition |
| `monitoring/` | Creates the Model Monitor + daily schedule |
| `sql/` | Table DDL, feature view (mirrors the Python features), incident queries |
| `docker/` | Serving and pipeline images |
| `.github/workflows/` | `ci.yml` on every PR, `cd.yml` for train → gate → deploy |
| `docs/runbook.md` | What to do when an alert fires, including rollback |

## Design notes

**One code path.** Pipeline components are thin wrappers around `churn.*`
functions. The same code runs in the local CLI, in pytest and on Vertex, so a bug
can be reproduced without spinning up a pipeline.

**One serialized object.** Preprocessing and the XGBoost model are saved as a
single sklearn `Pipeline`. Serving can't apply a different encoding than training did.

**Promotion is gated twice.** The pipeline only registers a model that clears the
absolute thresholds in `configs/config.yaml` *and* doesn't regress ROC-AUC by more
than 0.01 against the current champion. Then CD deploys it to a Cloud Run tag with
0% traffic, smoke-tests it, shifts traffic, and only then moves the `champion` alias.

**Monitoring without a Vertex endpoint.** Serving is on Cloud Run because it's
cheaper for this traffic profile and scales to zero in dev. Vertex Model Monitoring
v2 accepts BigQuery inputs, so the service writes each scored request to
`prediction_log` (batched, off the request path), and the monitor compares that
against the exact rows the model was trained on (`training_baseline`, written by the
pipeline's extract step).

**Threshold choice.** `scale_pos_weight` pushes probabilities up, so 0.5 isn't a
natural cut-off. 0.55 gave the best F1 on the holdout. Missing a churner costs more
than a false alarm, so the gate also enforces a recall floor.

## Results

Holdout set (20%, stratified, 1,409 customers), production config
(`random_state: 42`), from `make train` on the CSV:

| Metric | Value |
|---|---|
| ROC-AUC | 0.847 |
| PR-AUC | 0.657 |
| Recall @ 0.55 | 0.75 |
| Precision @ 0.55 | 0.56 |
| Brier | 0.165 |

Roughly in line with published results on this dataset. Anything above ~0.90 ROC-AUC
on it usually means leakage, and there's a test that fails if that happens.

## Live run on GCP

Run on 2026-11-28 in a new GCP project, commit `911064f` plus the two changes
below. Raw outputs are in `docs/live_runs/2026-11-28/`.

| Step | Result |
|---|---|
| Local `make train` (CSV) | ROC-AUC 0.847, PR-AUC 0.657, recall 0.75, precision 0.55, Brier 0.165; gate PASS |
| BigQuery load | 7,043 rows into `churn.telco_customers_raw`, feature view and `prediction_log` created |
| Images | pipeline + serving images built with Cloud Build and pushed to Artifact Registry |
| Vertex AI pipeline | **failed** twice in `extract-data`: `RESOURCE_EXHAUSTED` on `custom_model_training_cpus` (see below) |
| Train / gate / register | ran as a Cloud Run job (`python -m churn.job`): ROC-AUC 0.836, PR-AUC 0.669, recall 0.72, precision 0.53, Brier 0.166; gate PASS; registered as version 1 `challenger` |
| Cloud Run | `churn-service` revision `churn-service-00001-wwk`, private; `/health` ok, smoke test ok (smoke-high 0.889, smoke-low 0.045) |
| Traffic | 500 customers from the dataset in 10 batches of 50: all 200, p50 83 ms / p95 236 ms per batch |
| `prediction_log` | 502 rows in BigQuery (500 + 2 smoke) within 2 s of the requests |
| Promotion | version 1 moved to `champion` with `scripts/promote.py` |
| Model Monitoring v2 | monitor and daily 06:00 schedule created; ad-hoc job partially succeeded: feature drift ran, prediction drift failed with "No data detected" |

What the run found:

- **Vertex training quota.** Pipeline steps without resource limits get a 4 vCPU
  machine, and a new project's `custom_model_training_cpus` in us-central1 was
  below that. Steps now request 2 vCPU / 8 GB. A quota increase to 8 was
  granted at 1 vCPU, which no step fits on, so training ran through
  `src/churn/job.py` as a Cloud Run job. It calls the same `churn.*` functions as
  the pipeline components, writes the same `training_baseline` table and
  registers the same way, so deploy, promote and monitoring are unchanged. The
  Vertex pipeline itself has not completed a live run yet.
- **Holdout depends on row order.** The job's holdout metrics (0.836) differ from
  the CSV run (0.847) because BigQuery returns rows in a different order, so the
  same `random_state` picks a different 20%. Both clear the gate. Sorting by
  `customer_id` before the split would make them match.
- **Probabilities run high.** Mean predicted churn probability on the 500 served
  customers was 0.42 against an actual churn rate of 0.29, which is the
  `scale_pos_weight` effect noted above. Calibration is first in the next steps.
- **Prediction drift needs a prediction baseline.** `training_baseline` has
  features and labels but no `churn_probability`, so the prediction-output
  objective had nothing to compare against. Feature drift works as designed.

## Running locally

Python 3.11+.

```bash
make install          # pip install -e ".[dev,serve,gcp]"
make data             # downloads the CSV into data/
make train            # trains, evaluates, applies the gate, writes artifacts/model
make serve            # uvicorn on :8080 using artifacts/model
make smoke            # hits the local server with scripts/sample_request.json
make test             # unit + API tests, pipeline compile check
```

```bash
curl -s localhost:8080/predict -H 'Content-Type: application/json' \
  -d @scripts/sample_request.json | jq
```

## Deploying to GCP

One-time setup (assumes `gcloud` is authenticated and the project has Vertex AI,
BigQuery, Cloud Run and Artifact Registry APIs enabled):

```bash
export GCP_PROJECT=your-project
gsutil mb -l us-central1 gs://${GCP_PROJECT}-churn
gcloud artifacts repositories create churn --repository-format=docker --location=us-central1
./scripts/load_to_bigquery.sh
```

GitHub secrets used by `cd.yml`:

| Secret | |
|---|---|
| `GCP_PROJECT` | project id |
| `WIF_PROVIDER` | Workload Identity Federation provider (no JSON keys) |
| `DEPLOY_SA` | SA used by Actions: Artifact Registry writer, Vertex user, Run admin |
| `PIPELINE_SA` | SA the pipeline runs as: BigQuery, GCS, Vertex |
| `SERVING_SA` | SA for Cloud Run: GCS read on the model bucket, BigQuery insert on `prediction_log` |

Then run the **cd** workflow from the Actions tab. After the first champion exists:

```bash
python monitoring/setup_monitoring.py --project $GCP_PROJECT
```

To submit the pipeline by hand instead of through Actions:

```bash
PIPELINE_IMAGE=us-central1-docker.pkg.dev/$GCP_PROJECT/churn/pipeline:<tag> \
  python -m pipelines.churn_pipeline --project $GCP_PROJECT --git-sha $(git rev-parse HEAD) --wait
```

If the project has no Vertex custom-training quota, the same train / gate /
register steps run as a Cloud Run job from the pipeline image:

```bash
gcloud run jobs deploy churn-train --image $PIPELINE_IMAGE --region us-central1 \
  --service-account $PIPELINE_SA --command python \
  --args=-m,churn.job,--project,$GCP_PROJECT,--git-sha,$(git rev-parse HEAD) \
  --cpu 2 --memory 4Gi --max-retries 0
gcloud run jobs execute churn-train --region us-central1 --wait
```

## Config

Everything tunable is in `configs/config.yaml`: feature lists, XGBoost params,
gate thresholds and drift thresholds. `${VAR}` placeholders are expanded from the
environment, and `CHURN_CONFIG` points at a different file if needed.

## Things I'd do next

- Write the model's scores on the training rows into `training_baseline`, so the
  prediction-drift objective has a baseline
- Sort by `customer_id` before splitting, so the holdout doesn't depend on source row order
- Pull ground-truth labels back into `prediction_log` once the churn window closes, so
  monitoring can track actual performance and not just drift
- Calibrate probabilities (isotonic on a held-out slice). The risk bands would
  then mean something in absolute terms
- Add per-segment metrics to the gate (contract type, senior citizens) so a model
  that's better on average but worse for one group doesn't slip through
- Move the derived features to a Vertex Feature Store view if more models start using them
