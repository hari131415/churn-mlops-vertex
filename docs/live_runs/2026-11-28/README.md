Raw outputs from the live run described in the top-level README, in order:

1. `local_make_train.txt`: `make train` on the CSV in Cloud Shell
2. `vertex_pipeline_failed.txt`: Vertex pipeline task states (quota failure)
3. `training_cpu_quota.yaml`: the quota increase request and what was granted
4. `cloud_run_train_job.txt`: `python -m churn.job` logs from the Cloud Run job
5. `model_registry.txt`: registered version, aliases, labels, artifact URI
6. `cloud_run_revision.txt`, `serving_health_metadata.txt`, `smoke_test.txt`
7. `traffic_500_customers.txt`: 500 dataset rows scored through `/predict`
8. `prediction_log_bigquery.txt`: rows that landed in `churn.prediction_log`
9. `promote_champion.txt`: alias move to `champion`
10. `model_monitoring.txt`: monitor, schedule and the ad-hoc job result

The ROC-AUC in `traffic_500_customers.txt` is on rows that include training
data, so it is optimistic and not reported as a model metric.
