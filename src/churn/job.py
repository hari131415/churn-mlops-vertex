"""Train, gate and register without Vertex AI Pipelines.

Runs the same steps as the pipeline components (extract, train, evaluate, gate,
register) in one process, for environments where Vertex custom training can't
be used. A new project's `custom_model_training_cpus` quota in us-central1 can
be 0-1 vCPU, which no pipeline step fits on. This runs as a Cloud Run job:

    python -m churn.job --project my-proj --git-sha $(git rev-parse HEAD)

The model is written to gs://<project>-churn/models/<git sha>/ and registered
as a `challenger` version, exactly like the pipeline's register step.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

log = logging.getLogger("churn.job")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", default=os.environ.get("GCP_PROJECT"))
    p.add_argument("--git-sha", default=os.environ.get("GIT_SHA", "unknown"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from google.cloud import bigquery, storage

    from churn.config import get_config
    from churn.data import load_bigquery
    from churn.evaluate import check_gate, evaluate
    from churn.features import add_derived_features
    from churn.registry import get_champion_metrics, upload_version
    from churn.train import METADATA_FILENAME, MODEL_FILENAME, make_metadata, save, split, train

    cfg = get_config()
    gcp = cfg.gcp
    project = args.project
    dataset = f"{project}.{gcp['bq_dataset']}"

    # extract: same split and training-baseline snapshot as the pipeline
    df = load_bigquery(project, f"{dataset}.{gcp['raw_table']}")
    train_df, test_df = split(df, cfg)
    baseline = add_derived_features(train_df)[[cfg.id_column, *cfg.features.all, cfg.label]]
    bigquery.Client(project=project).load_table_from_dataframe(
        baseline,
        f"{dataset}.training_baseline",
        job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE"),
    ).result()
    log.info("train %d rows, test %d rows, baseline written", len(train_df), len(test_df))

    # train + evaluate + gate against the current champion
    model, best_iter = train(train_df, cfg)
    metrics = evaluate(model, test_df, cfg)
    champion = get_champion_metrics(project, gcp["region"], gcp["model_display_name"])
    gate = check_gate(metrics, cfg.evaluation, champion)
    print(json.dumps({"metrics": metrics, "champion": champion, "gate": gate.summary()}, indent=2))
    if not gate.passed:
        return 1

    # save to GCS and register as challenger
    bucket_name = f"{project}-churn"
    prefix = f"models/{args.git_sha[:12]}"
    with tempfile.TemporaryDirectory() as tmp:
        meta = make_metadata(cfg, train_df, best_iter, metrics)
        save(model, meta, tmp)
        bucket = storage.Client(project=project).bucket(bucket_name)
        for name in (MODEL_FILENAME, METADATA_FILENAME):
            bucket.blob(f"{prefix}/{name}").upload_from_filename(str(Path(tmp, name)))
    uri = f"gs://{bucket_name}/{prefix}"
    version = upload_version(
        project=project,
        region=gcp["region"],
        display_name=gcp["model_display_name"],
        artifact_uri=uri,
        metrics=metrics,
        git_sha=args.git_sha,
    )
    print(json.dumps({"artifact_uri": uri, "registered": version}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
