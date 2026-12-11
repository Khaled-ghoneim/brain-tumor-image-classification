# Shared plan: evaluation and MLflow

**Status:** implemented and run for the separate exploratory CT/MRI baseline path

## Splits and metrics

Use patient/source-grouped train, validation, and test splits wherever identifiers are available; related slices or scans must not cross partitions. Fix and document the split and random seed. Select models using validation data and reserve the test set for final reporting.

For classification, report per-modality confusion matrices, sensitivity/recall, specificity, precision, F1, ROC-AUC where meaningful, class support, and uncertainty. For segmentation, report patient-level Dice and IoU with an explicit policy for empty masks when reference masks and patient grouping exist. A pretrained model's published metrics must be clearly attributed to its own dataset and must never be presented as project results. Without reference masks, local segmentation review is qualitative and must not be called quantitative validation. Accuracy alone is insufficient.

## MLflow records

Track stage/model, dataset manifest or fingerprint, code revision, preprocessing, split IDs (non-identifying group keys only), random seed, parameters, metrics, and model artifacts. Store label maps and preprocessing metadata alongside model files. Start with a local MLflow tracking store and keep generated tracking data out of Git. Do not log raw scans or patient-identifying information. MLflow provides [PyTorch autologging](https://mlflow.org/docs/latest/tracking/autolog/), but explicitly verify that the run records all project-specific metadata.

## Model selection gate

Choose the model from reproducible validation runs, then report its final held-out test result. Do not present these demo results as clinical performance or infer clinical readiness from a public benchmark score.

For externally pretrained segmentation, record the exact checkpoint revision, license, model card, preprocessing, compatible input scope, and any local evaluation. Do not tune a checkpoint on the final held-out set. Do not record scan contents or patient-identifying information in MLflow.

## Current implementation

Run `python -m src.baseline_train` to train independent CT and MRI CNN baselines.
The command validates the checked-in manifest against current file hashes,
creates deterministic approximate 64/16/20 train/validation/test partitions,
and groups exact-content duplicates with a two-stage `StratifiedGroupKFold`
split. Validation loss selects the checkpoint; the test set is evaluated once
after selection. Each modality receives a separate MLflow run and local model
metadata, test report, and split manifest. The default tracking backend is
SQLite (`mlflow.db`). Split artifacts contain stable path-derived IDs and
content hashes, not image paths or pixels.

Patient/source identifiers and dataset terms are still unresolved. Therefore
these partitions are exact-duplicate-grouped, image-level partitions only; they
are not patient- or source-independent. The baseline command must not be used to
make clinical claims or to imply license clearance. App integration remains a
separate review gate.

The initial CT/MRI run completed on 2026-12-11. Results, split sizes, model run
IDs, fingerprints, and limitations are recorded in
[11_baseline_results.md](11_baseline_results.md). The local checkpoints and
MLflow data remain ignored by Git.
