# Project plan and current status

This document separates what the code currently does from what is still needed before its results can be evaluated responsibly. The full usage instructions are in the [README](../README.md); implementation details are in the [reading guide](READING_GUIDE.md).

## Intended prediction pipeline

1. Classify an uploaded scan as CT or MRI.
2. Send CT to a CT Healthy/Tumor classifier, or MRI to an MRI Healthy/Tumor classifier.
3. If MRI is classified as Tumor, predict one of three MRI subtype labels: glioma, meningioma, or pituitary.
4. Train each task independently, record candidate runs in MLflow, and promote one checkpoint per task for inference.

## Implemented

- Folder-based dataset discovery for four tasks and filename-prefix discovery for MRI subtype labels.
- Grayscale 128 × 128 image transform and repeatable train, validation, and test partitions. Exact byte-identical files are kept in the same split group.
- Two model families (SmallCNN and ResNet18), three optimizers, and a bounded 48-setting hyperparameter grid.
- Per-task MLflow experiments with parameters, epoch metrics, model checkpoints, and final validation metrics.
- A promotion command that copies the checkpoint from a chosen run to the stable model path and verifies the task name.
- A staged inference pipeline and a Flask interface with file preview, upload validation, result steps, and research-only guidance.
- A project README, source walkthrough, dataset provenance notes, and experiment log.

## Current checkpoint selection

The local experiment log lists the run IDs used by the current `models/<task>/model.pth` files and their observed validation metrics. The modality run marked CUDA was trained for ten epochs. The other currently promoted checkpoints were CPU-trained exploratory runs of short duration. Validation performance is not final test performance. See [the experiment log](EXPERIMENT_LOG.md) for details.

## Recommended next work

1. **Audit the labels and dataset.** Confirm Healthy/Tumor and subtype labels against upstream annotations. Record the dataset release, license, source mapping, and any patient or study identifiers.
2. **Set a leakage-resistant evaluation unit.** Rebuild splits using patient or study IDs where possible. Until IDs are available, document that exact-content hashes only group identical files.
3. **Run controlled experiments.** Choose a consistent epoch budget and compare architectures and optimizer settings for each task. Record seeds, device, class counts, and selected validation metrics in MLflow.
4. **Implement final evaluation.** Select checkpoints using validation data, then evaluate each task once on its held-out test partition. Add an end-to-end cascade evaluation that reports where each routed example goes and how early-stage errors affect later stages.
5. **Review errors by class.** Report per-class precision, recall, F1, confusion matrices, and representative failure cases. Consider score calibration only if the intended research question calls for it.
6. **Make the app safer for its intended use.** If the demo is ever shared beyond local learning, add upload retention controls, access restrictions, deployment configuration, and clear data-handling behavior before using sensitive scans.

## Boundaries

This is an image-classification learning project. The current code does not localize tumors, segment images, estimate tumor size, use patient history, or establish clinical performance. Folder-level validation scores and attractive demo output do not establish suitability for medical decisions.
