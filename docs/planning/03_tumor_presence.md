# Stage 3: Tumor presence

**Status:** planned

## Task

Predict the local dataset's image-level `Healthy` or `Tumor` label. For MRI, filenames inside the `Tumor` folder also appear to identify glioma, meningioma, and pituitary examples, plus generic/untyped tumor examples. Keep this stage binary and treat subtype as the later stage. This is a research classification task, not a diagnosis.

## Model candidates

Train separate compact 2D CNNs for CT and MRI from random initialization using only the local data. Compare each with a ResNet-18 trained from scratch and the existing CNN after correcting the evaluation split. Separate models are the starting design because CT and MRI have different image distributions. A modality-conditioned model can be explored later, but still report CT and MRI results separately.

## Evaluation requirements

Use patient/source-grouped partitions when identifiers are available. Report confusion matrix, sensitivity/recall, specificity, precision, F1, ROC-AUC where meaningful, class support, and uncertainty. Keep the final test set untouched during model selection. Do not report only accuracy or describe results as clinical performance.

## Gate

Expose a selected classifier in the demo only with its modality, label definitions, limitations, and evaluation summary. A `Healthy` output is not proof that there is no tumor or other condition.
