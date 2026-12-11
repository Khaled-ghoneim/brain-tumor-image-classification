# Kickoff review: problem, strategy, implementation

**Status:** exploratory baselines complete; pretrained FLAIR inference integrated
**Reviewed:** 2026-12-11

This note connects the existing planning documents to the current repository and
proposes the first implementation slice. It is a review checkpoint, not a claim
that the planned system is already implemented.

## Problem

The repository is a working Flask demo for image-level `Healthy`/`Tumor`
classification. It is not yet the staged CT/MRI research pipeline described in
the planning documents.

The current training path combines CT and MRI in one dataset and trains one CNN,
then uses the same features for KNN and K-Means experiments. The split groups
byte-identical files, but the local data does not identify patient, series, or
individual source collection. As a result, a held-out image score cannot be
described as patient-independent or source-independent performance.

The local inventory contains 9,618 readable JPG/PNG images arranged in four
modality/class folders. It has no identified segmentation masks, DICOM studies,
or reliable physical image geometry. MRI tumor filename prefixes suggest
subtypes, but those labels and their provenance have not been verified. The
collection's upstream terms and file-level provenance also remain unresolved.

These limits mean the current project cannot support locally validated tumor
segmentation, physical size estimation, verified subtype prediction, or clinical
claims. The app now has an external pretrained FLAIR segmenter path, but local
images lack MRI sequence metadata and there are no local reference masks for
quantitative validation. Grad-CAM has been removed from the app.

## Strategy

1. Keep the scope to a research and education demo for the local 2D image
   collection. Do not present predictions as diagnosis, triage, treatment advice,
   or reassurance.
2. Finish the data gate before making performance claims: record dataset and
   upstream terms, clarify provenance where possible, preserve the manifest, and
   state clearly where patient/source groups are unavailable.
3. Build separate CT and MRI image-level baselines using only the local data.
   Do not add external classification checkpoints or silently expand the
   dataset.
4. Fix and record group-aware splits wherever identity information permits.
   If patient/source grouping remains unavailable, label the evaluation
   exploratory and image-level. Keep final test data out of model selection.
5. Compare models using per-modality confusion matrices, sensitivity,
   specificity, precision, F1, and ROC-AUC where meaningful. Record preprocessing,
   split details, seeds, dataset fingerprint, and artifacts in MLflow.
6. Connect a model to the Flask demo only after its input scope and evaluation
   are documented. Keep unsupported or uncertain inputs explicit.
7. Keep segmentation limited to the integrated FLAIR checkpoint and user-
   confirmed FLAIR slices. Clearly mark its output experimental and unvalidated
   on this project. Obtain reference masks and patient IDs before reporting local
   Dice/IoU. Do not train a segmenter from image-level labels. Grad-CAM has been
   removed. Defer size estimates until mask geometry is validated; defer subtype
   work until filename labels and reference definitions are verified.

## Implementation proposal

### First slice: reproducible classification baseline

- Preserve the current app and model artifacts as legacy demo material while
  creating a separate training/evaluation path for the planned baselines.
- Reuse the generated data manifest as the inventory input and add a stable
  dataset fingerprint to each run.
- Establish a documented split policy. Group exact duplicates immediately;
  use patient/source grouping if identifiers can be recovered. If not, record
  that limitation and avoid patient-independent claims.
- Train one compact CT baseline and one compact MRI baseline from random
  initialization, with fixed seeds and saved preprocessing/class metadata.
- Add validation-based model selection and a final held-out report for each
  modality. Track configuration, metrics, and artifacts in a local MLflow store;
  do not log scan pixels or patient-identifying data.
- Keep classifier evaluation separate from web integration until results and
  input limitations can be reviewed. The segmentation path is now integrated,
  but must remain experimental until local validation is possible.

### Completion gate for this slice

The slice is ready for review when the training command is reproducible, the
split policy and limitations are recorded, both modalities have separate
validation and held-out reports, MLflow captures the required run metadata, and
no raw scans or patient-identifying data are added to Git or tracking logs.

### Decisions that remain open

- Can the dataset publisher provide the exact collection revision, license,
  file-to-source mapping, and privacy-safe patient/series grouping?
- If patient/source grouping cannot be recovered, is an explicitly exploratory
  image-level baseline acceptable as the first model milestone?
- Which MRI sequences are actually present in the local images, and is any CT
  tumor segmentation required for the demo?
- Are expert reference masks available for local evaluation?
- Is patient/source grouping recoverable for final model evaluation?

## Review checkpoint

The first implementation slice now exists in `src/baseline_data.py` and
`src/baseline_train.py`. It validates the manifest, creates deterministic
exact-content grouped splits, trains separate modality baselines with
validation-based checkpoint selection, writes per-modality reports and metadata,
and logs run details in local MLflow. Run it with `python -m src.baseline_train`
after installing the added MLflow dependency and a matching
PyTorch build.

The first CT and MRI runs completed. Their metrics and run metadata are recorded
in [11_baseline_results.md](11_baseline_results.md). Dataset licensing,
file-level provenance, and patient/source grouping remain unresolved, so the
reports label evaluation exploratory and image-level. Review those limitations
before using any resulting model or metric in the demo.

The app now offers a separate pretrained FLAIR segmentation mode at
`src/modeling/segmentation/flair.py`. It fetches the pinned Hugging Face
checkpoint on first use after Transformers is installed. The user must confirm
the scan is FLAIR; the app does not determine the sequence. This remains a
qualitative preview until relevant local masks and patient-level grouping are
available. Grad-CAM was removed from the route, template, helper, inference
function, and backward-compatibility exports.
