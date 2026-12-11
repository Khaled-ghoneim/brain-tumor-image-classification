# Shared plan: demo and deployment

**Status:** partially implemented; external FLAIR segmentation inference is experimental

## Proposed repository boundaries

```text
training/                 inventory, preprocessing, train/evaluate entry points
deployment/               web/API demo and inference-only code
data/                     manifests and local data locations; scans stay out of Git
models/                   selected model artifacts and model cards
configs/                  experiment and deployment configuration
docs/planning/            staged plans and project decisions
mlruns/                   local MLflow tracking store; ignored by Git
```

Training code should not be imported by the inference path. Keep raw data out of Git and deployment images. Treat the current Flask app and checked-in weights as legacy experimental artifacts until reevaluated.

## Input behavior

- Validate that an upload can be decoded and identify whether it matches the supported input format.
- The current collection is organized as 2D JPG/PNG images. DICOM volumes are a separate future input requirement.
- Show an unsupported/uncertain notice when modality recognition or input checks fail.
- If the image is readable, offer an explicitly experimental option to continue with the user's selected CT or MRI model.
- Label any continued prediction as outside validated input scope. Do not present its score as calibrated clinical confidence.
- Never interpret a rejected input, a low score, or a `Healthy` result as proof that no tumor is present.

## Model output behavior

Present each pipeline stage separately and show unavailable stages as unavailable. Distinguish classifier output, predicted segmentation mask, and measurement. Grad-CAM has been removed. The current segmentation option is limited to one user-confirmed FLAIR MRI slice; the model cannot verify the sequence and its limitations must remain visible. Do not call qualitative mask inspection validation, and do not display physical size without validated geometry.

## Gate

Connect only selected artifacts with model cards, preprocessing metadata, label maps, and user-facing limitations. Deployment remains a research demo, not a clinical service.
