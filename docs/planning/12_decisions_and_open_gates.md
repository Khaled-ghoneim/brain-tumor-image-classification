# Current decisions and open gates

**Reviewed:** 2026-12-11
**Status:** first checkpoint integrated in an experimental path; local compatibility and validation remain open

## Decisions recorded

| Topic | Decision | What it means now |
| --- | --- | --- |
| Segmentation approach | Start with a tumor-specific model pretrained outside this project. | A FLAIR-only Hugging Face checkpoint is now integrated in a separate experimental inference path. Do not train a segmentation model from the local image-level `Healthy`/`Tumor` folders. |
| Grad-CAM | Remove it from the product and demo. | Removed from the app route, model inference module, compatibility exports, and template. Do not describe explanation heatmaps as segmentation. |
| Scope | Research/education only. | No diagnosis, triage, treatment, or reassurance claims. |
| Segmentation outputs | Show a model-produced mask only when input compatibility has been checked. | A mask does not establish local accuracy or physical tumor size. |

## Selected checkpoint and compatibility limit

The integrated [kiselyovd/brain-mri-segmentation](https://huggingface.co/kiselyovd/brain-mri-segmentation) checkpoint expects one RGB FLAIR MRI slice. The app pins revision `24899eb` and asks the user to confirm FLAIR before running. It cannot verify that assertion. Project MRI JPGs have no recorded sequence metadata, so do not assume they match. The model is not a general MRI or CT model. Its model-card test score is not a project result.

The reviewed MONAI BraTS bundle expects a 3D, co-registered, four-sequence MRI input, which the current JPG collection does not provide. The reviewed BLAST-CT model segments traumatic hemorrhage, not tumors, and is not a tumor-segmentation candidate.

## Next validation steps

1. Decide whether CT tumor segmentation is needed; it is unsupported in this implementation.
2. Identify MRI sequences in the local collection, or limit segmentation to a known external FLAIR source. The app's checkbox is a user assertion, not sequence recognition.
3. Retain the exact checkpoint revision and document model/code/weight licenses and redistribution conditions.
4. Preserve and document the processor's image transform, model input, and original-size mask alignment.
5. Locate suitable reference masks and patient/source IDs. Without them, local review remains qualitative and unvalidated; do not publish local Dice/IoU claims.
6. If reference masks and group IDs can be obtained, evaluate on patient-held-out cases with Dice/IoU, empty-mask policy, and documented failure cases.
7. Keep cached weights outside Git unless redistribution is allowed. Record checkpoint and preprocessing in MLflow without scan content or personal identifiers.
8. Grad-CAM removal is implemented. Later work can add tests for segmentation mask alignment, unsupported mode handling, and MLflow privacy.

## Other project blockers

- Dataset licensing, upstream provenance, and file-to-source mapping remain unresolved.
- Patient/source IDs are unavailable in the current manifest; current classifier evaluations group exact-content duplicates only. Near-duplicate leakage has not been ruled out.
- Candidate MRI subtype labels are filename-derived and unverified.
- Physical area/volume is blocked by missing pixel/voxel spacing, DICOM/series geometry, and validated mask alignment.
- Baseline models exist, but classifier evaluation is not patient/source-independent and the pretrained segmentation path is not locally validated.
