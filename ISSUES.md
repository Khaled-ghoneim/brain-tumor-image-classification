# Project audit and prioritized fixes

Audit date: 2026-12-11

## Fixed in this revision

1. **Dataset path pointed inside `src/`.** The actual `Dataset/` directory is at the project root, so training could not find it. `DATA_ROOT` now resolves from the project root.
2. **Training imports depended on the current working directory.** Imports now use the `src.*` package paths and the documented command is `python -m src.train`.
3. **Missing data failed with unclear errors.** Dataset loading now checks for both modality folders and non-empty samples.
4. **Class names were hard-coded in the web view.** Training saves class names and inference loads them, with a binary fallback for the included model artifacts.
5. **Model loading could claim success with no CNN.** Startup now marks inference unavailable if the CNN weights are absent.
6. **Uploaded filenames were trusted.** Uploads now have an extension allowlist, a size cap, and random server-side names.
7. **Passwords were stored in plaintext and SQL errors were hidden.** New passwords are hashed; a valid legacy plaintext login is upgraded, and duplicate-user errors are handled explicitly.
8. **Localization is experimental.** Grad-CAM has been removed. The app now has a separate pretrained FLAIR MRI tumor-mask preview, but it is not validated on project data and cannot verify the uploaded sequence.
9. **No dependency or container instructions existed.** Added pinned `requirements.txt`, Dockerfile, Compose configuration, ignore rules, and this README.

## Still open; resolve before presenting performance claims

1. **Pretrained segmentation is not locally validated.** The local data has image-level `Healthy`/`Tumor` directories, not pixel masks, so it cannot train a segmenter. The app uses an external FLAIR-only MRI checkpoint. Local JPGs have unknown sequences, so the model cannot be assumed compatible. CT tumor segmentation remains unsupported. Obtain relevant reference masks for quantitative evaluation; until then the preview is qualitative and unvalidated.
2. **Potential train/test leakage.** A random image-level split can put scans from the same patient or source collection into both partitions. Rebuild splits by patient/source identity and keep a final test set untouched.
3. **CT and MRI are pooled.** These modalities have different image distributions. Report separate scores and consider modality-specific models.
4. **Evaluation is too limited.** CNN training has no validation loop, early stopping, class-weight review, calibration, or reproducibility record. KNN/K-Means print accuracy only. Add metrics especially sensitivity and specificity, confusion matrices, and confidence intervals.
5. **K-Means is presented as a prediction pipeline.** Its cluster-to-class mapping and distance-derived score are not calibrated. Treat it as an experiment, or remove it from the user-facing options unless its behavior is validated.
6. **Operational hardening is still needed for public hosting.** The built-in Flask server is development-only. Add a production WSGI server, CSRF protection, HTTPS, rate limiting, upload retention/deletion policy, and a non-default secret key.
7. **No automated test suite exists.** Add tests for data discovery, preprocessing dimensions, model loading failure, segmentation mask alignment/input rejection, signup/login, and upload validation. Grad-CAM is no longer part of the app.
8. **Dataset provenance and licensing need review.** The source notes list several upstream datasets, but the project does not map every local image to its source or declare a project license. Preserve attribution and verify redistribution permissions.

9. **Patient/source grouping is unavailable.** Current baseline splits group exact-content duplicates but cannot prevent patient/source or near-duplicate leakage. Recover privacy-safe group IDs before making patient-independent claims.
10. **Physical size is unsupported.** The current JPG collection has no reliable pixel/voxel spacing or 3D geometry. Do not report mm² or volume from resized images or a predicted mask alone.
11. **External model availability depends on first-use download.** Install `requirements.txt` and allow the app's first FLAIR segmentation request to fetch the pinned model revision into the local Hugging Face cache.

## Data snapshot

At audit time, the local folders contained 2,300 CT Healthy images, 2,318 CT Tumor images, 2,000 MRI Healthy images, and 3,000 MRI Tumor images. Counts do not establish data quality, patient independence, or label correctness.
