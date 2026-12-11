# Rebuild roadmap

**Status:** exploratory classifiers and tracking exist; modality classifier trained; FLAIR segmentation path integrated, local validation open

1. **Data audit (partly done):** inventory images, labels, sources, licenses, exact duplicates, patient/series groups, MRI sequences, masks, and image geometry. The manifest and basic counts exist; provenance, patient grouping, near-duplicates, masks, sequence, and geometry remain open.
2. **Project restructuring (partly done):** model code has been organized under `src/modeling/`; separate training paths exist. Complete inference-only boundaries and artifact/config conventions before deployment.
3. **Modality recognition (first training run done):** `python -m src.modality_train` trains a CT-vs-MRI model and the app displays its prediction. The first held-out report is in [13](13_modality_results.md); results remain exact-duplicate-grouped image-level experiments, not patient/source-independent validation.
4. **Tumor-presence baselines (exploratory runs done):** separate CT/MRI tumor-presence baselines and a two-stage MRI experiment exist with MLflow records. Results remain exact-duplicate-grouped image-level experiments, not patient/source-independent validation.
5. **Select and integrate external segmenter (first pass done):** the app uses pinned `kiselyovd/brain-mri-segmentation` weights for a user-confirmed FLAIR slice, after the CT/MRI model predicts MRI. The user confirmation is not automatic sequence recognition. CT and unknown-sequence MRI are unsupported.
6. **Qualify segmentation (open):** compare predictions with reference masks where available; otherwise call preview qualitative and unvalidated. Obtain patient IDs before patient-level evaluation. Grad-CAM has been removed from the interface and inference code.
7. **Demo inference (partly done):** modality, classifier, and FLAIR segmentation inference are in the app. Review supported inputs, security, and model artifacts before deployment; keep training and inference paths separate.
8. **Size estimation:** proceed after mask alignment, validation, and physical image geometry are available.
9. **Tumor subtype:** proceed only if filename-derived labels, provenance, and reference definitions are verified and a defensible grouped evaluation is possible.

Each stage is gated by the corresponding document in this folder. Do not skip prerequisites based only on model availability or a reported benchmark score.

The current status and decisions are summarized in [12_decisions_and_open_gates.md](12_decisions_and_open_gates.md).
